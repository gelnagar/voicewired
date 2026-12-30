"""Sound in, raw CTC scores out. No decoder, no beam search, no word list.

`CTCFrontend` takes 16 kHz mono float32 audio in chunks of any size (the live
runtime sends 60 ms) and returns the model's own output, frame by frame: a tensor
[1, frames, vocabulary], straight from the last linear layer.

The model is not a streaming model: each frame it writes depends on the sound
before and after it. So the last few seconds are kept in a ring buffer and read
again every `hop` seconds, and a frame is handed out, once, when `lookahead`
seconds of sound have followed it. When that happens depends only on how much
audio has arrived, so the result is the same however the audio was cut up.
"""
import json

import numpy as np

MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
RATE = 16_000
CHUNK = 960                   # 60 ms, what the microphone sends
STRIDE = 320                  # samples per output frame (20 ms)
REACH = 400                   # samples the model needs for one frame
QUIET = 0.005                 # sound softer than this is not turned up to speech level


class RingBuffer:
    """The most recent `size` samples, addressed by their position since the start."""

    def __init__(self, size):
        self.data, self.end = np.zeros(size, dtype=np.float32), 0

    def write(self, x):
        assert len(x) <= len(self.data)
        self.data[np.arange(self.end, self.end + len(x)) % len(self.data)] = x
        self.end += len(x)

    def read(self, start, end):
        assert max(0, self.end - len(self.data)) <= start <= end <= self.end, "that sound is gone"
        return self.data[np.arange(start, end) % len(self.data)]


class CTCFrontend:
    def __init__(self, model, vocab, window=4.0, hop=0.48, lookahead=0.48):
        """model: a frozen Wav2Vec2ForCTC. vocab: its symbols -> column. Times in seconds."""
        import torch
        self.torch, self.model, self.vocab = torch, model.eval().requires_grad_(False), vocab
        self.window, self.hop, self.lookahead = (round(s * RATE / STRIDE) * STRIDE for s in (window, hop, lookahead))
        if not REACH <= self.hop + self.lookahead <= self.window:
            raise ValueError("the window must hold at least one hop plus the lookahead")
        self.reset()

    @classmethod
    def from_pretrained(cls, name=MODEL, dtype="float32", device=None, **times):
        """dtype: "float32" or "float16" (float16 is meant for a GPU). device: None picks the GPU if there is one."""
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from transformers import Wav2Vec2ForCTC
        except ImportError as e:
            raise RuntimeError(f"the acoustic model needs extra libraries ({e}). "
                               'Run: pip install -e .') from None
        if dtype not in ("float16", "float32"):
            raise ValueError("dtype must be float16 or float32")
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        model = Wav2Vec2ForCTC.from_pretrained(name, dtype=getattr(torch, dtype)).to(device)
        with open(hf_hub_download(name, "vocab.json"), encoding="utf-8") as f:
            return cls(model, json.load(f), **times)

    def reset(self):
        """Forget all sound: the next chunk starts a new recording."""
        self.ring = RingBuffer(self.window)
        self.given = 0                       # frames handed out so far

    def push(self, chunk):
        """float32 samples in -1..1 -> the frames that are now settled, [1, frames, vocabulary]."""
        chunk, out = np.asarray(chunk, dtype=np.float32).reshape(-1), []
        while len(chunk):
            take = self.hop - self.ring.end % self.hop       # always read at the same moments
            self.ring.write(chunk[:take])
            chunk = chunk[take:]
            if self.ring.end % self.hop == 0:
                out.append(self._read(self.ring.end - self.lookahead))
        return self._join(out)

    def flush(self):
        """The recording is over: hand out the frames that were still waiting."""
        return self._join([self._read(self.ring.end)])

    def _read(self, settled):
        """Run the model over the window and return the new frames that start before `settled`."""
        end = self.ring.end
        start = max(0, -(-(end - self.window) // STRIDE) * STRIDE)
        last = min(settled // STRIDE, (end - REACH) // STRIDE + 1)      # frames are numbered from the start
        if last <= self.given:
            return None
        x = self.ring.read(start, end)
        x = (x - x.mean()) / max(float(x.std()), QUIET)
        weight = next(self.model.parameters())
        with self.torch.inference_mode():
            logits = self.model(self.torch.from_numpy(x)[None].to(weight.device, weight.dtype)).logits
        new = logits[:, self.given - start // STRIDE:last - start // STRIDE]
        self.given = last
        return new

    def _join(self, parts):
        parts = [p for p in parts if p is not None]
        if parts:
            return self.torch.cat(parts, dim=1)
        return self.torch.zeros(1, 0, self.model.config.vocab_size)
