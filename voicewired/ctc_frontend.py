"""Sound in, raw CTC scores out. No decoder, no beam search, no word list.

`CTCFrontend` takes 16 kHz mono float32 audio in chunks of any size (the live
runtime sends 60 ms) and returns the model's own output, frame by frame: a tensor
[1, frames, vocabulary], straight from the last linear layer.

The model is not a streaming model: each frame it writes depends on the sound
before and after it, so its work cannot be cached from one read to the next.
Instead, the last 4 seconds are kept in a ring buffer and read again every `hop`
seconds, and a frame is handed out, once, when `lookahead` seconds of sound have
followed it.

What the model needs is speech before the word it is reading: the same voice, not
silence. So silence is cut out of the buffer, the buffer lasts from one dictation
to the next, and until it holds enough speech the lookahead is twice as long.
While nobody speaks the model does not run: those frames are blank.

What comes out when depends only on the audio, not on how it was cut up.
"""
import json
import os
import time

import numpy as np

from . import hardware

MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
RATE = 16_000
CHUNK = 960                   # 60 ms, what the microphone sends
STRIDE = 320                  # samples per output frame (20 ms)
REACH = 400                   # samples the model needs for one frame
QUIET = 0.005                 # sound softer than this is not turned up to speech level

HOPS = 0.12, 0.24, 0.48, 0.96  # seconds from one read to the next: `tune` picks what the computer can do
BUSY = 0.5                    # and lets the model work half of the time at most, to stay cool
SILENT = 0.004                # softer than this is never speech
PAUSE = 14                    # frames (0.28 s) of silence before the model may stop reading
HOLD = 8                      # frames (0.16 s) kept back even then, as a word may begin softly
MEMORY = 200                  # frames (4 s) of loudness to compare with
ENOUGH = 100                  # frames (2 s) of speech heard before the short lookahead is safe


class RingBuffer:
    """The most recent `size` samples, addressed by their position since the start."""

    def __init__(self, size):
        self.data, self.end, self.written = np.zeros(size, dtype=np.float32), 0, 0

    def write(self, x):
        assert len(x) <= len(self.data)
        self.data[np.arange(self.end, self.end + len(x)) % len(self.data)] = x
        self.end += len(x)
        self.written = max(self.written, self.end)

    def read(self, start, end):
        assert max(0, self.written - len(self.data)) <= start <= end <= self.end, "that sound is gone"
        return self.data[np.arange(start, end) % len(self.data)]

    def cut(self, start, end):
        """Take out the sound from start to end. What came after it moves up."""
        rest = self.read(end, self.end)
        self.end = start
        self.write(rest)


class Loudness:
    """Tells speech from the room, frame by frame."""

    def __init__(self):
        self.levels, self.peak, self.frames = [], 0.1, 0       # 0.1: a usual speaking voice

    def hear(self, samples):
        level = float(np.sqrt(np.mean(samples ** 2)))
        self.levels = [*self.levels[1 - MEMORY:], level]
        self.peak = max(self.peak * 0.9995, level)         # the loudest speech, slowly forgotten
        self.frames += 1

    def silence(self):
        """How many frames it has been silent for."""
        room = np.convolve(self.levels, np.ones(5) / 5, "valid").min() if len(self.levels) >= 5 else 0
        limit = max(SILENT, min(2.5 * room, 0.2 * self.peak))
        loud = np.flatnonzero(np.array(self.levels) > limit)
        return len(self.levels) - 1 - loud[-1] if len(loud) else self.frames


class CTCFrontend:
    def __init__(self, model, vocab, window=4.0, hop=0.24, lookahead=0.24):
        """model: a frozen Wav2Vec2ForCTC. vocab: its symbols -> column. Times in seconds."""
        import torch
        self.torch, self.model, self.vocab = torch, model.eval().requires_grad_(False), vocab
        self.window, self.hop, self.lookahead = (round(s * RATE / STRIDE) * STRIDE for s in (window, hop, lookahead))
        self.blank = vocab.get("<pad>", 0)
        if not REACH <= self.hop + self.lookahead <= self.window:
            raise ValueError("the window must hold at least one hop plus the lookahead")
        self.forget()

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
        # Otherwise transformers fetches the same 1.3 GB again in the background, in another file format.
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        model = Wav2Vec2ForCTC.from_pretrained(name, dtype=getattr(torch, dtype)).to(device or hardware.device())
        with open(hf_hub_download(name, "vocab.json"), encoding="utf-8") as f:
            return cls(model, json.load(f), **times)

    def reset(self):
        """A new recording starts with the next chunk. The voice heard so far is kept as an example."""
        self.ring.cut(self.ring.end - self.ring.end % STRIDE, self.ring.end)     # whole frames only
        self.loudness = Loudness()
        self.heard = 0                       # samples since the recording began
        self.given = 0                       # frames handed out so far

    def forget(self):
        """Forget the voice as well."""
        self.ring = RingBuffer(self.window + STRIDE)
        self.speech = 0                      # frames of speech heard so far
        self.reset()

    def tune(self):
        """Read as often as this computer can. -> seconds one read takes"""
        took = []
        for _ in range(4):                                       # the first is slow and does not count
            start = time.perf_counter()
            self._scores(np.zeros(self.window, np.float32)).cpu()
            took.append(time.perf_counter() - start)
        took = sorted(took[1:])[1]
        self.hop = round(next((h for h in HOPS if took <= h * BUSY), HOPS[-1]) * RATE / STRIDE) * STRIDE
        self.reset()
        return took

    def push(self, chunk):
        """float32 samples in -1..1 -> the frames that are now settled, [1, frames, vocabulary]."""
        chunk, out = np.asarray(chunk, dtype=np.float32).reshape(-1), []
        while len(chunk):
            take = STRIDE - self.heard % STRIDE                  # one frame at a time
            self.ring.write(chunk[:take])
            self.heard += len(chunk[:take])
            chunk = chunk[take:]
            if self.heard % STRIDE == 0:
                out.append(self._frame())
        return self._join(out)

    def flush(self):
        """The recording is over: hand out the frames that were still waiting."""
        return self._join([self._read(self.heard)])

    def _frame(self):
        """Another frame of sound has arrived. -> what is settled now, or None"""
        end = self.ring.end
        self.loudness.hear(self.ring.read(end - STRIDE, end))
        silence = self.loudness.silence()
        self.speech += silence == 0
        if silence >= PAUSE:
            if self.given < self.heard // STRIDE - silence:
                return self._read(self.heard - HOLD * STRIDE)
            if silence > PAUSE:                                  # between words, this much silence is enough
                self.ring.cut(end - (HOLD + 1) * STRIDE, end - HOLD * STRIDE)
            return self._silence(self.heard - HOLD * STRIDE)
        if self.heard % self.hop == 0:                           # always read at the same moments
            return self._read(self.heard - self.lookahead * (1 if self.speech >= ENOUGH else 2))

    def _settle(self, until):
        """Count the frames that start before `until` as handed out. -> how many are new"""
        new = max(0, min(until // STRIDE, (self.heard - REACH) // STRIDE + 1) - self.given)
        self.given += new
        return new

    def _silence(self, until):
        blank = self.torch.zeros(1, self._settle(until), self.model.config.vocab_size)
        blank[:, :, self.blank] = 1
        return blank

    def _read(self, until):
        """Run the model over the last `window` seconds and return the new frames."""
        first, new = self.given, self._settle(until)
        if not new:
            return None
        end = self.ring.end
        start = max(0, -(-(end - self.window) // STRIDE) * STRIDE)
        first -= (self.heard - end + start) // STRIDE            # counted from the start of the window
        return self._scores(self.ring.read(start, end))[:, first:first + new].cpu()

    def _scores(self, x):
        x = (x - x.mean()) / max(float(x.std()), QUIET)
        weight = next(self.model.parameters())
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(x)[None].to(weight.device, weight.dtype)).logits

    def _join(self, parts):
        parts = [p for p in parts if p is not None]
        if parts:
            return self.torch.cat(parts, dim=1)
        return self.torch.zeros(1, 0, self.model.config.vocab_size)
