"""The streaming frontend, tested on a tiny untrained model with the same architecture."""
import json
import os

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

from voicewired import ctc_frontend
from voicewired.ctc_frontend import CHUNK, RATE, CTCFrontend, RingBuffer


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Wav2Vec2ForCTC(Wav2Vec2Config(
        vocab_size=11, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
        conv_dim=(8,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
        do_stable_layer_norm=True, feat_extract_norm="layer"))


@pytest.fixture
def frontend(model):
    return CTCFrontend(model, {str(i): i for i in range(11)}, window=2.0)


def sound(seconds):
    return np.random.default_rng(3).normal(0, 0.1, int(seconds * RATE)).astype(np.float32)


def stream(frontend, x, size):
    frontend.forget()
    return torch.cat([frontend.push(x[i:i + size]) for i in range(0, len(x), size)] + [frontend.flush()], dim=1)


def test_every_frame_comes_out_once_with_the_raw_scores(frontend, model):
    x = sound(1.5)                                       # shorter than the window, so the last read sees it all
    out = stream(frontend, x, CHUNK)
    norm = torch.from_numpy((x - x.mean()) / x.std())[None]
    with torch.no_grad():
        whole = model(norm).logits
    assert out.shape == whole.shape == (1, 74, 11)
    settled = round((1.44 - 0.48) * 50)                  # the frames that waited until the end
    assert torch.allclose(out[:, settled:], whole[:, settled:], atol=1e-5)
    assert not torch.allclose(out.sum(-1), torch.ones(1, 74))       # scores, not probabilities


def test_how_the_sound_is_cut_up_does_not_matter(frontend):
    x = np.concatenate([sound(3.3), np.zeros(9999, np.float32), sound(1.4)])       # longer than the ring buffer
    live = stream(frontend, x, CHUNK)
    assert live.shape == (1, (len(x) - 400) // 320 + 1, 11)
    for size in (len(x), 777, 7680):
        assert torch.equal(stream(frontend, x, size), live)


def test_frames_wait_for_the_lookahead(frontend):
    assert frontend.push(sound(0.47)).shape == (1, 0, 11)
    assert frontend.push(sound(0.49)).shape[1] == 24                  # 0.96 s heard, 0.48 s settled
    frontend.push(sound(1.2))                                         # after 2 s of speech, half of that is enough
    assert frontend.given == round((2.16 - 0.24) * 50)
    frontend.reset()
    assert frontend.push(np.zeros(0)).shape == (1, 0, 11) and frontend.flush().shape == (1, 0, 11)


def test_the_voice_is_kept_for_the_next_recording(frontend):
    cold = stream(frontend, sound(1), CHUNK)
    frontend.push(sound(1.9999))                                      # stopped in the middle of a frame
    frontend.reset()
    warm = torch.cat([frontend.push(sound(1)), frontend.flush()], dim=1)
    assert warm.shape == cold.shape == (1, 49, 11) and not torch.allclose(warm, cold)
    with torch.no_grad():                                             # it is what was heard, end to end
        x = np.append(sound(1.98), sound(1))[-2 * RATE:]
        whole = frontend.model(torch.from_numpy((x - x.mean()) / x.std())[None]).logits
    assert torch.allclose(warm[:, -5:], whole[:, -5:], atol=1e-4)


@pytest.mark.parametrize("room", [0.001, 0.01])                       # a quiet room, a noisy one
def test_the_model_rests_while_nobody_speaks(frontend, monkeypatch, room):
    rng = np.random.default_rng(1)
    noise = lambda seconds: rng.normal(0, room, int(seconds * RATE)).astype(np.float32)
    reads, scores = [], frontend._scores
    monkeypatch.setattr(frontend, "_scores", lambda x: reads.append((frontend.heard / RATE, len(x) / RATE)) or scores(x))
    frontend.push(np.concatenate([noise(1), sound(1), noise(3)]))
    assert max(reads) == pytest.approx((2.28, 0.28 + 1 + 0.28), abs=0.05)      # soon after the last word
    assert frontend.given == pytest.approx((5 - 0.16) * 50)           # and the silence is handed out as it passes
    count = len(reads)
    out = frontend.push(noise(1))
    assert len(reads) == count and out.shape[1] == 50 and (out.argmax(-1) == frontend.blank).all()
    before = frontend.given
    out = frontend.push(sound(0.5))                                   # speech again: read by the model from its start
    assert before < 6 * 50 and out.shape[1] and not torch.equal(out[:, -1], out[:, -1].round())


def test_it_reads_as_often_as_the_computer_can(frontend, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(ctc_frontend.time, "perf_counter", lambda: now[0])
    for took, hop in ((0.03, 0.12), (0.1, 0.24), (0.2, 0.48), (3, 0.96)):
        monkeypatch.setattr(frontend, "_scores", lambda x: now.__setitem__(0, now[0] + took) or torch.zeros(1))
        assert frontend.tune() == pytest.approx(took) and frontend.hop == round(hop * RATE)


def test_ring_buffer_wraps_and_refuses_what_it_has_forgotten():
    ring = RingBuffer(10)
    for i in range(0, 24, 6):
        ring.write(np.arange(i, i + 6))
    assert ring.read(14, 24).tolist() == list(range(14, 24))
    with pytest.raises(AssertionError):
        ring.read(13, 20)
    ring.cut(18, 21)
    assert ring.end == 21 and ring.read(14, 21).tolist() == [14, 15, 16, 17, 21, 22, 23]


def test_dtype_setting_and_frozen_weights(model, monkeypatch, tmp_path):
    import huggingface_hub
    (tmp_path / "vocab.json").write_text(json.dumps({"<pad>": 0, "s": 1}))
    asked = {}
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda name, file: str(tmp_path / file))
    monkeypatch.setattr(Wav2Vec2ForCTC, "from_pretrained", lambda name, dtype: asked.update(dtype=dtype) or model)
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    f = CTCFrontend.from_pretrained(dtype="float16", device="cpu")
    assert os.environ["DISABLE_SAFETENSORS_CONVERSION"] == "1"        # or the model is downloaded twice
    assert asked["dtype"] is torch.float16 and f.vocab == {"<pad>": 0, "s": 1}
    assert not any(p.requires_grad for p in f.model.parameters())
    with pytest.raises(ValueError):
        CTCFrontend.from_pretrained(dtype="int4")
