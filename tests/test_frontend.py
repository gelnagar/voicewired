"""The streaming frontend, tested on a tiny untrained model with the same architecture."""
import json

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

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
    frontend.reset()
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
    x = sound(5.3)                                       # longer than the ring buffer
    live = stream(frontend, x, CHUNK)
    assert live.shape == (1, (len(x) - 400) // 320 + 1, 11)
    for size in (len(x), 777, 7680):
        assert torch.equal(stream(frontend, x, size), live)


def test_frames_wait_for_the_lookahead(frontend):
    assert frontend.push(sound(0.47)).shape == (1, 0, 11)
    assert frontend.push(sound(0.49)).shape[1] == 24                  # 0.96 s heard, 0.48 s settled
    frontend.reset()
    assert frontend.push(np.zeros(0)).shape == (1, 0, 11) and frontend.flush().shape == (1, 0, 11)


def test_ring_buffer_wraps_and_refuses_what_it_has_forgotten():
    ring = RingBuffer(10)
    for i in range(0, 24, 6):
        ring.write(np.arange(i, i + 6))
    assert ring.read(14, 24).tolist() == list(range(14, 24))
    with pytest.raises(AssertionError):
        ring.read(13, 20)


def test_dtype_setting_and_frozen_weights(model, monkeypatch, tmp_path):
    import huggingface_hub
    (tmp_path / "vocab.json").write_text(json.dumps({"<pad>": 0, "s": 1}))
    asked = {}
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda name, file: str(tmp_path / file))
    monkeypatch.setattr(Wav2Vec2ForCTC, "from_pretrained", lambda name, dtype: asked.update(dtype=dtype) or model)
    f = CTCFrontend.from_pretrained(dtype="float16", device="cpu")
    assert asked["dtype"] is torch.float16 and f.vocab == {"<pad>": 0, "s": 1}
    assert not any(p.requires_grad for p in f.model.parameters())
    with pytest.raises(ValueError):
        CTCFrontend.from_pretrained(dtype="int4")
