"""The Mac runtime on a machine without a Mac: the session logic, and fakes for the rest."""
import queue
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

from voicewired import compiler, macos_runtime
from voicewired import grammar_source as G

VOCAB = {"<pad>": 0, **{p: i + 1 for i, p in enumerate(sorted({*G.PHONES[2:], *G.SAME_SOUND}))}}


class FakeFrontend:
    """Reads "sound" whose samples are already the acoustic model's choices, one per frame."""

    def reset(self):
        pass

    def push(self, samples):
        return torch.nn.functional.one_hot(torch.tensor(samples, dtype=torch.long), len(VOCAB))[None].float()

    def flush(self):
        return torch.zeros(1, 0, len(VOCAB))


def spoken(phonemes):
    return np.array([VOCAB[c] for p in phonemes.split() for c in (p, p, "<pad>", "<pad>")])


@pytest.fixture(scope="module")
def net():
    return compiler.compile_machine()


def test_a_session_types_the_benchmark_and_reports_its_state(net):
    typed, lines = [], []
    s = macos_runtime.Session(FakeFrontend(), compiler.Dictation(VOCAB, net), typed.append, lines.append)
    s.start()
    assert lines[-1] == "[STATE_STATEMENT | 0 | '']"
    s.hear(spoken("f ɔːɹ aɪ ɪ n ɹ eɪ n dʒ"))
    assert "".join(typed) == "for i in range(" and lines[-1] == "[STATE_CALL_ARG | 2 | 'range(']"
    s.hear(spoken("k ɑː m ə"))                                          # a comma with nothing before it
    assert lines[-1].endswith("does not fit here") and "".join(typed) == "for i in range("
    s.hear(spoken("l ɛ ŋ θ ʌ v s ɛ t"))
    s.stop()
    assert "".join(typed) == "for i in range(len(s)):\n  " and lines[-1].startswith("[OFF | 0 |")
    s.start()                                                           # nothing is left over
    s.stop()
    assert "".join(typed) == "for i in range(len(s)):\n  "


def test_sound_and_hotkey_stay_in_order():
    q = queue.Queue()
    a, b, c = (np.full(2, v, np.float32) for v in (1, 2, 3))
    for item in (a, b, "toggle", c):
        q.put(item)
    sound, toggle = macos_runtime._next(q)
    assert sound.tolist() == [1, 1, 2, 2] and toggle
    assert macos_runtime._waiting(q).tolist() == [3, 3]
    q.put("toggle")
    assert macos_runtime._next(q)[1] and q.empty()


def fake_quartz(posted):
    make = lambda _, code, down: {"code": code, "down": down, "flags": "whatever is held"}
    return types.SimpleNamespace(
        CGEventCreateKeyboardEvent=make, CGEventSetFlags=lambda e, f: e.update(flags=f),
        CGEventGetFlags=lambda e: e["flags"], CGEventPost=lambda tap, e: posted.append(e),
        CGEventKeyboardSetUnicodeString=lambda e, n, text: e.update(text=text, n=n),
        CGEventGetIntegerValueField=lambda e, field: e["code"], kCGKeyboardEventKeycode=9, kCGHIDEventTap=0,
        kCGEventKeyDown=10, kCGEventKeyUp=11, kCGEventFlagMaskAlternate=1, kCGEventFlagMaskCommand=2,
        kCGEventFlagMaskControl=4, kCGEventFlagMaskShift=8)


def test_typing_uses_return_and_delete_keys_and_ignores_held_modifiers(monkeypatch):
    posted = []
    monkeypatch.setitem(sys.modules, "Quartz", fake_quartz(posted))
    macos_runtime.type_at_cursor("):\n  ")
    macos_runtime.type_at_cursor("\b\b")
    down = [e.get("text") or e["code"] for e in posted if e["down"]]
    assert down == ["):", macos_runtime.RETURN, "  ", macos_runtime.DELETE, macos_runtime.DELETE]
    assert len(posted) == 2 * len(down) and all(e["flags"] == 0 for e in posted)


def test_only_the_hotkey_is_swallowed(monkeypatch):
    monkeypatch.setitem(sys.modules, "Quartz", fake_quartz([]))
    key = lambda code, flags: macos_runtime.swallow_hotkey(10, {"code": code, "flags": flags})
    assert key(49, 1) is None                                           # Option+Space
    assert key(49, 0) and key(49, 1 | 2) and key(0, 1)                  # Space, Cmd+Option+Space, Option+A


def test_no_mac_library_is_needed_to_import_everything():
    code = ("import sys\nfor m in ('sounddevice', 'pynput', 'Quartz'): sys.modules[m] = None\n"
            "import main\nfrom voicewired import macos_runtime, ctc_frontend, compiler, grammar_source\n"
            "assert 'transformers' not in sys.modules\n")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.skipif(sys.platform == "darwin", reason="says no only where there is no Mac")
def test_live_mode_says_no_clearly_elsewhere():
    with pytest.raises(RuntimeError, match="needs a Mac"):
        macos_runtime.run(None, None)
