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
    s.hear(np.append(spoken("f ɔːɹ aɪ ɪ n ɹ eɪ n dʒ"), [0] * 20))          # a pause ends the word
    assert "".join(typed) == "for i in range(" and lines[-1] == "[STATE_CALL_ARG | 2 | 'range(']"
    s.hear(np.append(spoken("k ɑː m ə"), [0] * 20))                                          # a comma with nothing before it
    assert lines[-1].endswith("does not fit here") and "".join(typed) == "for i in range("
    s.hear(spoken("l ɛ ŋ θ ʌ v s ɛ t"))
    s.stop()
    assert "".join(typed) == "for i in range(len(s)):\n" and lines[-1].startswith("[OFF | 0 |")
    s.start()                                                           # nothing is left over
    s.stop()
    assert "".join(typed) == "for i in range(len(s)):\n"


def test_sound_and_hotkey_stay_in_order():
    q = queue.Queue()
    a, b, c = (np.full(2, v, np.float32) for v in (1, 2, 3))
    for item in (a, b, "toggle", c):
        q.put(item)
    sound, pressed = macos_runtime._next(q)
    assert sound.tolist() == [1, 1, 2, 2] and pressed == "toggle"
    assert macos_runtime._waiting(q).tolist() == [3, 3]
    q.put("stream")
    assert macos_runtime._next(q)[1] == "stream" and q.empty()
    q.put(a)
    assert macos_runtime._next(q)[1] == ""


# length x plus 1 done  /  for i in x  /  dedent  /  y
PIECES = ["", "len(", "x", ")", " + ", "1", G.LEFT * 4 + "\b" + G.RIGHT * 4, ")", "\n",
          "for ", "i", " in ", "x", ":\n  ", "y", "\n  ", "\b\b", "z"]
FINAL = "len(x + 1)\nfor i in x:\n  y\nz"


def test_code_is_typed_by_character_word_or_line():
    def go(stream, switch_at=()):
        out = []
        t = macos_runtime.Typist(out.append, stream)
        for i, piece in enumerate(PIECES):
            if i in switch_at:
                t.switch()
            t.write(piece)
        t.flush()
        assert G.typed("".join(out)) == FINAL
        return out
    assert all(len(keys) <= 1 for keys in go("character"))
    assert go("word")[:12] == PIECES[1:13]
    assert go("word")[12:] == [":\n", "  y", "\n", "z"]                       # indentation waits, so nothing is deleted
    assert go("line") == ["len(x + 1)\n", "for i in x:\n", "  y\n", "z"]        # nothing to take back
    for stream in macos_runtime.STREAMS:                                       # switching loses nothing
        for i in range(len(PIECES)):
            go(stream, (i, i + 3))


def test_a_session_by_line_waits_and_says_what_is_waiting(net):
    typed, lines = [], []
    s = macos_runtime.Session(FakeFrontend(), compiler.Dictation(VOCAB, net), typed.append, lines.append, "line")
    s.start()
    s.hear(np.append(spoken("f ɔːɹ aɪ ɪ n ɹ eɪ n dʒ"), [0] * 20))
    assert typed == [] and lines[-1].endswith("waiting: for i in range(")
    s.hear(spoken("l ɛ ŋ θ ʌ v s ɛ t"))
    s.stop()
    assert typed == ["for i in range(len(s)):\n"] and "waiting" not in lines[-1]
    s.switch_stream()
    assert s.typist.stream == "character" and lines[-1].endswith("typing by character")


def test_a_dictation_leaves_no_indentation_for_the_next_one():
    for stream in macos_runtime.STREAMS:
        out = []
        t = macos_runtime.Typist(out.append, stream)
        for piece in ("for ", "i", " in ", "x", ":\n  ", "print(", "i", ")", "\n  "):
            t.write(piece)
        t.flush()
        t.reset()
        t.write("y")
        t.flush()
        assert "".join(out) == "for i in x:\n  print(i)\ny"


def test_an_unfinished_statement_keeps_its_own_line(net):
    for stream in macos_runtime.STREAMS:
        out = []
        s = macos_runtime.Session(FakeFrontend(), compiler.Dictation(VOCAB, net), out.append, stream=stream)
        for sounds in ("f ɔːɹ aɪ", "ɹ ɪ t ɜː n aɪ"):
            s.start()
            s.hear(spoken(sounds))
            s.stop()
        assert "".join(out) == "for i\nreturn i\n"


def test_line_mode_holds_a_new_line_after_switching():
    out = []
    t = macos_runtime.Typist(out.append, "word")
    for piece in ("x", "\n"):
        t.write(piece)
    t.switch()                                                                 # nothing of the next line is typed yet
    for piece in ("len(", "x", ")", " + ", "1", G.LEFT * 4 + "\b" + G.RIGHT * 4, ")", "\n"):
        t.write(piece)
    assert out == ["x", "\n", "len(x + 1)\n"]


def test_what_was_refused_stays_in_view(net):
    lines = []
    s = macos_runtime.Session(FakeFrontend(), compiler.Dictation(VOCAB, net), lambda text: None, lines.append)
    s.start()
    s.hear(np.append(spoken("k ɑː m ə"), [0] * 20))
    s.hear(np.zeros(3))
    assert lines[-1].endswith("does not fit here")
    s.hear(np.append(spoken("aɪ"), [0] * 20))
    assert "fit" not in lines[-1]


def test_the_status_stays_on_one_row(monkeypatch, capsys):
    monkeypatch.setattr(macos_runtime.shutil, "get_terminal_size", lambda: types.SimpleNamespace(columns=40))
    macos_runtime.show_status("a" * 30 + "b" * 30)
    shown = capsys.readouterr().err.removeprefix("\r\x1b[K")
    assert len(shown) == 39 and shown[0] == "a" and shown[-1] == "b" and "…" in shown


def test_a_key_that_fails_does_not_end_the_typing(capsys):
    out = []

    def type_text(text):
        if text == "b":
            raise OSError("no")
        out.append(text)
    keys = macos_runtime.Paced(type_text, seconds=0)
    for c in "abc":
        keys(c)
    keys.finish()
    assert out == ["a", "c"] and "could not type 'b'" in capsys.readouterr().err


def test_paced_typing_keeps_the_order_and_finishes():
    out = []
    keys = macos_runtime.Paced(out.append, seconds=0.001)
    for c in "len(x)":
        keys(c)
    keys(" + 1")
    keys.finish()
    assert out == [*"len(x)", " + 1"]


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
    assert down == ["):", 36, "  ", 51, 51]                             # Return and Delete keys
    macos_runtime.type_at_cursor(G.LEFT + "\b" + G.RIGHT + ")")
    down = [e.get("text") or e["code"] for e in posted if e["down"]]
    assert down[5:] == [123, 51, 124, ")"]                              # the arrow keys
    macos_runtime.type_at_cursor("for i in range(len(s)):\n")
    down = [e.get("text") or e["code"] for e in posted if e["down"]]
    assert down[9:] == ["for i in range(len(s", ")):", 36]              # a Mac drops what comes after 20 characters
    assert len(posted) == 2 * len(down) and all(e["flags"] == 0 for e in posted)


def test_only_the_hotkey_is_swallowed(monkeypatch):
    monkeypatch.setitem(sys.modules, "Quartz", fake_quartz([]))
    key = lambda code, flags: macos_runtime.swallow_hotkey(10, {"code": code, "flags": flags})
    assert key(49, 1) is None and key(48, 1) is None                    # Option+Space, Option+Tab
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
