"""Learning how one person says the words."""
import json

import numpy as np
import pytest
import torch

import main
from voicewired import calibration as C
from voicewired import grammar_source as G
from voicewired.compiler import compile_machine


@pytest.fixture(autouse=True)
def nobody(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "VOICE", tmp_path / "me" / "voice.json")
    yield
    G.learn({})


def codes(text):
    return [G.phone_code(p) for p in text.split()]


def test_the_lines_contain_every_word():
    read = {w for line in C.LINES for w in C.words_of(line)}
    assert read == {*G.COMMANDS, *G.NUMBERS, *G.WORDS}


def test_a_line_is_cut_into_its_words_even_where_sounds_changed():
    pieces = C.cut(C.words_of("print length text"), codes("p ɹ ɪ n t l ɪ ŋ s t ɛ k s"))
    assert [(first, end) for first, end, _, _ in pieces] == [(0, 5), (5, 9), (9, 13)]
    assert [cost > 0 for _, _, cost, _ in pieces] == [False, True, True]


def test_another_way_of_saying_a_word_is_learned_and_understood_by_the_network():
    line = codes("p ɹ ɪ n t l ɪ ŋ s t ɛ k s t")
    frames = [f for p in line for f in (p, p, G.BLANK)] + [G.BLANK] * G.FLUSH_FRAMES
    assert G.render(G.run(frames)[0]).strip() != "print(len(text))"
    voice, before, after = C.learn([(C.words_of("print length text"), line)])
    assert (voice, before, after) == ({"CALL_LEN": ["l ɪ ŋ s"]}, 0, 1)
    pieces, errors, _ = G.run(frames)
    assert G.render(pieces).strip() == "print(len(text))" and not errors
    out = compile_machine().run([frames])[0][0]                     # the network says the same as the rules
    assert [int(p) for p in out if p] == pieces


@pytest.mark.parametrize("line, heard", [
    ("names sort", "n eɪ m s ɔːɹ t"),                               # that is "name"
    ("equals zero", "iː k w əl z ɪ ɹ oʊ"),                          # one z for two words is no other way to say them
    ("print length text", "p ɹ ɪ n t b ɑː ʃ ɡ uː t ɛ k s t"),       # too different: another word was said
    ("index equals", "ɪ n d ɛ k s m iː k w əl z"),                  # whose sound is the m?
    ("length text", "l ɛ ŋ θ t ɛ k s t"),                           # nothing new
])
def test_what_could_be_a_mistake_is_not_learned(line, heard):
    assert C.learn([(C.words_of(line), codes(heard))])[0] == {}


def test_every_listed_pronunciation_still_works_with_a_voice():
    listed = {c: t for c, t in G.SPOKEN.items() if len(t) == 1}
    heard = {c: C.words_heard(list(c)) for c in G.SPOKEN}
    C.learn([(C.words_of("start plus value"), codes("s t ɑːɹ d p l ə s v æ l"))])
    assert G.TOKENS[G.SPOKEN[tuple(codes("v æ l"))][0]] == "value"
    assert len(listed) > 200 and {c: C.words_heard(list(c)) for c in heard} == heard


def test_the_voice_is_kept_and_grows():
    assert C.load() == 0
    assert C.save([("length text", codes("l ɪ ŋ s t ɛ k s t"))])[0].keys() == {"CALL_LEN"}
    assert C.save([("start list", codes("s t ɑːɹ d l ɪ s t"))])[0].keys() == {"CALL_LEN", "start"}
    assert len(json.loads(C.VOICE.read_text(encoding="utf-8"))["lines"]) == 2
    G.learn({})
    assert C.load() == 2 and tuple(codes("s t ɑːɹ d")) in G.SPOKEN
    for broken in ("{", "[]", '{"pronunciations": {"start": ["what"]}}'):
        C.VOICE.write_text(broken, encoding="utf-8")
        with pytest.raises(RuntimeError, match="Calibrate again"):
            C.load()
    assert tuple(codes("s t ɑːɹ d")) not in G.SPOKEN


class Mouth:
    """In place of the microphone and the acoustic model: one frame of sound is one phone code."""

    class loudness:
        frames, quiet = 0, 0

        @classmethod
        def silence(cls):
            return cls.quiet

    def reset(self):
        self.loudness.frames = self.loudness.quiet = 0

    def push(self, frames):
        for f in frames:
            self.loudness.frames += 1
            self.loudness.quiet = self.loudness.quiet + 1 if f == G.BLANK else 0
        return list(frames)

    def flush(self):
        return []


def say(text, then=51):
    return [f for p in codes(text) for f in (p, G.BLANK)] + [G.BLANK] * then


def test_reading_goes_on_after_a_second_of_silence_and_asks_again_once():
    shown = []
    reading = C.Reading(Mouth(), list, shown.append, ["length x", "names sort", "list"])

    def hear(frames):
        for k in range(0, len(frames), 3):
            reading.hear(frames[k:k + 3])

    hear([G.BLANK] * 200)
    assert reading.at == 0 and len(shown) == 1                      # nobody has spoken yet
    hear(say("l ɪ ŋ θ", then=30) + say("ɛ k s"))                    # a short pause does not end the line
    assert reading.at == 1 and "names sort" in shown[-1]
    hear(say("m"))                                                  # a cough
    assert reading.at == 1
    hear(say("f aɪ v p l ʌ s"))
    assert reading.at == 1 and "Once more" in shown[-2]
    hear(say("f aɪ v p l ʌ s"))
    assert reading.at == 2
    hear(say("l ɪ s t"))
    assert reading.done and [line for line, _ in reading.read] == ["length x", "list"]


def test_the_command_reads_learns_and_is_used_by_the_next_run(monkeypatch, capsys):
    class Frontend(Mouth):
        vocab, hop = {"<pad>": 0}, 3840

        def tune(self):
            return 0.1

    class Dictation:
        def __init__(self, vocab):
            pass

        def phones(self, frames):
            return torch.tensor([frames])

    def listen_to(reading):
        while not reading.done:
            reading.hear(say("l ɪ ŋ s ɛ k s"))

    monkeypatch.setattr(main.sys, "platform", "darwin")
    monkeypatch.setattr(main.CTCFrontend, "from_pretrained", lambda **_: Frontend())
    monkeypatch.setattr(main, "Dictation", Dictation)
    monkeypatch.setattr(C.Reading.__init__, "__defaults__", (print, ["length x"]))
    monkeypatch.setattr(main.macos_runtime, "listen_to", listen_to)
    main.main(["--calibrate"])
    said = capsys.readouterr().out
    assert "length" in said and "l ɪ ŋ" in said and str(C.VOICE) in said
    monkeypatch.setattr(main.macos_runtime, "run", lambda *_: None)
    main.main([])
    assert "using your voice" in capsys.readouterr().err
