"""The closest words: sounds that are nearly right, doubt, and what must not change."""
import random

import numpy as np
import pytest
import torch
from speech import frames, program

from voicewired import closest, compiler, macos_runtime
from voicewired import grammar_source as G

VOCAB = {"<pad>": 0, "<foreign>": 1, **{p: i + 2 for i, p in enumerate(G.PHONES[2:])}}
SURE = 14.0                                    # how far the model's choice is ahead of every other sound


@pytest.fixture(scope="module")
def net():
    return compiler.compile_machine()


def logits(codes, also=()):
    """One phone code per frame -> what the acoustic model would give. also: (frame, sound, score below the best)"""
    x = torch.zeros(1, len(codes), len(VOCAB))
    x[0, range(len(codes)), codes] = SURE
    for frame, sound, below in also:
        x[0, frame, G.PHONE[sound]] = SURE - below
    return x


def say(sounds):
    return G.frames_from_phonemes(sounds)


def text(results):
    return G.typed("".join(piece for piece, _ in results)), [error for _, error in results if error]


def hear(net, codes, also=(), parts=1):
    d = closest.Closest(VOCAB, net)
    x = logits(codes, also)
    return text([r for part in x.tensor_split(parts, dim=1) for r in d.feed(part)] + d.flush())


@pytest.mark.parametrize("seed", range(4))
def test_programs_with_every_sound_right_are_never_wrong_without_a_word(net, seed):
    right = 0
    for i in range(8):
        rng = random.Random(f"closest {seed} {i}")
        words, code = program(rng)
        got, problems = hear(net, frames(words, rng), parts=5)
        assert problems or got.rstrip() == code.rstrip()
        right += not problems
    assert right >= 7


def test_a_word_that_is_nearly_right_is_written(net):
    codes = say("ɹ ɪ t ɜː n t ɛ k t")                                     # "tekt"
    last = [i for i, c in enumerate(codes) if c == G.PHONE["t"]][-2:]
    assert hear(net, codes, [(i, "s", 1) for i in last]) == ("return text\n", [])
    assert hear(net, say("n oʊ d iː k w əl z iə ɹ oʊ")) == ("node = 0\n", [])      # two words share a z


def test_a_sound_left_out_is_forgiven_when_the_model_nearly_heard_it(net):
    codes = say("p ɹ ɪ n t t ɛ k s") + [G.BLANK] * 30                     # "tex"
    exact = compiler.Dictation(VOCAB, net)
    assert text(exact.feed(logits(codes)) + exact.flush())[1]             # refused before
    end = len(codes) - 30
    assert hear(net, codes, [(end, "t", 2)]) == ("print(text)\n", [])
    assert "not sure" in hear(net, codes)[1][0]                           # no trace of the t: too far off


def test_the_rules_choose_between_words_that_sound_alike(net):
    """After "plus" a value must follow, so what is nearly "in" there is "n"."""
    codes = say("k aʊ n t iː k w əl z k aʊ n t p l ʌ s ɪ n")
    vowel = [i for i, c in enumerate(codes) if c == G.PHONE["ɪ"]]
    assert hear(net, codes, [(i, "ɛ", 1) for i in vowel]) == ("count = count + n\n", [])


def test_doubt_writes_nothing_more_and_keeps_the_line_open(net):
    d = closest.Closest(VOCAB, net)
    codes = say("k aʊ n t iː k w əl z n eɪ m p l ʌ s w ʌ n") + [G.BLANK] * 100
    m = max(i for i, c in enumerate(codes) if c == G.PHONE["m"])
    got, problems = text(d.feed(logits(codes, [(m + 1, "z", 1), (m + 2, "z", 1)])))
    assert got == "count = " and problems == ['not sure: "name" or "names"']
    assert d.status[0] == "STATE_EXPR"                                    # two seconds later it still is
    rest = text(d.feed(logits(say("n eɪ m z p l ʌ s w ʌ n"))) + d.flush())
    assert rest == ("names + 1\n", [])


def test_noise_is_refused_and_does_not_hold_up_the_line(net):
    line, quiet = say("k aʊ n t iː k w əl z w ʌ n"), [G.BLANK] * 60
    foreign = [G.OTHER, G.OTHER, G.BLANK]
    got, problems = hear(net, line + [G.BLANK] * 25 + foreign + quiet + say("ɹ ɪ t ɜː n"))
    assert got == "count = 1\nreturn\n" and problems == ["sound not recognised"]
    rng = random.Random(7)
    for _ in range(5):
        noise = [c for _ in range(12) for c in [rng.randrange(1, len(G.PHONES))] * 2 + [0]]
        got, problems = hear(net, noise)
        assert problems and len(got) < 12


def test_a_single_letter_at_the_end_is_a_word_and_not_noise(net):
    """The price of a word alone must not make silence the better reading of a sound that was clearly there."""
    codes = say("d eɪ t ə æ t aɪ")
    last = [i for i, c in enumerate(codes) if c == G.PHONE["aɪ"]]
    x = logits(codes)
    x[0, last, 0] = SURE - 6
    d = closest.Closest(VOCAB, net)
    assert text(d.feed(x) + d.flush()) == ("data[i]\n", [])


def test_lines_end_after_a_second_and_the_next_one_starts_from_there(net):
    lines = ["f ɔːɹ aɪ ɪ n ɹ eɪ n dʒ t ɛ n", "p ɹ ɪ n t aɪ", "d ɛ d ə n t ɹ ɪ t ɜː n aɪ"]
    codes = [c for line in lines for c in say(line) + [G.BLANK] * 55]
    assert hear(net, codes) == ("for i in range(10):\n  print(i)\nreturn i\n", [])
    assert hear(net, codes) == hear(net, codes, parts=len(codes))         # one frame at a time


def test_what_is_looked_ahead_is_what_the_network_does(net):
    rng = random.Random(3)
    d = closest.Closest(VOCAB, net)
    for i in range(6):
        d.reset()
        state = G.new_state()
        for word in program(rng)[0]:
            token = G.TOKEN.get(word, 0)
            state = token and closest.accepted(state, token)
            if not state:
                break
            d._say(token)
            assert [int(x) for x in d.state[0, G.STATE:]][:-2] == state[G.STATE:-2]      # all but OUT and ERROR
    assert closest.accepted(G.new_state(), G.PLUS) is None


def test_the_silence_of_the_frontend_is_silence(net):
    d = closest.Closest(VOCAB, net)
    silence = torch.zeros(1, 3, len(VOCAB))
    silence[:, :, 0] = 1
    assert (d.scores(silence).argmax(1) == G.BLANK).all() and (np.sort(d.scores(silence))[:, -2] <= -20).all()
    assert d.feed(torch.zeros(1, 0, len(VOCAB))) == []


def test_a_session_types_and_shows_the_doubt(net):
    class Frontend:
        reset = staticmethod(lambda: None)
        push = staticmethod(logits)
        flush = staticmethod(lambda: torch.zeros(1, 0, len(VOCAB)))

    typed, shown = [], []
    s = macos_runtime.Session(Frontend, closest.Closest(VOCAB, net), typed.append, shown.append)
    s.start()
    s.hear(say("n eɪ m iː k w əl z v æ l ju k s") + [G.BLANK] * 25)
    assert "".join(typed) == "name = value" and shown[-1].endswith('not sure: "x"')
    s.stop()
    assert shown[-1].startswith("[OFF")
