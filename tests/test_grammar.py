import ast
import random

import pytest

from speech import frames, program
from voicewired import grammar_source as G

BENCHMARK = "f ɔːɹ aɪ ɪ n ɹ eɪ n dʒ l ɛ ŋ θ ʌ v s ɛ t"


def write(words):
    pieces, errors, state = G.run(frames(words.split(), random.Random(0)) + [G.BLANK] * G.FLUSH_FRAMES)
    return G.render(pieces), [G.ERRORS[e] for e in errors], state


def test_the_benchmark_sentence():
    code, errors = G.transcribe(BENCHMARK)
    assert code == "for i in range(len(s)):\n  " and not errors
    assert code.strip() == "for i in range(len(s)):"


@pytest.mark.parametrize("seed", range(300))
def test_random_programs_come_out_exactly_and_parse(seed):
    rng = random.Random(seed)
    words, code = program(rng, statements=rng.randint(1, 5))
    pieces, errors, state = G.run(frames(words, rng) + [G.BLANK] * G.FLUSH_FRAMES)
    written = G.render(pieces)
    assert not errors, (words, [G.ERRORS[e] for e in errors])
    assert written.rstrip(" ") == code, words
    ast.parse(written)
    assert state[G.SP] == 0 and state[G.QUEUED] == 0 and state[G.STATE] == G.STATE_STATEMENT


@pytest.mark.parametrize("words, code", [
    ("FOR i IN CALL_RANGE 1 COMMA n COMMA 2", "for i in range(1, n, 2):\n  "),          # at most 3 arguments
    ("x EQUALS CALL_LEN items PLUS 1", "x = len(items) + 1\n"),                          # len takes one value
    ("CALL_LEN x PLUS 1", "len(x) + 1\n"),                                              # it closes by itself,
    ("CALL_LEN x PLUS 1 DONE", "len(x + 1)\n"),                                         # or where "done" is said
    ("CALL_LEN x DONE PLUS 1", "len(x) + 1\n"),
    ("CALL_LEN OF x", "len(x)\n"),
    ("CALL_LEN items AT i PLUS 1 DONE", "len(items[i + 1])\n"),                         # "done": the latest one
    ("CALL_LEN items AT i PLUS 1 DONE PLUS 2 DONE", "len(items[i + 1] + 2)\n"),
    ("CALL_INT total DIVIDE CALL_LEN items DONE DONE", "int(total / len(items))\n"),    # then the one before
    ("items AT 0", "items[0]\n"),
    ("items AT MINUS 1", "items[-1]\n"),
    ("items add i", "items[i]\n"),                                                      # "at i" sounds like it
    ("items LITERAL add OF i", "items.add(i)\n"),
    ("data AT i AT j EQUALS 0", "data[i][j] = 0\n"),
    ("items AT i name EQUALS 0", "items[i].name = 0\n"),                                # an index is one word,
    ("data AT user name DONE EQUALS 0", "data[user.name] = 0\n"),                       # or up to "done"
    ("data AT key LOWER DONE EQUALS 0", "data[key.lower()] = 0\n"),
    ("items AT i PLUS 1 DONE EQUALS 5", "items[i + 1] = 5\n"),
    ("self count EQUALS self count PLUS 1", "self.count = self.count + 1\n"),
    ("items APPEND x PLUS 1", "items.append(x + 1)\n"),
    ("x EQUALS items POP PLUS 1", "x = items.pop() + 1\n"),
    ("text REPLACE STRING a DONE COMMA STRING b DONE", 'text.replace("a", "b")\n'),
    ("x EQUALS STRING DONE JOIN names", 'x = "".join(names)\n'),
    ("CALL_PRINT total", "print(total)\n"),
    ("CALL_PRINT STRING hello world DONE COMMA CALL_LEN items", 'print("hello world", len(items))\n'),
    ("CALL_PRINT CALL_PRINT x", "print()\nprint(x)\n"),
    ("x EQUALS STRING FOR 5 LITERAL DONE DONE", 'x = "for 5 done"\n'),
    ("x EQUALS max OF a COMMA b DONE PLUS 1", "x = max(a, b) + 1\n"),
    ("x EQUALS CALL_SORTED CALL_SET items", "x = sorted(set(items))\n"),
    ("x EQUALS CALL_SET a MINUS CALL_SET b", "x = set(a) - set(b)\n"),
    ("x EQUALS CALL_SUM items DIVIDE CALL_LEN items", "x = sum(items) / len(items)\n"),
    ("FOR i IN CALL_ENUMERATE items CALL_PRINT i", "for i in enumerate(items):\n  print(i)\n  "),
    ("CASE_SNAKE max value APPEND 5", "max_value.append(5)\n"),
    ("CALL_LEN DONE", "len("),
    ("x EQUALS CALL_SET", "x = set()\n"),                                                # not an argument: set()
    ("x EQUALS CALL_LEN CALL_SET", "x = len(s)\n"),                                      # an argument: the name s
    ("x EQUALS CALL_LEN LITERAL CALL_SET", "x = len(set)\n"),
    ("x EQUALS CASE_SNAKE max value TIMES CASE_CAMEL max value", "x = max_value * maxValue\n"),
    ("DEF add a COMMA b RETURN a PLUS b", "def add(a, b):\n  return a + b\n  "),
    ("DEF total RETURN FOR", "def total():\n  return 4\n  "),                            # a value is wanted: 4
    ("x EQUALS a TIMES 2", "x = a * 2\n"),                                               # not "8 i..."
])
def test_rules(words, code):
    refused = ["does not fit here"] if words == "CALL_LEN DONE" else []      # len needs a value
    assert write(words)[:2] == (code, refused)


def test_done_is_refused_where_there_is_nothing_to_close_or_too_much_was_written():
    assert write("x DONE")[:2] == ("x\n", ["does not fit here"])
    long = "CALL_LEN x" + " PLUS message" * 8
    code, errors, _ = write(long + " DONE")
    assert code == "len(x)" + " + message" * 8 + "\n" and errors == ["too much was written since"]


def test_typed_understands_every_key():
    assert G.typed("len(x) + 1" + G.LEFT * 4 + "\b" + G.RIGHT * 4 + ")") == "len(x + 1)"


def test_every_function_and_method_is_written_as_listed():
    for name, (opening, how, _, _) in G.FUNCTIONS.items():
        assert write(f"y EQUALS {name} x NEWLINE z")[:2] == (f"y = {opening}x)\nz\n", [])
    for name, (opening, how, _, _) in G.METHODS.items():
        value = "" if how == G.WHOLE else " x"
        assert write(f"y EQUALS a {name}{value}")[0] == f"y = a{opening}" + (f"{value.strip()})" if value else "") + "\n"


@pytest.mark.parametrize("words, code, errors", [
    ("x COMMA y", "x\n", 2),                      # nothing is guessed: what does not fit is refused
    ("x COMMA y EQUALS 1", "x = 1\n", 2),
    ("LITERAL FOR", "", 1),                       # a reserved word is not a name
    ("FOR i IN FOR FOR", "for i in 4for ", 0),
    ("DEDENT", "", 1),
])
def test_what_does_not_fit_is_reported_and_not_written(words, code, errors):
    if words == "FOR i IN FOR FOR":
        code = "for i in 4:\n  for "              # the second "for" starts the next statement
    written, seen, _ = write(words)
    assert (written, len(seen)) == (code, errors)


def test_silence_does_not_end_an_unfinished_statement():
    a = frames("FOR i IN CALL_RANGE".split(), random.Random(0))
    b = frames("CALL_LEN CALL_SET".split(), random.Random(0))
    quiet = [G.BLANK] * 200
    pieces, errors, _ = G.run(a + quiet + b + quiet)
    assert G.render(pieces) == "for i in range(len(s)):\n  " and not errors


def test_a_word_said_slowly_is_still_one_word():
    """"keys" at the end of a sentence, with 0.3 s between its vowel and its last sound."""
    k, ee, z = (G.phone_code(p) for p in ("k", "iː", "z"))
    pieces, errors, _ = G.run([k, 0, ee] + [0] * 15 + [z] + [0] * G.FLUSH_FRAMES)
    assert G.render(pieces) == "keys\n" and not errors


def test_a_failed_word_is_reported_and_never_mined_for_smaller_words():
    code, errors = G.transcribe("ɹ iː t ɚ z")               # the start of "return", then nonsense
    assert code == "" and set(errors) == {G.E_UNKNOWN}


def test_a_sound_shared_by_two_words_may_be_said_once():
    say = lambda phonemes: G.transcribe("ɛ k s / " + phonemes)
    assert say("iː k w əl z iə ɹ oʊ") == ("x = 0\n", [])                                  # equal(s z)ero
    assert say("æ t uː") == ("x[2]\n", [])                                               # a(t t)wo
    assert say("ə p ɛ n s t ɹ ɪ ŋ ɛ k s d ʌ n") == ('x.append("x")\n', [])               # appen(d) string
    assert say("iː k w əl z iː ɹ oʊ p l ʌ s s k ɔːɹ ɹ iː k w əl z")[0] == "x = 0 + score\n"  # score (r)equals
    assert say("ɡ ɛ ɾ ʌ v aɪ") == ("x.get(i)\n", [])                                     # a quick t


def test_nesting_stops_at_the_stack_depth():
    code, errors, state = write(" ".join(["CALL_RANGE"] * 9))
    assert code == "range(" * 7 and errors == ["nested too deeply"] * 2 and state[G.SP] == G.DEPTH


def test_every_pair_of_words_is_split_in_the_right_place():
    """Said with no gap at all, two words are heard as those two words, unless another
    reading has exactly the same sounds."""
    def heard(codes):
        s, tokens = G.new_state(), []
        for phone in [x for c in codes for x in (c, G.BLANK)] + [G.BLANK] * 60:
            for _ in range(G.TICKS):
                G.hear(s, phone)
                tokens += s[G.QUEUE:G.QUEUE + s[G.QUEUED]]
                s[G.QUEUED] = 0
        return tuple(tokens[:-1])

    singles = {c: t for c, t in G.SPOKEN.items() if len(t) == 1}
    wrong = {}
    for a, first in singles.items():
        for b, second in singles.items():
            got = heard(a + b)
            if got != first + second:
                wrong[G.TOKENS[first[0]], G.TOKENS[second[0]]] = tuple(G.TOKENS[t] for t in got)
    assert wrong == {("z", "row"): ("0",), ("IN", "e"): ("IN", "d"), ("IN", "f"): ("IN", "DEF"),     # "and" for "in"
                     ("IN", "IN"): ("IN", "DONE"), ("8", "e"): ("a", "t"), ("8", "n"): ("a", "10"), ("items", "e"): ("item", "z"),
                     ("values", "e"): ("value", "z"), ("keys", "e"): ("key", "z"),
                     ("names", "e"): ("name", "z"),
                     # words that end in an r sound
                     **{(w, "o"): (w, "row") for w in ("FOR", "CALL_INT", "LOWER", "UPPER", "COMMA", "r", "user",
                                                       "number", "score", "error", "data")}}
