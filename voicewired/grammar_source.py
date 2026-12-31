"""Phonemes in, Python code out: the reference state machine.

This file is the specification. `tick` and the functions it calls are plain
branches over a fixed-width list of small whole numbers, and `compiler.py`
turns *these same functions* into network weights. Nothing here guesses: a
sound that matches no listed pronunciation, or a word that does not fit where
it was said, is reported as an error and writes nothing.

    for i in range length of set   ->   for i in range(len(s)):
    length x plus 1                ->   len(x) + 1
    length x plus 1 done           ->   len(x + 1)

One acoustic frame (20 ms) is held for TICKS ticks. Each tick does at most one
thing: hear a phoneme, then take one token OR close one bracket.

The compiler understands a small subset of Python, so the functions marked
"compiled" use only: if/elif/else, whole-number + and -, comparisons, and/or/not,
table lookups, loops over a fixed range, and one `return` at the end.
"""

# ---- sounds --------------------------------------------------------------
# Spellings the acoustic model uses for what is one sound here (key -> kept).
SAME_SOUND = {
    "r": "ɹ", "g": "ɡ", "i": "iː", "ᵻ": "ɪ", "u": "uː", "ʌ": "ə", "ɐ": "ə", "ɜː": "ɚ", "ɜ": "ɚ",
    "ɔː": "ɑː", "ɔ": "ɑː", "ɑ": "ɑː", "ɒ": "ɑː", "ɾ": "d", "oːɹ": "ɔːɹ", "e": "eɪ", "eː": "eɪ",
    "o": "oʊ", "oː": "oʊ", "əʊ": "oʊ", "ɛː": "ɛ", "æː": "æ", "a": "æ", "aː": "æ",
    "kh": "k", "ph": "p", "th": "t", "ɔɨ": "ɔːɹ", "uɨ": "ɔːɹ",     # borrowed from its other languages
}
# Sounds the model sometimes writes as one symbol and sometimes as two.
ONE_OR_TWO = {"ɔːɹ": "ɔː ɹ", "ɑːɹ": "ɑː ɹ", "ɛɹ": "ɛ ɹ", "ɪɹ": "ɪ ɹ",
              "əl": "ə l", "ju": "j uː", "iə": "iː ə"}
BLANK, OTHER = 0, 1           # phone codes: silence, and any sound English does not use
PHONES = ["<blank>", "<other>"] + (
    "ɑː æ ə aʊ aɪ b tʃ d ð ɛ ɚ eɪ f ɡ h ɪ iː dʒ k l m n ŋ oʊ ɔɪ p ɹ s ʃ t θ ʊ uː v w j z ʒ "
    "ɔːɹ ɑːɹ əl ju iə ɛɹ ɪɹ").split()
PHONE = {p: i for i, p in enumerate(PHONES)}


def phone_code(symbol):
    """The acoustic model's symbol -> phone code."""
    if symbol in ("<pad>", "<s>", "</s>"):
        return BLANK
    return PHONE.get(SAME_SOUND.get(symbol, symbol), OTHER)


# ---- tokens --------------------------------------------------------------
# name: pronunciations, separated by "|". A variant is listed only when it is
# how the word is really said in running speech.
COMMANDS = {
    "FOR": "f ɔː r | f ɚ | f ɹ | f oʊ | f ɔːɹ ɹ | f ɚ ɹ | f oʊ ɹ", "IN": "ɪ n | ə n | æ n | æ n d", "DEF": "d ɛ f | d ɛ θ", "RETURN": "ɹ ɪ t ɜː n | ɹ iː t ɜː n",
    "CALL_RANGE": "r eɪ n dʒ", "CALL_LEN": "l ɛ ŋ θ | l ɛ ŋ k θ | l ɛ n θ | l eɪ ŋ θ | l ɪ ŋ θ", "CALL_SET": "s ɛ t", "CALL_SUM": "s ʌ m",
    "CALL_INT": "ɪ n t ɪ dʒ ɚ | ɪ n d ɪ dʒ ɚ | ɪ n t ə dʒ ɚ | ɪ n t ə dʒ ɔːɹ | ɪ n t ɪ dʒ ɔːɹ", "CALL_FLOAT": "f l oʊ t", "CALL_SORTED": "s ɔːɹ t ɪ d | s ɔːɹ d ɪ d",
    "CALL_ENUMERATE": "ɪ n uː m ɚ ɹ eɪ t", "CALL_INPUT": "ɪ n p ʊ t | ɪ n p ə t", "CALL_PRINT": "p ɹ ɪ n t",
    "APPEND": "ə p ɛ n d", "INSERT": "ɪ n s ɜː t", "REMOVE": "ɹ ɪ m uː v | ɹ iː m uː v | ɹ ɚ m uː v",
    "REPLACE": "ɹ ɪ p l eɪ s | ɹ iː p l eɪ s", "POP": "p ɑː p", "JOIN": "dʒ ɔɪ n", "SORT": "s ɔːɹ t",
    "STRIP": "s t ɹ ɪ p", "SPLIT": "s p l ɪ t", "LOWER": "l oʊ ɚ", "UPPER": "ʌ p ɚ",
    "AT": "æ t", "OF": "ʌ v", "DONE": "d ʌ n | d æ n | d ɑː n", "STRING": "s t ɹ ɪ ŋ",
    "LITERAL": "l ɪ t", "CASE_CAMEL": "k æ m əl", "CASE_SNAKE": "s n eɪ k",
    "COMMA": "k ɑː m ə | k ɑː m ɚ", "PLUS": "p l ʌ s", "MINUS": "m aɪ n ə s", "TIMES": "t aɪ m z",
    "DIVIDE": "d ɪ v aɪ d ɪ d b aɪ",
    "EQUALS": "iː k w əl z | iː k əl z | iː k w əl l z | iː ɡ w əl z | iː k w əl s | iː k w əl l s | iː k w l z | iː k w z", "NEWLINE": "n uː l aɪ n", "DEDENT": "d ɛ d ə n t",
}
NUMBERS = {
    "0": "z iə ɹ oʊ | z ɪ ɹ oʊ | z iː ɹ oʊ", "1": "w ʌ n | w æ n", "2": "t uː", "3": "θ ɹ iː", "5": "f aɪ v", "6": "s ɪ k s",
    "7": "s ɛ v ə n", "8": "eɪ t", "9": "n aɪ n", "10": "t ɛ n",
}                             # 4 sounds like "for"; the state decides (see operand)
WORDS = {
    "a": "eɪ", "b": "b iː", "c": "s iː", "d": "d iː", "e": "iː", "f": "ɛ f", "g": "dʒ iː", "h": "eɪ tʃ",
    "i": "aɪ", "j": "dʒ eɪ", "k": "k eɪ", "l": "ɛ l", "m": "ɛ m", "n": "ɛ n", "o": "oʊ", "p": "p iː",
    "q": "k ju", "r": "ɑːɹ", "s": "ɛ s", "t": "t iː", "u": "ju", "v": "v iː", "w": "d ʌ b əl ju",
    "x": "ɛ k s", "y": "w aɪ", "z": "z iː",
    "item": "aɪ t ə m | aɪ d ə m", "items": "aɪ t ə m z | aɪ d ə m z", "list": "l ɪ s t", "row": "ɹ oʊ",
    "column": "k ɑː l ʌ m", "value": "v æ l ju", "values": "v æ l ju z", "key": "k iː", "keys": "k iː z",
    "name": "n eɪ m", "names": "n eɪ m z", "node": "n oʊ d", "count": "k aʊ n t",
    "total": "t oʊ t əl | t oʊ d əl", "result": "ɹ ɪ z ʌ l t | ɹ iː z ʌ l t",
    "data": "d eɪ t ə | d eɪ d ə | d æ d ə | d eɪ d ɚ", "index": "ɪ n d ɛ k s", "max": "m æ k s", "min": "m ɪ n",
    "size": "s aɪ z", "start": "s t ɑːɹ t", "user": "ju z ɚ", "file": "f aɪ l", "path": "p æ θ",
    "line": "l aɪ n", "word": "w ɜː d", "text": "t ɛ k s t", "number": "n ʌ m b ɚ", "score": "s k ɔːɹ",
    "add": "æ d", "get": "ɡ ɛ t", "current": "k ɜː ɹ ə n t", "next": "n ɛ k s t",
    "self": "s ɛ l f", "hello": "h əl oʊ", "world": "w ɜː l d", "error": "ɛɹ ɚ | ɛ ɚ", "message": "m ɛ s ɪ dʒ",
    "yes": "j ɛ s",                                   # not "no": "node in" can sound like "no done"
}
# What the function commands write. ONE closes by itself after one value; RUN goes on to the end of
# the line. "done" ends either of them where you want it. Then: most values, may it be empty.
ONE, RUN, WHOLE = "one", "run", "whole"
FUNCTIONS = {
    "CALL_RANGE": ("range(", RUN, 3, False), "CALL_PRINT": ("print(", RUN, 8, True),
    "CALL_LEN": ("len(", ONE, 1, False), "CALL_SET": ("set(", ONE, 1, True), "CALL_SUM": ("sum(", ONE, 1, False),
    "CALL_INT": ("int(", ONE, 1, False), "CALL_FLOAT": ("float(", ONE, 1, False),
    "CALL_SORTED": ("sorted(", ONE, 1, False), "CALL_ENUMERATE": ("enumerate(", ONE, 1, False),
    "CALL_INPUT": ("input(", ONE, 1, True),
}
METHODS = {                                        # said after a value, which gives them their period
    "APPEND": (".append(", RUN, 1, False), "INSERT": (".insert(", RUN, 2, False),
    "REMOVE": (".remove(", RUN, 1, False), "REPLACE": (".replace(", RUN, 2, False),
    "POP": (".pop(", ONE, 1, True), "JOIN": (".join(", ONE, 1, False),
    "SORT": (".sort()", WHOLE, 0, True), "STRIP": (".strip()", WHOLE, 0, True),
    "SPLIT": (".split()", WHOLE, 0, True), "LOWER": (".lower()", WHOLE, 0, True),
    "UPPER": (".upper()", WHOLE, 0, True),
}
# What each command is spelled as after "lit" (literal), e.g. "lit set" -> set.
SPELLING = {"FOR": "for", "IN": "in", "DEF": "def", "RETURN": "return", "OF": "of", "LITERAL": "lit",
            "CASE_CAMEL": "camel", "CASE_SNAKE": "snake", "COMMA": "comma", "PLUS": "plus", "MINUS": "minus",
            "TIMES": "times", "DIVIDE": "divided", "EQUALS": "equals", "NEWLINE": "newline", "DEDENT": "dedent",
            "AT": "at", "DONE": "done", "STRING": "string", "CALL_RANGE": "range", "CALL_LEN": "length",
            "CALL_SET": "set", "CALL_SUM": "sum", "CALL_INT": "integer", "CALL_FLOAT": "float",
            "CALL_SORTED": "sorted", "CALL_ENUMERATE": "enumerate", "CALL_INPUT": "input", "CALL_PRINT": "print",
            **{m: m.lower() for m in METHODS}}
DIGIT_WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "5": "five", "6": "six", "7": "seven",
               "8": "eight", "9": "nine", "10": "ten"}
RESERVED = ("for", "in", "def", "return")          # never a whole name, only part of one

TOKENS = ["<none>", "UNKNOWN", "END"] + list(COMMANDS)
_first_number = len(TOKENS)
TOKENS += list(NUMBERS) + ["4"]
_first_word = len(TOKENS)
TOKENS += list(WORDS) + [w for w in [*SPELLING.values(), *DIGIT_WORDS.values()] if w not in WORDS]
TOKEN = {t: i for i, t in enumerate(TOKENS)}
UNKNOWN, END, ZERO = TOKEN["UNKNOWN"], TOKEN["END"], TOKEN["0"]
(FOR, IN, DEF, RETURN, CALL_SET, CALL_PRINT, AT, OF, DONE, STRING, LITERAL, CASE_CAMEL, CASE_SNAKE, COMMA,
 PLUS, MINUS, TIMES, DIVIDE, EQUALS, NEWLINE, DEDENT) = (TOKEN[t] for t in (
     "FOR IN DEF RETURN CALL_SET CALL_PRINT AT OF DONE STRING LITERAL CASE_CAMEL CASE_SNAKE COMMA "
     "PLUS MINUS TIMES DIVIDE EQUALS NEWLINE DEDENT").split())
FOUR, WORD_S, WORD_SET, WORD_ADD = TOKEN["4"], TOKEN["s"], TOKEN["set"], TOKEN["add"]


def _table(fn):
    """fn(token name, token id) for every token, as a list the compiler can read."""
    return [int(fn(name, i)) for i, name in enumerate(TOKENS)]


IS_NUMBER = _table(lambda t, i: _first_number <= i < _first_word)
IS_FUNCTION = _table(lambda t, i: t in FUNCTIONS)
IS_METHOD = _table(lambda t, i: t in METHODS)
# token -> the word it stands for: as a whole name, as part of a joined name, in a string, after "lit"
NAME_OF = _table(lambda t, i: WORD_S if i == CALL_SET else i if i >= _first_word and t not in RESERVED else
                 TOKEN[SPELLING[t]] if (t in FUNCTIONS or t in METHODS) and i != CALL_PRINT else 0)
JOINS_AS = _table(lambda t, i: i if i >= _first_number else TOKEN[SPELLING[t]] if t in FUNCTIONS and i != CALL_PRINT else 0)
IN_STRING = _table(lambda t, i: TOKEN[SPELLING[t]] if t in SPELLING else i if i >= _first_number else 0)
LITERALLY = _table(lambda t, i: TOKEN[SPELLING[t]] if t in SPELLING else TOKEN[DIGIT_WORDS[t]] if t in DIGIT_WORDS else i)
MARKS_NAME = (LITERAL, CASE_CAMEL, CASE_SNAKE)     # "lit", "camel" and "snake" come before a name
STARTS_NAME = _table(lambda t, i: NAME_OF[i] or i in MARKS_NAME)
STARTS_ATTRIBUTE = _table(lambda t, i: i >= _first_word or i in MARKS_NAME)
STARTS_VALUE = _table(lambda t, i: i >= _first_number or i in MARKS_NAME or i == STRING or
                      (t in FUNCTIONS and i != CALL_PRINT))
STARTS_OPERAND = _table(lambda t, i: STARTS_VALUE[i] or t in METHODS or i in (MINUS, CALL_PRINT))
ENDS_STATEMENT = _table(lambda t, i: i in (FOR, DEF, RETURN, CALL_PRINT, NEWLINE, DEDENT, END))

# ---- pieces of code the machine can write ---------------------------------
MAX_INDENT = 7
PIECES = [""]


def _piece(text):
    if text not in PIECES:
        PIECES.append(text)
    return PIECES.index(text)


PLAIN = _table(lambda t, i: _piece(t) if i >= _first_number else 0)
SNAKE = _table(lambda t, i: _piece("_" + t) if i >= _first_number else 0)
CAMEL = _table(lambda t, i: _piece(t[0].upper() + t[1:]) if i >= _first_number else 0)
FOR_HEAD, DEF_HEAD, RETURN_HEAD = _piece("for "), _piece("def "), _piece("return")
IN_WORD, GAP, ARG_GAP, ASSIGN, NEGATE, QUOTE = (_piece(p) for p in (" in ", " ", ", ", " = ", "-", '"'))
OPEN, CLOSE, OPEN_INDEX, CLOSE_INDEX, PERIOD, UNINDENT = (_piece(p) for p in ("(", ")", "[", "]", ".", "\b\b"))
SET_AFTER_ALL = _piece("\bset(")                   # "s" was written, but a value follows: it is set()
OPERATOR = _table(lambda t, i: _piece({PLUS: " + ", MINUS: " - ", TIMES: " * ", DIVIDE: " / "}.get(i, "")))
_calls = {**FUNCTIONS, **METHODS}
OPENS = _table(lambda t, i: _piece(_calls[t][0]) if t in _calls else 0)
NEW_LINE = [_piece("\n" + "  " * n) for n in range(MAX_INDENT + 1)]
FOR_BODY = [_piece(":\n" + "  " * (n + 1)) for n in range(MAX_INDENT)] + [0]
DEF_BODY = [_piece("):\n" + "  " * (n + 1)) for n in range(MAX_INDENT)] + [0]


LEFT, RIGHT = "\x02", "\x06"                       # move the cursor one character
FAR = 60                                           # "done" can move a bracket over fewer characters than this
DEPTH = 8
# TAKE_OUT[k][n]: n characters back stand k closing brackets. Go there, delete them, come back.
TAKE_OUT = [[_piece(LEFT * (n - k) + "\b" * k + RIGHT * (n - k)) if 1 <= k <= n else 0 for n in range(FAR)]
            for k in range(DEPTH + 1)]
# How much longer each piece makes the line. Taking out brackets is counted where it is done.
GROWTH = [0 if LEFT in p or not p.strip("\b") else len(p) - 2 * p.count("\b") for p in PIECES]


def render(pieces):
    """Piece numbers -> the text they leave."""
    return typed("".join(PIECES[p] for p in pieces))


def typed(keys):
    """Key presses -> the text they leave. "\\b" deletes the character before the cursor, LEFT and RIGHT move it."""
    out, at = [], 0
    for char in keys:
        if char == "\b":
            at -= 1
            del out[at]
        elif char in (LEFT, RIGHT):
            at += 1 if char == RIGHT else -1
        else:
            out.insert(at, char)
            at += 1
    return "".join(out)


# ---- word finder: a trie over the pronunciations ---------------------------
def pronunciations(text):
    """"f ɔː r | f ɚ" -> every phone-code sequence it allows."""
    found = []
    for variant in text.split("|"):
        spelled = " ".join(SAME_SOUND.get(p, p) if p in ("r", "g") else p for p in variant.split())
        for one, two in ONE_OR_TWO.items():
            spelled = f" {spelled} ".replace(f" {two} ", f" {one} ").strip()
        options = [spelled]
        for one, two in ONE_OR_TWO.items():
            options += [f" {o} ".replace(f" {one} ", f" {two} ").strip() for o in options if one in o.split()]
        for o in options:
            codes = tuple(phone_code(p) for p in o.split())
            assert OTHER not in codes, f"unknown sound in {o!r}"
            if codes not in found:
                found.append(codes)
    return found


def longest_word(codes, spoken):
    """How many sounds the longest word at the start of `codes` covers (0 if none)."""
    return max((n for n in range(1, len(codes) + 1) if codes[:n] in spoken), default=0)


def _can_split(codes, words):
    """Could these sounds be whole words one after the other, and perhaps the start of one more?"""
    return any(w[:len(codes)] == codes for w in words) or any(
        codes[:n] in words and _can_split(codes[n:], words) for n in range(1, len(codes)))


def _build_spoken(voice):
    """Phone codes -> the token(s) they stand for. voice: see `learn`."""
    words = {}
    for name, said in {**COMMANDS, **NUMBERS, **WORDS}.items():
        for codes in pronunciations(said):
            assert codes not in words, f"{name} sounds the same as {TOKENS[words[codes][0]]}"
            words[codes] = (TOKEN[name],)
    for name, said in voice.items():
        for sounds in said:
            words.setdefault(tuple(PHONE[p] for p in sounds.split()), (TOKEN[name],))
    # A word that ends in an r sound often gets a second one before a vowel ("score r equals").
    for codes, tokens in list(words.items()):
        if codes[-1] in (PHONE["ɚ"], PHONE["ɔːɹ"], PHONE["ɑːɹ"]) and tokens != (TOKEN["FOR"],):
            words.setdefault(codes + (PHONE["ɹ"],), tokens)
    # Before a vowel a final t is often said as a quick d ("get of"), unless that is another word.
    vowels = {PHONE[p] for p in "ɑː æ ə aʊ aɪ ɛ ɚ eɪ ɪ iː oʊ ɔɪ ʊ uː əl ɛɹ ɪɹ iə".split()}
    t_or_d = (PHONE["t"], PHONE["d"])
    for codes, tokens in list(words.items()):
        quick = codes[:-1] + (PHONE["d"],)
        if codes[-1] == PHONE["t"] and codes[-2] in vowels and not _can_split(quick, words):
            words[quick] = tokens
    # "a times" starts with the sounds of "eight". Wherever taking the longest match first
    # would split two words in the wrong place, list the pair as a phrase of its own.
    # A new phrase can cause a new wrong split, so repeat until none is left.
    spoken, before = dict(words), 0
    # Two ways in which a word runs into the next, allowed next to a command unless they can be heard
    # as other words: "equals zero" is said with one z, and "append string" without the d.
    for a, first in words.items():
        for b, second in words.items():
            shared = a[-1] == b[0] and min(first[0], second[0]) < _first_number
            if shared and (not _can_split(a + b[1:], words) or (first[0], second[0]) == (EQUALS, ZERO)):
                spoken[a + b[1:]] = first + second
            if ((IS_FUNCTION[first[0]] or IS_METHOD[first[0]]) and a[-1] in t_or_d and a[-2] == PHONE["n"]
                    and b[0] not in vowels and b[0] not in t_or_d and not _can_split(a[:-1] + b, words)):
                spoken[a[:-1] + b] = first + second
    while len(spoken) != before:
        before = len(spoken)
        for a, first in words.items():
            for b, second in words.items():
                if longest_word(a + b, spoken) != len(a) and a + b not in spoken:
                    spoken[a + b] = first + second
    return spoken


def _build_word_finder(SPOKEN):
    """Longest match, worked out ahead of time so each step is one table lookup.

    CHILD[node][phone]  the next node, 0 if no word continues that way
    WHOLE_*             the token that ends here (two for a phrase), 0 if none
    FAIL_*              when no word continues: up to two tokens to give up, and
                        the node that stands for the sounds left over
    """
    paths = sorted({codes[:n] for codes in SPOKEN for n in range(1, len(codes) + 1)}, key=lambda p: (len(p), p))
    node = {(): 0, **{p: i + 1 for i, p in enumerate(paths)}}
    child = [[node.get(p + (ph,), 0) for ph in range(len(PHONES))] for p in node]
    whole = [SPOKEN.get(p, ()) for p in node]

    def give_up(path):
        tokens, rest = [], path
        while not tokens or rest not in node:
            cut = longest_word(rest, SPOKEN)
            tokens += SPOKEN[rest[:cut]] if cut else (UNKNOWN,)
            rest = rest[cut:] if cut else ()   # never look for smaller words inside a failed one
        return tokens if len(tokens) <= 2 else [tokens[0], UNKNOWN], node[rest]

    def columns(found):
        return zip(*[(*tokens, 0, 0)[:2] for tokens in found])

    given_up = [([], 0)] + [give_up(p) for p in paths]
    return (child, *columns(whole), *columns([tokens for tokens, _ in given_up]), [rest for _, rest in given_up])


# ---- timing ----------------------------------------------------------------
FRAME_SECONDS = 0.02
TICKS = 3                                  # ticks per acoustic frame
WORD_PAUSE = 20 * TICKS                    # 0.4 s of silence ends a word (less can occur inside one)
END_PAUSE = 50 * TICKS                     # 1.0 s of silence ends a statement that can end
GIVE_UP_PAUSE = END_PAUSE - 8 * TICKS      # just before that, half-heard words are given up
FLUSH_FRAMES = 60                          # silence that is certain to finish everything


# ---- the state: a fixed-width list of whole numbers -------------------------
QUEUE_SIZE = 8
# The stack holds what has been opened: the statement, then its brackets. A bracket that closed by
# itself stays on it, with SINCE counting what was typed from that bracket on, so that "done" can
# still move it. CUR is the innermost one that is open, PARENT the one around each.
FIELDS = {"PREV": 1, "SILENCE": 1, "PENDING": 1, "NODE": 1, "QUEUE": QUEUE_SIZE, "QUEUED": 1, "STATE": 1,
          "SP": 1, "CUR": 1, "KIND": DEPTH + 1, "ROOM": DEPTH + 1, "PARENT": DEPTH + 1, "SINCE": DEPTH + 1,
          "INDENT": 1, "NEEDS_BODY": 1, "TARGET": 1, "LAST": 1, "REFUSED": 1,
          "LIT": 1, "CASE": 1, "JOINED": 1, "OUT": 1, "ERROR": 1}
_at, OFFSET = 0, {}
for _field, _width in FIELDS.items():
    OFFSET[_field] = _at
    _at += _width
WIDTH = _at
(PREV, SILENCE, PENDING, NODE, QUEUE, QUEUED, STATE, SP, CUR, KIND, ROOM, PARENT, SINCE, INDENT,
 NEEDS_BODY, TARGET, LAST, REFUSED, LIT, CASE, JOINED, OUT, ERROR) = OFFSET.values()   # slot 0 stands for "stack empty"

STATES = ["STATE_STATEMENT", "STATE_FOR_TARGET", "STATE_FOR_IN", "STATE_DEF_NAME", "STATE_DEF_OPEN",
          "STATE_PARAM_OPT", "STATE_PARAM", "STATE_PARAM_AFTER", "STATE_RETURN", "STATE_EXPR",
          "STATE_CALL_ARG", "STATE_CALL_OPT", "STATE_ATTRIBUTE", "STATE_STRING_START", "STATE_STRING", "STATE_AFTER"]
(STATE_STATEMENT, STATE_FOR_TARGET, STATE_FOR_IN, STATE_DEF_NAME, STATE_DEF_OPEN, STATE_PARAM_OPT,
 STATE_PARAM, STATE_PARAM_AFTER, STATE_RETURN, STATE_EXPR, STATE_CALL_ARG, STATE_CALL_OPT, STATE_ATTRIBUTE,
 STATE_STRING_START, STATE_STRING, STATE_AFTER) = range(len(STATES))
WANTS_NAME = [int(n in ("STATE_FOR_TARGET", "STATE_DEF_NAME", "STATE_PARAM_OPT", "STATE_PARAM",
                        "STATE_ATTRIBUTE")) for n in STATES]
AFTER_NAME = [{STATE_FOR_TARGET: STATE_FOR_IN, STATE_DEF_NAME: STATE_DEF_OPEN, STATE_PARAM_OPT: STATE_PARAM_AFTER,
               STATE_PARAM: STATE_PARAM_AFTER, STATE_ATTRIBUTE: STATE_AFTER}.get(i, 0) for i in range(len(STATES))]

KINDS = ["-", "one value", "index", "run", "for", "def", "return", "expression"]
K_NONE, K_ONE, K_INDEX, K_RUN, K_FOR, K_DEF, K_RETURN, K_EXPR = range(len(KINDS))
IS_CALL = [0, 1, 1, 1, 0, 0, 0, 0]
ONE_VALUE = [0, 1, 1, 0, 0, 0, 0, 0]               # closes by itself after one value
MAX_ROOM = 7                                       # commas still allowed after the first value
OPENS_KIND = _table(lambda t, i: {ONE: K_ONE, RUN: K_RUN}.get(_calls[t][1], 0) if t in _calls else 0)
OPENS_ROOM = _table(lambda t, i: _calls[t][2] - 1 if t in _calls and _calls[t][2] else 0)
OPENS_STATE = _table(lambda t, i: (STATE_CALL_OPT if _calls[t][3] else STATE_CALL_ARG) if t in _calls else 0)
# What the value just written was. An "auto" one ends with a bracket that closed by itself.
LASTS = ["number", "name", "index", "auto index", "result", "auto result", "the word set"]
L_NUMBER, L_NAME, L_INDEX, L_AUTO_INDEX, L_RESULT, L_AUTO_RESULT, L_WAS_SET = range(len(LASTS))
CLOSED_ITSELF = [0, 0, 0, 1, 0, 1, 0]
ASSIGNABLE = [0, 1, 1, 1, 0, 0, 0]
CAMEL_CASE, SNAKE_CASE = 1, 2
ERRORS = ["", "sound not recognised", "does not fit here", "nested too deeply", "speaking too fast",
          "too much was written since"]
E_UNKNOWN, E_MISFIT, E_DEPTH, E_QUEUE, E_FAR = 1, 2, 3, 4, 5

LIMITS = [0] * WIDTH                       # the largest value each number can hold
for _field, _limit in {
        "PREV": len(PHONES) - 1, "SILENCE": END_PAUSE, "PENDING": len(PHONES) - 1, "NODE": 0,
        "QUEUE": len(TOKENS) - 1, "QUEUED": QUEUE_SIZE, "STATE": len(STATES) - 1, "SP": DEPTH,
        "CUR": DEPTH, "KIND": len(KINDS) - 1, "ROOM": MAX_ROOM, "PARENT": DEPTH, "SINCE": FAR,
        "INDENT": MAX_INDENT, "NEEDS_BODY": 1, "TARGET": DEPTH + 1, "LAST": len(LASTS) - 1, "REFUSED": 1,
        "LIT": 1, "CASE": 2, "JOINED": 1, "OUT": len(PIECES) - 1, "ERROR": len(ERRORS) - 1}.items():
    for _k in range(FIELDS[_field]):
        LIMITS[OFFSET[_field] + _k] = _limit
for _slot in (KIND, ROOM, PARENT, SINCE):
    LIMITS[_slot] = 0


def learn(voice):
    """Work out the word finder, with one speaker's own pronunciations added: {"CALL_LEN": ["l ɪ ŋ θ"], ...}."""
    global SPOKEN, CHILD, WHOLE_FIRST, WHOLE_SECOND, FAIL_FIRST, FAIL_SECOND, FAIL_NODE, IS_LEAF, SPLITS
    SPOKEN = _build_spoken(voice)
    CHILD, WHOLE_FIRST, WHOLE_SECOND, FAIL_FIRST, FAIL_SECOND, FAIL_NODE = _build_word_finder(SPOKEN)
    IS_LEAF = [int(not any(row)) for row in CHILD]
    # Two whole words that could still have become one longer word ("print i": "print is..."): no need to wait long.
    SPLITS = [int(n != 0 and WHOLE_FIRST[n] == 0 and UNKNOWN not in (FAIL_FIRST[n], FAIL_SECOND[n])
                  and WHOLE_FIRST[FAIL_NODE[n]] != 0) for n in range(len(CHILD))]
    LIMITS[NODE] = len(CHILD) - 1

    def give_ups(n, phone):
        return 0 if CHILD[n][phone] or n == 0 else 1 + give_ups(FAIL_NODE[n], phone)

    assert max(give_ups(n, p) for n in range(len(CHILD)) for p in range(1, len(PHONES))) < TICKS


learn({})


def new_state(indent=0):
    s = [0] * WIDTH
    s[SILENCE] = END_PAUSE                 # nothing said yet, so nothing to end
    s[INDENT] = indent
    return s


# ---- hearing (compiled) ------------------------------------------------------
def push_token(s, token):
    if s[QUEUED] < QUEUE_SIZE:
        s[QUEUE + s[QUEUED]] = token
        s[QUEUED] = s[QUEUED] + 1
    else:
        s[ERROR] = E_QUEUE


def push_two(s, first, second):
    push_token(s, first)
    if second != 0:
        push_token(s, second)


def finish_word(s, node):
    push_two(s, WHOLE_FIRST[node], WHOLE_SECOND[node])
    s[NODE] = 0


def give_up_word(s):
    """No word continues this way: hand over what was complete and keep the rest."""
    push_two(s, FAIL_FIRST[s[NODE]], FAIL_SECOND[s[NODE]])
    s[NODE] = FAIL_NODE[s[NODE]]


def hear(s, phone):
    # CTC collapse: a repeated frame is the same sound, a blank separates two sounds.
    if phone == BLANK:
        if s[SILENCE] < END_PAUSE:
            s[SILENCE] = s[SILENCE] + 1
            if s[SILENCE] == END_PAUSE:
                push_token(s, END)
    else:
        s[SILENCE] = 0
        if phone != s[PREV]:
            s[PENDING] = phone
    s[PREV] = phone

    # Sounds to words.
    if s[PENDING] != 0:
        node = CHILD[s[NODE]][s[PENDING]]
        if node != 0:
            s[PENDING] = 0
            if IS_LEAF[node]:              # no longer word starts this way: done
                finish_word(s, node)
            else:
                s[NODE] = node
        elif s[NODE] == 0:
            s[PENDING] = 0
            push_token(s, UNKNOWN)
        else:
            give_up_word(s)
    elif s[SILENCE] >= WORD_PAUSE and s[SILENCE] < END_PAUSE:
        if WHOLE_FIRST[s[NODE]] != 0:
            finish_word(s, s[NODE])
        elif SPLITS[s[NODE]] or (s[SILENCE] >= GIVE_UP_PAUSE and s[NODE] != 0):
            give_up_word(s)


# ---- writing (compiled) --------------------------------------------------------
def open_node(s, kind, room, state, piece):
    if s[SP] < DEPTH:
        s[SP] = s[SP] + 1
        s[KIND + s[SP]] = kind
        s[ROOM + s[SP]] = room
        s[PARENT + s[SP]] = s[CUR]
        s[CUR] = s[SP]
        s[STATE] = state
        s[OUT] = piece
    else:
        s[ERROR] = E_DEPTH


def forget_above(s, level):
    """Brackets above this level that closed by themselves can no longer be moved."""
    for k in range(1, DEPTH + 1):
        if k > level:
            s[SINCE + k] = 0
    s[SP] = level


def close_call(s, by_itself):
    """Write the closing bracket of the innermost open call or index."""
    cur = s[CUR]
    if by_itself:
        if not CLOSED_ITSELF[s[LAST]]:     # its own last bracket is not right before this one
            forget_above(s, cur)
        s[SINCE + cur] = 1
    else:
        forget_above(s, cur - 1)
    if s[KIND + cur] == K_INDEX:
        s[OUT] = CLOSE_INDEX
        s[LAST] = L_INDEX + by_itself
    else:
        s[OUT] = CLOSE
        s[LAST] = L_RESULT + by_itself
    s[CUR] = s[PARENT + cur]
    s[STATE] = STATE_AFTER


def close_statement(s):
    kind = s[KIND + s[CUR]]
    forget_above(s, 0)
    s[CUR] = 0
    s[TARGET] = 0
    s[STATE] = STATE_STATEMENT
    if kind == K_FOR:
        s[OUT] = FOR_BODY[s[INDENT]]
    elif kind == K_DEF:
        s[OUT] = DEF_BODY[s[INDENT]]
    else:
        s[OUT] = NEW_LINE[s[INDENT]]
    if kind == K_FOR or kind == K_DEF:
        s[INDENT] = s[INDENT] + 1
        s[NEEDS_BODY] = 1
    else:
        s[NEEDS_BODY] = 0


def close_done(s):
    """"done" closes the latest bracket opened. If that one has closed by itself, take its closing
    bracket out again, with those around it that closed at the same spot, and look at "done" anew."""
    used = 1
    top = s[SP]
    since = s[SINCE + top]
    if since == 0:
        if IS_CALL[s[KIND + top]]:
            close_call(s, 0)
        else:
            s[ERROR] = E_MISFIT
    elif since == FAR:
        s[ERROR] = E_FAR
    else:
        count = 0
        for k in range(1, DEPTH + 1):
            if s[SINCE + k] != 0 and s[SINCE + k] <= since:
                count = count + 1
        for k in range(1, DEPTH + 1):
            if s[SINCE + k] <= since:
                s[SINCE + k] = 0
            elif s[SINCE + k] < FAR:
                s[SINCE + k] = s[SINCE + k] - count
        s[OUT] = TAKE_OUT[count][since - 1]
        s[CUR] = top
        if s[TARGET] == top + 1:           # the operator that spoilt the target is now inside brackets
            s[TARGET] = 1
        used = 0
    return used


def write_name(s, word):
    s[OUT] = PLAIN[word]
    s[LAST] = L_NAME
    if s[CASE] != 0:
        s[JOINED] = 1


def statement(s, token):
    used = 1
    if token == FOR or token == DEF:
        if s[INDENT] == MAX_INDENT:
            s[ERROR] = E_DEPTH
        elif token == FOR:
            open_node(s, K_FOR, 0, STATE_FOR_TARGET, FOR_HEAD)
        else:
            open_node(s, K_DEF, 0, STATE_DEF_NAME, DEF_HEAD)
    elif token == RETURN:
        open_node(s, K_RETURN, 0, STATE_RETURN, RETURN_HEAD)
    elif token == DEDENT:
        if s[INDENT] > 0 and s[NEEDS_BODY] == 0:
            s[INDENT] = s[INDENT] - 1
            s[OUT] = UNINDENT
        else:
            s[ERROR] = E_MISFIT
    elif STARTS_OPERAND[token]:
        open_node(s, K_EXPR, 0, STATE_EXPR, 0)
        s[TARGET] = 1
        used = 0
    elif token != NEWLINE and token != END:
        s[ERROR] = E_MISFIT
    return used


def name(s, token):
    used = 1
    word = NAME_OF[token]
    if token == CALL_SET and s[CASE] != 0:
        word = WORD_SET
    if word != 0:
        write_name(s, word)
        s[STATE] = AFTER_NAME[s[STATE]]
    elif s[STATE] == STATE_PARAM_OPT and ENDS_STATEMENT[token]:
        close_statement(s)
        used = 0
    elif token != END:
        s[ERROR] = E_MISFIT
    return used


def operand(s, token):
    """A value is expected: a name, a number, a string, or a call."""
    used = 1
    in_call = s[STATE] == STATE_CALL_ARG or s[STATE] == STATE_CALL_OPT
    if token == FOR:
        token = FOUR                       # a value is wanted, so this is the number
    word = NAME_OF[token]
    if token == CALL_SET and s[CASE] != 0:
        word = WORD_SET
    if (IS_FUNCTION[token] and s[CASE] == 0 and not (token == CALL_SET and in_call)
            and not (token == CALL_PRINT and s[STATE] == STATE_CALL_OPT)):
        open_node(s, OPENS_KIND[token], OPENS_ROOM[token], OPENS_STATE[token], OPENS[token])
    elif word != 0:
        if token == CALL_SET and s[CASE] == 0:
            s[OUT] = PLAIN[word]           # inside a call "set" is the name s, until a value follows it
            s[LAST] = L_WAS_SET
        else:
            write_name(s, word)
        s[STATE] = STATE_AFTER
    elif IS_NUMBER[token]:
        s[OUT] = PLAIN[token]
        s[LAST] = L_NUMBER
        s[STATE] = STATE_AFTER
    elif token == STRING:
        s[OUT] = QUOTE
        s[STATE] = STATE_STRING_START
    elif token == MINUS:
        s[OUT] = NEGATE
        if in_call:
            s[STATE] = STATE_CALL_ARG
        elif s[TARGET] == 1:
            s[TARGET] = 0
    elif s[STATE] == STATE_CALL_OPT and (ENDS_STATEMENT[token] or OPERATOR[token] != 0 or token == COMMA):
        close_call(s, 0)
        used = 0
    elif s[STATE] == STATE_CALL_OPT and token == DONE:
        close_call(s, 0)
    elif token != END and not (token == OF and in_call):
        s[ERROR] = E_MISFIT
    return used


def string_word(s, token):
    """Between "string" and "done" every word is written as it is said."""
    used = 1
    if token == DONE:
        s[OUT] = QUOTE
        s[LAST] = L_RESULT
        s[STATE] = STATE_AFTER
    elif token != LITERAL and token != END:
        if s[STATE] == STATE_STRING:
            s[OUT] = GAP
            s[STATE] = STATE_STRING_START
            used = 0
        else:
            s[OUT] = PLAIN[IN_STRING[token]]
            s[STATE] = STATE_STRING
    return used


def after_operand(s, token):
    """A value is complete: continue it, continue the expression, or close what cannot take the token."""
    used = 1
    cur = s[CUR]
    kind = s[KIND + cur]
    last = s[LAST]
    if token == WORD_ADD and s[LIT] == 0:
        token = AT                         # "at i" and "add i" sound the same, and here only "at" is likely
    if token == DONE:
        used = close_done(s)
    elif s[REFUSED] and STARTS_ATTRIBUTE[token]:
        s[ERROR] = E_MISFIT                # a word was lost before this name, so do not join them
    elif last == L_WAS_SET and (STARTS_VALUE[token] or token == OF):
        if s[SP] < DEPTH:
            used = 0
        open_node(s, K_ONE, 0, STATE_CALL_ARG, SET_AFTER_ALL)
    elif kind == K_INDEX and (STARTS_ATTRIBUTE[token] or IS_METHOD[token] or token == AT):
        close_call(s, 1)                   # an index is one word: the rest belongs to the whole
        used = 0
    elif last != L_NUMBER and STARTS_ATTRIBUTE[token]:
        s[OUT] = PERIOD                    # two names in a row: the second is part of the first
        s[STATE] = STATE_ATTRIBUTE
        used = 0
    elif last != L_NUMBER and token == AT:
        open_node(s, K_INDEX, 0, STATE_CALL_ARG, OPEN_INDEX)
    elif last == L_NAME and token == OF:
        open_node(s, K_RUN, MAX_ROOM, STATE_CALL_OPT, OPEN)
    elif last != L_NUMBER and IS_METHOD[token]:
        if OPENS_KIND[token] != 0:
            open_node(s, OPENS_KIND[token], OPENS_ROOM[token], OPENS_STATE[token], OPENS[token])
        else:
            s[OUT] = OPENS[token]
            s[LAST] = L_RESULT
    elif ONE_VALUE[kind] and (OPERATOR[token] != 0 or token == COMMA or token == EQUALS or ENDS_STATEMENT[token]):
        close_call(s, 1)
        used = 0
    elif OPERATOR[token] != 0:
        s[OUT] = OPERATOR[token]
        if kind == K_RUN:
            s[STATE] = STATE_CALL_ARG
        else:
            s[STATE] = STATE_EXPR
        if kind == K_EXPR and s[TARGET] == 1:
            if s[SP] > cur:                # "done" may still move this operator into a bracket
                s[TARGET] = s[SP] + 1
            else:
                s[TARGET] = 0
    elif token == COMMA and kind == K_RUN and s[ROOM + cur] > 0:
        forget_above(s, cur)
        s[ROOM + cur] = s[ROOM + cur] - 1
        s[OUT] = ARG_GAP
        s[STATE] = STATE_CALL_ARG
    elif token == EQUALS and kind == K_EXPR and s[TARGET] == 1 and ASSIGNABLE[last]:
        forget_above(s, cur)
        s[OUT] = ASSIGN
        s[STATE] = STATE_EXPR
        s[TARGET] = 0
    elif kind == K_RUN and (ENDS_STATEMENT[token] or token == COMMA):
        close_call(s, 0)
        used = 0
    elif ENDS_STATEMENT[token]:
        close_statement(s)
        used = 0
    else:
        s[ERROR] = E_MISFIT
    return used


def continue_name(s, token):
    """Inside "snake ..." or "camel ...": join another word, or let the name end."""
    used = 1
    word = JOINS_AS[token]
    if word != 0:
        if s[CASE] == SNAKE_CASE:
            s[OUT] = SNAKE[word]
        else:
            s[OUT] = CAMEL[word]
    elif token != LITERAL:
        s[CASE] = 0
        s[JOINED] = 0
        used = 0
    return used


def take_token(s, spoken):
    """One token, one action. Returns 0 if the token must be looked at again next tick."""
    used = 1
    token = spoken
    if s[LIT]:
        token = LITERALLY[spoken]
    state = s[STATE]
    if token == UNKNOWN:
        s[ERROR] = E_UNKNOWN
    elif s[JOINED]:
        used = continue_name(s, token)
    elif state == STATE_STRING_START or state == STATE_STRING:
        used = string_word(s, token)
    elif state == STATE_DEF_OPEN:
        if STARTS_NAME[token] or ENDS_STATEMENT[token] or token == OF:
            s[OUT] = OPEN
            s[STATE] = STATE_PARAM_OPT
            if token != OF:
                used = 0
        else:
            s[ERROR] = E_MISFIT
    elif state == STATE_RETURN and (STARTS_OPERAND[token] or token == FOR):
        s[OUT] = GAP
        s[STATE] = STATE_EXPR
        used = 0
    elif state == STATE_RETURN and ENDS_STATEMENT[token]:
        close_statement(s)
        used = 0
    elif state == STATE_FOR_IN or state == STATE_RETURN:
        if token == IN and state == STATE_FOR_IN:
            s[OUT] = IN_WORD
            s[STATE] = STATE_EXPR
        elif token != END:
            s[ERROR] = E_MISFIT
    elif state == STATE_PARAM_AFTER:
        if token == COMMA:
            s[OUT] = ARG_GAP
            s[STATE] = STATE_PARAM
        elif ENDS_STATEMENT[token]:
            close_statement(s)
            used = 0
        else:
            s[ERROR] = E_MISFIT
    elif state == STATE_AFTER:
        used = after_operand(s, token)
    elif token == LITERAL:                 # every state below here can take a name
        used = 1
    elif token == CASE_CAMEL:
        s[CASE] = CAMEL_CASE
    elif token == CASE_SNAKE:
        s[CASE] = SNAKE_CASE
    elif state == STATE_STATEMENT:
        used = statement(s, token)
    elif WANTS_NAME[state]:
        used = name(s, token)
    else:
        used = operand(s, token)

    if used and spoken != END and spoken != UNKNOWN:
        # "lit" and "snake"/"camel" apply to the next word only.
        if s[CASE] != 0 and s[JOINED] == 0 and token != LITERAL and token != CASE_CAMEL and token != CASE_SNAKE:
            s[CASE] = 0
        if token == LITERAL and s[ERROR] == 0:
            s[LIT] = 1
        else:
            s[LIT] = 0
    if s[ERROR] != 0 and state == STATE_AFTER:
        s[REFUSED] = 1
    elif s[OUT] != 0:
        s[REFUSED] = 0
    return used


def count_written(s):
    """Add what the last tick wrote to the distance of every bracket that closed by itself."""
    grown = GROWTH[s[OUT]]
    for k in range(1, DEPTH + 1):
        if s[SINCE + k] != 0:
            if s[SINCE + k] + grown < FAR:
                s[SINCE + k] = s[SINCE + k] + grown
            else:
                s[SINCE + k] = FAR


def write(s):
    if s[QUEUED] > 0:
        used = take_token(s, s[QUEUE])
        if used:
            for k in range(QUEUE_SIZE - 1):
                s[QUEUE + k] = s[QUEUE + k + 1]
            s[QUEUE + QUEUE_SIZE - 1] = 0
            s[QUEUED] = s[QUEUED] - 1


def tick(s, phone):
    """One step of the machine. s[OUT] is the piece written, s[ERROR] what went wrong."""
    count_written(s)
    s[OUT] = 0
    s[ERROR] = 0
    hear(s, phone)
    write(s)


# ---- running it ------------------------------------------------------------------
def run(frames, state=None):
    """Phone codes, one per acoustic frame -> (pieces written, errors, final state)."""
    s = new_state() if state is None else state
    pieces, errors = [], []
    for phone in frames:
        for _ in range(TICKS):
            tick(s, phone)
            if s[OUT]:
                pieces.append(s[OUT])
            if s[ERROR]:
                errors.append(s[ERROR])
    return pieces, errors, s


def frames_from_phonemes(text, hold=2, gap=2):
    """"f ɔːɹ aɪ" -> frames as the acoustic model would write them. "/" is a 0.5 s pause."""
    frames = []
    for p in text.split():
        if p == "/":
            frames += [BLANK] * 25
        else:
            frames += [phone_code(p)] * hold + [BLANK] * gap
    return frames


def transcribe(phonemes):
    """A phoneme string -> the code, with the silence at the end that finishes it."""
    pieces, errors, _ = run(frames_from_phonemes(phonemes) + [BLANK] * FLUSH_FRAMES)
    return render(pieces), errors
