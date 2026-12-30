"""Phonemes in, Python code out: the reference state machine.

This file is the specification. `tick` and the functions it calls are plain
branches over a fixed-width list of small whole numbers, and `compiler.py`
turns *these same functions* into network weights. Nothing here guesses: a
sound that matches no listed pronunciation, or a word that does not fit where
it was said, is reported as an error and writes nothing.

    for i in range length of set   ->   for i in range(len(s)):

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
ONE_OR_TWO = {"ɔːɹ": "ɔː ɹ", "ɑːɹ": "ɑː ɹ", "əl": "ə l", "ju": "j uː", "iə": "iː ə"}
BLANK, OTHER = 0, 1           # phone codes: silence, and any sound English does not use
PHONES = ["<blank>", "<other>"] + (
    "ɑː æ ə aʊ aɪ b tʃ d ð ɛ ɚ eɪ f ɡ h ɪ iː dʒ k l m n ŋ oʊ ɔɪ p ɹ s ʃ t θ ʊ uː v w j z ʒ "
    "ɔːɹ ɑːɹ əl ju iə").split()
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
    "FOR": "f ɔː r | f ɚ | f ɹ | f oʊ | f ɔːɹ ɹ | f ɚ ɹ | f oʊ ɹ", "IN": "ɪ n | ə n | æ n", "DEF": "d ɛ f", "RETURN": "ɹ ɪ t ɜː n | ɹ iː t ɜː n",
    "CALL_RANGE": "r eɪ n dʒ", "CALL_LEN": "l ɛ ŋ θ ʌ v | l ɛ ŋ k θ ʌ v",
    "CALL_SET": "s ɛ t", "OF": "ʌ v",
    "LITERAL": "l ɪ t", "CASE_CAMEL": "k æ m əl", "CASE_SNAKE": "s n eɪ k",
    "COMMA": "k ɑː m ə | k ɑː m ɚ", "PLUS": "p l ʌ s", "MINUS": "m aɪ n ə s", "TIMES": "t aɪ m z",
    "EQUALS": "iː k w əl z | iː k əl z | iː k w əl l z", "NEWLINE": "n uː l aɪ n", "DEDENT": "d ɛ d ə n t",
}
NUMBERS = {
    "0": "z iə ɹ oʊ | z ɪ ɹ oʊ", "1": "w ʌ n", "2": "t uː", "3": "θ ɹ iː", "5": "f aɪ v", "6": "s ɪ k s",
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
    "data": "d eɪ t ə | d eɪ d ə | d æ d ə", "index": "ɪ n d ɛ k s", "max": "m æ k s", "min": "m ɪ n",
    "size": "s aɪ z", "start": "s t ɑːɹ t", "user": "ju z ɚ", "file": "f aɪ l", "path": "p æ θ",
    "line": "l aɪ n", "word": "w ɜː d", "text": "t ɛ k s t", "number": "n ʌ m b ɚ", "score": "s k ɔːɹ",
    "add": "æ d", "get": "ɡ ɛ t", "length": "l ɛ ŋ θ | l ɛ ŋ k θ", "sum": "s ʌ m", "current": "k ɜː ɹ ə n t", "next": "n ɛ k s t",
}
# What each command is spelled as after "lit" (literal), e.g. "lit set" -> set.
SPELLING = {"FOR": "for", "IN": "in", "DEF": "def", "RETURN": "return", "CALL_RANGE": "range",
            "CALL_LEN": "len", "CALL_SET": "set", "OF": "of", "LITERAL": "lit", "CASE_CAMEL": "camel",
            "CASE_SNAKE": "snake", "COMMA": "comma", "PLUS": "plus", "MINUS": "minus", "TIMES": "times",
            "EQUALS": "equals", "NEWLINE": "newline", "DEDENT": "dedent"}
DIGIT_WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "5": "five", "6": "six", "7": "seven",
               "8": "eight", "9": "nine", "10": "ten"}
RESERVED = ("for", "in", "def", "return")          # never a whole name, only part of one

TOKENS = ["<none>", "UNKNOWN", "END"] + list(COMMANDS)
_first_number = len(TOKENS)
TOKENS += list(NUMBERS) + ["4"]
_first_word = len(TOKENS)
TOKENS += list(WORDS) + [w for w in [*SPELLING.values(), *DIGIT_WORDS.values()] if w not in WORDS]
TOKEN = {t: i for i, t in enumerate(TOKENS)}
UNKNOWN, END = TOKEN["UNKNOWN"], TOKEN["END"]
(FOR, IN, DEF, RETURN, CALL_RANGE, CALL_LEN, CALL_SET, OF, LITERAL, CASE_CAMEL, CASE_SNAKE, COMMA,
 PLUS, MINUS, TIMES, EQUALS, NEWLINE, DEDENT) = (TOKEN[t] for t in COMMANDS)
FOUR, WORD_S, WORD_SET = TOKEN["4"], TOKEN["s"], TOKEN["set"]


def _table(fn):
    """fn(token name, token id) for every token, as a list the compiler can read."""
    return [int(fn(name, i)) for i, name in enumerate(TOKENS)]


IS_NUMBER = _table(lambda t, i: _first_number <= i < _first_word)
# token -> the word it stands for: as a whole name, as part of a joined name, after "lit"
NAME_OF = _table(lambda t, i: WORD_S if i == CALL_SET else i if i >= _first_word and t not in RESERVED else 0)
JOINS_AS = _table(lambda t, i: i if i >= _first_number else TOKEN[SPELLING[t]] if i in (CALL_SET, CALL_RANGE) else 0)
LITERALLY = _table(lambda t, i: TOKEN[SPELLING[t]] if t in SPELLING else TOKEN[DIGIT_WORDS[t]] if t in DIGIT_WORDS else i)
STARTS_OPERAND = _table(lambda t, i: i >= _first_number or i in (
    CALL_RANGE, CALL_LEN, CALL_SET, MINUS, LITERAL, CASE_CAMEL, CASE_SNAKE))
STARTS_NAME = _table(lambda t, i: i >= _first_word or i in (CALL_SET, LITERAL, CASE_CAMEL, CASE_SNAKE))
ENDS_STATEMENT = _table(lambda t, i: i in (FOR, DEF, RETURN, NEWLINE, DEDENT, END))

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
RANGE_OPEN, LEN_OPEN, SET_OPEN = _piece("range("), _piece("len("), _piece("set(")
IN_WORD, GAP, ARG_GAP, ASSIGN, NEGATE = (_piece(p) for p in (" in ", " ", ", ", " = ", "-"))
OPEN, CLOSE, UNINDENT = _piece("("), _piece(")"), _piece("\b\b")
OPERATOR = _table(lambda t, i: _piece({PLUS: " + ", MINUS: " - ", TIMES: " * "}.get(i, "")))
NEW_LINE = [_piece("\n" + "  " * n) for n in range(MAX_INDENT + 1)]
FOR_BODY = [_piece(":\n" + "  " * (n + 1)) for n in range(MAX_INDENT)] + [0]
DEF_BODY = [_piece("):\n" + "  " * (n + 1)) for n in range(MAX_INDENT)] + [0]


def render(pieces):
    """Piece numbers -> text. "\\b" deletes the character before it, as the key does."""
    out = []
    for char in "".join(PIECES[p] for p in pieces):
        if char == "\b":
            out.pop()
        else:
            out.append(char)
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


def _build_spoken():
    """Phone codes -> the token(s) they stand for."""
    words = {}
    for name, said in {**COMMANDS, **NUMBERS, **WORDS}.items():
        for codes in pronunciations(said):
            assert codes not in words, f"{name} sounds the same as {TOKENS[words[codes][0]]}"
            words[codes] = (TOKEN[name],)
    # "a times" starts with the sounds of "eight". Wherever taking the longest match first
    # would split two words in the wrong place, list the pair as a phrase of its own.
    # A new phrase can cause a new wrong split, so repeat until none is left.
    spoken, before = dict(words), 0
    while len(spoken) != before:
        before = len(spoken)
        for a, first in words.items():
            for b, second in words.items():
                if longest_word(a + b, spoken) != len(a) and a + b not in spoken:
                    spoken[a + b] = first + second
    return spoken


SPOKEN = _build_spoken()


def _build_word_finder():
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


CHILD, WHOLE_FIRST, WHOLE_SECOND, FAIL_FIRST, FAIL_SECOND, FAIL_NODE = _build_word_finder()
IS_LEAF = [int(not any(row)) for row in CHILD]

# ---- timing ----------------------------------------------------------------
FRAME_SECONDS = 0.02
TICKS = 3                                  # ticks per acoustic frame
WORD_PAUSE = 20 * TICKS                    # 0.4 s of silence ends a word (less can occur inside one)
END_PAUSE = 50 * TICKS                     # 1.0 s of silence ends a statement that can end
GIVE_UP_PAUSE = END_PAUSE - 8 * TICKS      # just before that, half-heard words are given up
FLUSH_FRAMES = 60                          # silence that is certain to finish everything


def _give_ups(n, phone):
    return 0 if CHILD[n][phone] or n == 0 else 1 + _give_ups(FAIL_NODE[n], phone)


assert max(_give_ups(n, p) for n in range(len(CHILD)) for p in range(1, len(PHONES))) < TICKS

# ---- the state: a fixed-width list of whole numbers -------------------------
DEPTH, QUEUE_SIZE = 8, 8
FIELDS = {"PREV": 1, "SILENCE": 1, "PENDING": 1, "NODE": 1, "QUEUE": QUEUE_SIZE, "QUEUED": 1, "STATE": 1,
          "SP": 1, "KIND": DEPTH + 1, "COMMAS": DEPTH + 1, "INDENT": 1, "NEEDS_BODY": 1, "SOLE_NAME": 1,
          "LIT": 1, "CASE": 1, "JOINED": 1, "OUT": 1, "ERROR": 1}
_at, OFFSET = 0, {}
for _field, _width in FIELDS.items():
    OFFSET[_field] = _at
    _at += _width
WIDTH = _at
(PREV, SILENCE, PENDING, NODE, QUEUE, QUEUED, STATE, SP, KIND, COMMAS, INDENT, NEEDS_BODY, SOLE_NAME,
 LIT, CASE, JOINED, OUT, ERROR) = OFFSET.values()     # KIND[0] and COMMAS[0] stand for "stack empty"

STATES = ["STATE_STATEMENT", "STATE_FOR_TARGET", "STATE_FOR_IN", "STATE_DEF_NAME", "STATE_DEF_OPEN",
          "STATE_PARAM_OPT", "STATE_PARAM", "STATE_PARAM_AFTER", "STATE_RETURN", "STATE_EXPR",
          "STATE_CALL_ARG", "STATE_CALL_OPT", "STATE_AFTER"]
(STATE_STATEMENT, STATE_FOR_TARGET, STATE_FOR_IN, STATE_DEF_NAME, STATE_DEF_OPEN, STATE_PARAM_OPT,
 STATE_PARAM, STATE_PARAM_AFTER, STATE_RETURN, STATE_EXPR, STATE_CALL_ARG, STATE_CALL_OPT,
 STATE_AFTER) = range(len(STATES))
WANTS_NAME = [int(n in ("STATE_FOR_TARGET", "STATE_DEF_NAME", "STATE_PARAM_OPT", "STATE_PARAM")) for n in STATES]
AFTER_NAME = [{STATE_FOR_TARGET: STATE_FOR_IN, STATE_DEF_NAME: STATE_DEF_OPEN, STATE_PARAM_OPT: STATE_PARAM_AFTER,
               STATE_PARAM: STATE_PARAM_AFTER}.get(i, 0) for i in range(len(STATES))]

KINDS = ["-", "range", "len", "set", "for", "def", "return", "expression"]
K_NONE, K_RANGE, K_LEN, K_SET, K_FOR, K_DEF, K_RETURN, K_EXPR = range(len(KINDS))
IS_CALL = [0, 1, 1, 1, 0, 0, 0, 0]
MAX_COMMAS = 2                             # range takes 1 to 3 arguments
CAMEL_CASE, SNAKE_CASE = 1, 2
ERRORS = ["", "sound not recognised", "does not fit here", "nested too deeply", "speaking too fast"]
E_UNKNOWN, E_MISFIT, E_DEPTH, E_QUEUE = 1, 2, 3, 4

LIMITS = [0] * WIDTH                       # the largest value each number can hold
for _field, _limit in {
        "PREV": len(PHONES) - 1, "SILENCE": END_PAUSE, "PENDING": len(PHONES) - 1, "NODE": len(CHILD) - 1,
        "QUEUE": len(TOKENS) - 1, "QUEUED": QUEUE_SIZE, "STATE": len(STATES) - 1, "SP": DEPTH,
        "KIND": len(KINDS) - 1, "COMMAS": MAX_COMMAS, "INDENT": MAX_INDENT, "NEEDS_BODY": 1, "SOLE_NAME": 2,
        "LIT": 1, "CASE": 2, "JOINED": 1, "OUT": len(PIECES) - 1, "ERROR": len(ERRORS) - 1}.items():
    for _k in range(FIELDS[_field]):
        LIMITS[OFFSET[_field] + _k] = _limit
LIMITS[KIND] = LIMITS[COMMAS] = 0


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
    elif s[SILENCE] == WORD_PAUSE:
        if WHOLE_FIRST[s[NODE]] != 0:
            finish_word(s, s[NODE])
    elif s[SILENCE] >= GIVE_UP_PAUSE and s[SILENCE] < END_PAUSE:
        if s[NODE] != 0:
            give_up_word(s)


# ---- writing (compiled) --------------------------------------------------------
def open_node(s, kind, state, piece):
    if s[SP] < DEPTH:
        s[SP] = s[SP] + 1
        s[KIND + s[SP]] = kind
        s[COMMAS + s[SP]] = 0
        s[STATE] = state
        s[OUT] = piece
    else:
        s[ERROR] = E_DEPTH


def close_node(s):
    """Finish the innermost open thing: a call, a header, or a statement."""
    kind = s[KIND + s[SP]]
    s[KIND + s[SP]] = K_NONE
    s[COMMAS + s[SP]] = 0
    s[SP] = s[SP] - 1
    if IS_CALL[kind]:
        s[OUT] = CLOSE
        s[STATE] = STATE_AFTER
    else:
        s[STATE] = STATE_STATEMENT
        s[SOLE_NAME] = 0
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


def write_name(s, word):
    s[OUT] = PLAIN[word]
    if s[CASE] != 0:
        s[JOINED] = 1


def statement(s, token):
    used = 1
    if token == FOR or token == DEF:
        if s[INDENT] == MAX_INDENT:
            s[ERROR] = E_DEPTH
        elif token == FOR:
            open_node(s, K_FOR, STATE_FOR_TARGET, FOR_HEAD)
        else:
            open_node(s, K_DEF, STATE_DEF_NAME, DEF_HEAD)
    elif token == RETURN:
        open_node(s, K_RETURN, STATE_RETURN, RETURN_HEAD)
    elif token == DEDENT:
        if s[INDENT] > 0 and s[NEEDS_BODY] == 0:
            s[INDENT] = s[INDENT] - 1
            s[OUT] = UNINDENT
        else:
            s[ERROR] = E_MISFIT
    elif STARTS_OPERAND[token]:
        open_node(s, K_EXPR, STATE_EXPR, 0)
        s[SOLE_NAME] = 1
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
        close_node(s)
        used = 0
    elif token != END:
        s[ERROR] = E_MISFIT
    return used


def operand(s, token):
    """A value is expected: a name, a number, or a call."""
    used = 1
    in_call = s[STATE] == STATE_CALL_ARG or s[STATE] == STATE_CALL_OPT
    if token == FOR and s[STATE] != STATE_CALL_OPT:
        token = FOUR                       # a value is wanted, so this is the number
    word = NAME_OF[token]
    if token == CALL_SET and s[CASE] != 0:
        word = WORD_SET
    elif token == CALL_SET and not in_call:
        word = 0                           # set() itself; inside a call it is the name s
    if word != 0:
        write_name(s, word)
        s[STATE] = STATE_AFTER
        if s[SOLE_NAME] == 1:
            s[SOLE_NAME] = 2
    elif IS_NUMBER[token]:
        s[OUT] = PLAIN[token]
        s[STATE] = STATE_AFTER
        s[SOLE_NAME] = 0
    elif token == MINUS:
        s[OUT] = NEGATE
        s[SOLE_NAME] = 0
        if in_call:
            s[STATE] = STATE_CALL_ARG
    elif token == CALL_RANGE:
        open_node(s, K_RANGE, STATE_CALL_ARG, RANGE_OPEN)
        s[SOLE_NAME] = 0
    elif token == CALL_LEN:
        open_node(s, K_LEN, STATE_CALL_ARG, LEN_OPEN)
        s[SOLE_NAME] = 0
    elif token == CALL_SET:
        open_node(s, K_SET, STATE_CALL_OPT, SET_OPEN)
        s[SOLE_NAME] = 0
    elif s[STATE] == STATE_CALL_OPT and (ENDS_STATEMENT[token] or token == PLUS or token == TIMES or token == COMMA):
        close_node(s)
        used = 0
    elif token != END and not (token == OF and in_call):
        s[ERROR] = E_MISFIT
    return used


def after_operand(s, token):
    """A value is complete: continue the expression, or close what cannot take the token."""
    used = 1
    kind = s[KIND + s[SP]]
    if OPERATOR[token] != 0:
        s[OUT] = OPERATOR[token]
        s[SOLE_NAME] = 0
        if IS_CALL[kind]:
            s[STATE] = STATE_CALL_ARG
        else:
            s[STATE] = STATE_EXPR
    elif token == COMMA and kind == K_RANGE and s[COMMAS + s[SP]] < MAX_COMMAS:
        s[COMMAS + s[SP]] = s[COMMAS + s[SP]] + 1
        s[OUT] = ARG_GAP
        s[STATE] = STATE_CALL_ARG
    elif token == EQUALS and kind == K_EXPR and s[SOLE_NAME] == 2:
        s[OUT] = ASSIGN
        s[STATE] = STATE_EXPR
        s[SOLE_NAME] = 0
    elif ENDS_STATEMENT[token] or (token == COMMA and IS_CALL[kind]):
        close_node(s)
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
        close_node(s)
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
            close_node(s)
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
    return used


def write(s):
    if s[STATE] == STATE_AFTER and s[KIND + s[SP]] == K_LEN and s[CASE] == 0:
        close_node(s)                      # len takes exactly one value
    elif s[QUEUED] > 0:
        used = take_token(s, s[QUEUE])
        if used:
            for k in range(QUEUE_SIZE - 1):
                s[QUEUE + k] = s[QUEUE + k + 1]
            s[QUEUE + QUEUE_SIZE - 1] = 0
            s[QUEUED] = s[QUEUED] - 1


def tick(s, phone):
    """One step of the machine. s[OUT] is the piece written, s[ERROR] what went wrong."""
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
