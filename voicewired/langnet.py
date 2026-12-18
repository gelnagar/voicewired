"""The language network: a hand-wired neural network that hears one programming
language's vocabulary in a stream of phonemes.

One unit per pronunciation. Its weights are *computed* from the pronunciation,
not trained: the weight from "slot i holds phone p" to the unit is 1 when p is
the sound expected there, 0.6 for a near miss, 0 otherwise, all divided by the
word's length. The unit is relu(sum - threshold). Pick Python and you get
Python's network; pick JavaScript and you get JavaScript's.

`as_circuit` builds the same unit with the Circuit class from
Handwired-Python-neural-network; the tests check the two agree.
"""
import numpy as np

from .handwired import Circuit
from .lexicon import LETTERS, NEAR

PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY "
          "P R S SH T TH UH UW V W Y Z ZH").split()
INDEX = {p: i for i, p in enumerate(PHONES)}
SLOTS = 14                    # longest pronunciation a unit can hold
NEAR_WEIGHT = 0.6

# ---- what each language's network listens for ---------------------------
# WORDS are looked up in the pronunciation dictionary. CUSTOM gives sounds for
# tokens no dictionary has. COMPOSE builds a token from the sounds of a phrase.
COMMON_CUSTOM = {
    "paren": "P ER EH N | P ER R EH N | P ER R IH N", "parenthesis": "P ER EH N TH AH S IH S",
    "backtick": "B AE K T IH K", "tilde": "T IH L D AH", "caret": "K AE R AH T | K EH R AH T",
    "ampersand": "AE M P ER S AE N D", "semicolon": "S EH M IY K OW L AH N | S EH M AH K OW L AH N "
    "| S EH M IH K OW L AH N", "underscore": "AH N D ER S K AO R | AH N D ER S K OW",
    "equals": "IY K W AH L Z | IY K W AH L L Z | IY K W Z", "newline": "N UW L AY N | N Y UW L AY N",
    "close": "K L OW Z | K L OW S | K L Z",
}
LANGUAGES = {
    "python": {
        "words": "print range return import from class self while else lambda yield pass break "
                 "continue global append split join format list set float input type super sorted "
                 "sum zip map filter read write items keys values index count open with try except "
                 "raise assert finally",
        "custom": {"def": "D EH F", "elif": "EH L IH F", "len": "L EH N", "int": "IH N T",
                   "dict": "D IH K T", "tuple": "T UW P AH L | T AH P AH L", "kwargs": "K W AA R G Z",
                   "args": "AA R G Z", "init": "IH N IH T", "numpy": "N AH M P AY",
                   "pandas": "P AE N D AH Z", "async": "EY S IH NG K", "await": "AH W EY T",
                   "bool": "B UW L", "enumerate": "IH N UW M ER EY T", "str": "S T ER"},
        "compose": {"DataFrame": "data frame", "None": "none", "True": "true", "False": "false",
                    "isinstance": "is instance", "read_csv": "read C S V", "pd": "P D", "np": "N P",
                    "df": "D F", "csv": "C S V"},
    },
    "javascript": {
        "words": "function return let var else while new this class import export from default "
                 "try catch throw null undefined true false console log document window length "
                 "push map filter reduce string number array object promise then",
        "custom": {"const": "K AA N S T | K AE N S T", "async": "EY S IH NG K", "await": "AH W EY T",
                   "typeof": "T AY P AH V", "boolean": "B UW L IY AH N", "json": "JH EY S AH N"},
        "compose": {"querySelector": "query selector", "addEventListener": "add event listener",
                    "getElementById": "get element by I D", "forEach": "for each",
                    "console.log": "console log", "parseFloat": "parse float", "parseInt": "parse int"},
    },
}
LANGUAGES["typescript"] = {
    "words": LANGUAGES["javascript"]["words"] + " interface type enum public private readonly any void",
    "custom": dict(LANGUAGES["javascript"]["custom"]),
    "compose": dict(LANGUAGES["javascript"]["compose"]),
}
# Every key on the keyboard, by its spoken names. Only listened for in literal dictation.
SYMBOLS = {
    "(": "open paren | left paren | open parenthesis", ")": "close paren | right paren | close parenthesis",
    "[": "open bracket | left bracket", "]": "close bracket | right bracket",
    "{": "open brace | left brace | open curly", "}": "close brace | right brace | close curly",
    "<": "less than | open angle", ">": "greater than | close angle",
    ";": "semicolon", ":": "colon", ",": "comma", ".": "dot | period", "=": "equals",
    "_": "underscore", '"': "quote | double quote", "'": "single quote | apostrophe",
    "`": "backtick", "#": "hash | pound", "+": "plus", "-": "minus | dash", "*": "star | times | asterisk",
    "/": "slash | forward slash", "\\": "backslash", "!": "bang | exclamation mark",
    "?": "question mark", "@": "at sign", "$": "dollar sign", "%": "percent", "^": "caret",
    "&": "ampersand", "|": "pipe | vertical bar", "~": "tilde", "\n": "new line | newline",
    "\t": "tab", " ": "space",
}


def similarity(a, b):
    return 1.0 if a == b else NEAR_WEIGHT if frozenset((a, b)) in NEAR else 0.0


def threshold(n):
    """How good a match must be. Short words must be exact; long ones may have a near miss or two."""
    return 0.99 if n <= 2 else 0.85 if n == 3 else 0.78


def unit_weights(pron):
    """The weights and bias of the unit for one pronunciation (a list of phones)."""
    n = len(pron)
    w = np.zeros((SLOTS + 1, len(PHONES)), dtype=np.float32)
    for i, expected in enumerate(pron):
        for p, j in INDEX.items():
            w[i, j] = similarity(expected, p) / n
    w[n, :] = -1.0            # a sound in the slot after the word means the span is too long
    return w.reshape(-1), -threshold(n)


def encode(span):
    """A run of phones -> the network's input: one row per slot, a 1 in the phone's column."""
    x = np.zeros((SLOTS + 1, len(PHONES)), dtype=np.float32)
    for i, p in enumerate(span[:SLOTS + 1]):
        if p in INDEX:
            x[i, INDEX[p]] = 1.0
    return x.reshape(-1)


def as_circuit(pron):
    """The same unit built with the hand-wired Circuit class (used to check the matrix form)."""
    names = [f"s{i}_{p}" for i in range(SLOTS + 1) for p in PHONES]
    c = Circuit(names)
    w, bias = unit_weights(pron)
    out = c.relu([(getattr(c, n), float(v)) for n, v in zip(names, w) if v], bias)
    return c, out, names


class LanguageNet:
    def __init__(self, entries):
        """entries: list of (token, [phones])."""
        entries = [(t, p) for t, p in entries if 0 < len(p) <= SLOTS]
        self.tokens = [t for t, _ in entries]
        self.lengths = np.array([len(p) for _, p in entries])
        rows = [unit_weights(p) for _, p in entries]
        self.W = np.stack([w for w, _ in rows]) if rows else np.zeros((0, (SLOTS + 1) * len(PHONES)))
        self.b = np.array([b for _, b in rows], dtype=np.float32)
        self._cache = (None, None)

    def stats(self):
        return f"{len(self.tokens)} units, {int((self.W != 0).sum())} weights, 0 training"

    def activations(self, spans):
        """relu(W x + b) for a batch of spans. Shape: spans x units."""
        x = np.stack([encode(s) for s in spans])
        return np.maximum(0.0, x @ self.W.T + self.b)

    def candidates(self, phones, start):
        """Tokens the network hears beginning at `start`: list of (end, token, cost)."""
        key = tuple(phones)
        if self._cache[0] != key:
            found = {}
            spans = [(i, j) for i in range(len(phones)) for j in range(i + 1, min(len(phones), i + SLOTS) + 1)]
            if spans and len(self.tokens):
                act = self.activations([phones[i:j] for i, j in spans])
                for (i, j), row in zip(spans, act):
                    for u in np.nonzero((row > 0) & (self.lengths == j - i))[0]:
                        score = row[u] - self.b[u]            # back to the 0..1 match score
                        cost = 0.2 + (1.0 - score) * 6.0
                        best = found.setdefault(i, {})
                        if cost < best.get((j, self.tokens[u]), 1e9):
                            best[(j, self.tokens[u])] = cost
            self._cache = (key, found)
        return [(j, t, c) for (j, t), c in self._cache[1].get(start, {}).items()]


def _variants(pron):
    """A pronunciation plus versions with one weak vowel dropped, as people often say them."""
    out = [pron]
    if len(pron) > 3:
        out += [pron[:i] + pron[i + 1:] for i, p in enumerate(pron) if p == "AH" and 0 < i < len(pron) - 1]
    return out


def build(language, lookup, literal=False, extra=None):
    """The network for one language.

    lookup(word) -> list of pronunciations (each a list of phones) from the dictionary.
    extra: names added with `voicewired learn`: {token: "say: words and letters"} or
           {token: "PHONES | PHONES"}.
    """
    spec = LANGUAGES.get(language, {"words": "", "custom": {}, "compose": {}})
    custom = {**COMMON_CUSTOM, **spec["custom"]}

    def word_prons(word):
        if word in custom:
            return [p.split() for p in custom[word].split(" | ")]
        if len(word) == 1 and word.upper() in LETTERS:
            return [LETTERS[word.upper()].split()]
        return lookup(word.lower())[:2]

    def phrase_prons(phrase):
        prons = [[]]
        for word in phrase.split():
            options = word_prons(word)
            if not options:
                return []
            prons = [a + b for a in prons for b in options][:6]
        return prons

    entries = []
    for word in spec["words"].split():
        entries += [(word, p) for p in word_prons(word)]
    for token in spec["custom"]:
        entries += [(token, p) for p in word_prons(token)]
    for token, phrase in spec["compose"].items():
        entries += [(token, p) for p in phrase_prons(phrase)]
    for token, said in (extra or {}).items():
        if said.startswith("say:"):                   # ordinary words and letters, e.g. "say: S K learn"
            entries += [(token, p) for p in phrase_prons(said[4:])]
        else:                                         # phones, e.g. "S K L ER N"
            entries += [(token, p.split()) for p in said.split(" | ")]
    if literal:
        for char, names in SYMBOLS.items():
            for name in names.split(" | "):
                entries += [(char, p) for p in phrase_prons(name)]
    return LanguageNet([(t, v) for t, p in entries for v in _variants(p)])
