"""Stage two of the sounds-first backend: phonemes -> candidate words, by sound.

No language model here. A stream of phonemes is cut into the dictionary words
whose *pronunciation* fits best (CMUdict), tolerating small mishearings. Any
stretch that fits no pronunciation is left as a sound spelling, marked with ~,
so made-up names survive. Homophones are not resolved; that is the job of the
network at the end.
"""
import math
import os
import urllib.request
from pathlib import Path

from .phonemes import PAUSE, respell

CMUDICT_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"

# wav2vec2 (eSpeak IPA) -> CMUdict phones
IPA = {
    "iː": "IY", "i": "IY", "ɪ": "IH", "ᵻ": "IH", "eɪ": "EY", "ɛ": "EH", "æ": "AE",
    "ɑː": "AA", "ɑ": "AA", "ɔː": "AO", "ɔ": "AO", "oʊ": "OW", "ʊ": "UH", "uː": "UW",
    "u": "UW", "ʌ": "AH", "ə": "AH", "ɐ": "AH", "ɚ": "ER", "ɜː": "ER", "aɪ": "AY",
    "aʊ": "AW", "ɔɪ": "OY", "əl": "AH L", "ɹ": "R", "ɾ": "T", "ʃ": "SH", "ʒ": "ZH",
    "θ": "TH", "ð": "DH", "ŋ": "NG", "tʃ": "CH", "dʒ": "JH", "j": "Y", "ɡ": "G",
    "oːɹ": "AO R", "ɔːɹ": "AO R", "ɑːɹ": "AA R", "ɛɹ": "EH R", "ɪɹ": "IH R",
    "ʊɹ": "UH R", "aɪɚ": "AY ER", "n̩": "AH N", "h": "HH", "ʔ": "",
}
NEAR = {frozenset(p) for p in [
    ("AA", "AO"), ("AA", "AH"), ("AH", "IH"), ("AH", "EH"), ("AH", "ER"), ("IH", "IY"),
    ("IH", "EH"), ("UH", "UW"), ("AH", "UH"), ("AO", "OW"), ("EH", "AE"), ("ER", "R"),
    ("T", "D"), ("S", "Z"), ("DH", "TH"), ("DH", "D"), ("N", "NG"), ("M", "N"),
    ("F", "TH"), ("V", "F"), ("B", "P"), ("G", "K"), ("SH", "ZH"), ("CH", "JH")]}
NEAR_COST, SUB_COST, GAP_COST, SCHWA_GAP = 0.4, 1.0, 0.8, 0.5
MAX_COST = 1.2
UNKNOWN_COST = 1.1        # per phoneme left as a raw sound

# Words programmers say that a general dictionary lacks or ranks too low.
# Several pronunciations are allowed, separated by " | ".
CODE_WORDS = {
    "paren": "P ER EH N | P ER R EH N | P ER R IH N | P EH R AH N",
    "parens": "P ER EH N Z | P ER R EH N Z", "const": "K AA N S T | K AE N S T",
    "semicolon": "S EH M IY K OW L AH N | S EH M AH K OW L AH N | S EH M IH K OW L AH N",
    "underscore": "AH N D ER S K AO R | AH N D ER S K OW",
    "boolean": "B UW L IY AH N", "async": "EY S IH NG K", "await": "AH W EY T",
    "null": "N AH L", "tuple": "T UW P AH L", "dict": "D IH K T", "int": "IH N T",
    "func": "F AH NG K", "args": "AA R G Z", "kwargs": "K W AA R G Z", "json": "JH EY S AH N",
    "newline": "N UW L AY N | N Y UW L AY N", "backslash": "B AE K S L AE SH",
    "equals": "IY K W AH L Z | IY K W AH L L Z | IY K W Z", "dot": "D AA T",
    "comma": "K AA M AH", "colon": "K OW L AH N", "quote": "K W OW T",
    "bracket": "B R AE K IH T", "brace": "B R EY S", "hash": "HH AE SH", "lambda": "L AE M D AH",
    "open": "OW P AH N", "close": "K L OW Z | K L OW S | K L Z", "print": "P R IH N T",
    "DataFrame": "D EY T AH F R EY M | D AE T AH F R EY M", "pandas": "P AE N D AH Z",
    "numpy": "N AH M P AY", "import": "IH M P AO R T", "return": "R IH T ER N", "function": "F AH NG K SH AH N",
}
# Spoken symbol names -> characters, used in literal dictation.
SYMBOLS = {
    ("open", "paren"): "(", ("close", "paren"): ")", ("open", "bracket"): "[",
    ("close", "bracket"): "]", ("open", "brace"): "{", ("close", "brace"): "}",
    ("new", "line"): "\n", ("newline",): "\n", ("semicolon",): ";", ("underscore",): "_",
    ("comma",): ",", ("dot",): ".", ("equals",): "=", ("colon",): ":", ("quote",): '"',
    ("double", "quote"): '"', ("single", "quote"): "'", ("hash",): "#", ("plus",): "+",
    ("minus",): "-", ("times",): "*", ("star",): "*", ("slash",): "/", ("backslash",): "\\",
}
NUMBERS = dict(zip("zero one two three four five six seven eight nine ten".split(), range(11)))


def symbolize(tokens):
    """Literal dictation: replace spoken symbol names and numbers with the characters.

    Pauses are dropped, and single letters said in a row are joined (P D -> pd).
    """
    out, i = [], 0
    tokens = [t for t in tokens if t != PAUSE]
    visible = {"\n": "\n", "\t": "\\t", " ": "\\s"}     # keep whitespace keys visible in the line
    tokens = [visible.get(t, t) if t != "\n" else "\n" for t in tokens]
    while i < len(tokens):
        pair = tuple(tokens[i:i + 2])
        if pair in SYMBOLS:
            out.append(SYMBOLS[pair])
            i += 2
        elif (tokens[i],) in SYMBOLS:
            out.append(SYMBOLS[(tokens[i],)])
            i += 1
        elif (tokens[i] in ("to", "too", "for") and out and i + 1 < len(tokens)
              and out[-1] in ",([=" and ((tokens[i + 1],) in SYMBOLS or tokens[i + 1] in ",)];")):
            out.append("2" if tokens[i] != "for" else "4")      # a number said between symbols
            i += 1
        elif tokens[i] in NUMBERS:
            out.append(str(NUMBERS[tokens[i]]))
            i += 1
        elif len(tokens[i]) == 1 and tokens[i].isupper():
            run = []
            while i < len(tokens) and len(tokens[i]) == 1 and tokens[i].isupper():
                run.append(tokens[i].lower())
                i += 1
            out.append("".join(run))
        else:
            out.append(tokens[i])
            i += 1
    return out


LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", [
    "EY", "B IY", "S IY", "D IY", "IY", "EH F", "JH IY", "EY CH", "AY", "JH EY", "K EY",
    "EH L", "EH M", "EH N", "OW", "P IY", "K Y UW", "AA R", "EH S", "T IY", "Y UW", "V IY",
    "D AH B AH L Y UW", "EH K S", "W AY", "Z IY"]))


def format_literal(tokens):
    """Dictated tokens -> code by fixed spacing rules, with no language model.

    Used when the cleanup model changes symbols it was told to leave alone.
    """
    text = " ".join(t[1:] if t.startswith("~") else t for t in tokens)
    text = text.replace("\\t", "\t").replace("\\s", " ")
    for tight in ".", "_":
        text = text.replace(f" {tight} ", tight).replace(f" {tight}", tight).replace(f"{tight} ", tight)
    for opener in "(", "[":
        text = text.replace(f" {opener} ", opener).replace(f"{opener} ", opener).replace(f" {opener}", opener)
    for closer in ")", "]", ",", ";", ":":
        text = text.replace(f" {closer}", closer)
    out, inside = [], False                      # trim the spaces just inside quotes
    for part in text.split('"'):
        out.append(part.strip() if inside else part)
        inside = not inside
    text = '"'.join(out)
    return "\n".join(line.strip() for line in text.split("\n"))


def symbols_of(text):
    """The punctuation in a piece of code, in order (quotes of either kind count the same)."""
    return [("'" if c in "'\"`" else c) for c in text if not c.isalnum() and not c.isspace()]


def to_arpabet(phonemes):
    """wav2vec2 phonemes -> list of (CMUdict phone, source index). Pauses are kept as '/'."""
    out = []
    for i, p in enumerate(phonemes):
        if p == PAUSE:
            out.append((PAUSE, i))
            continue
        mapped = IPA.get(p, p.replace("ː", "").upper())
        out.extend((m, i) for m in mapped.split())
    return out


def _sub(a, b):
    if a == b:
        return 0.0
    return NEAR_COST if frozenset((a, b)) in NEAR else SUB_COST


def _gap(phone):
    return SCHWA_GAP if phone == "AH" else GAP_COST


def _budget(n):
    return 0.0 if n == 1 else 0.4 if n == 2 else 0.8 if n == 3 else MAX_COST


class Lexicon:
    def __init__(self, entries):
        """entries: iterable of (word, [phones], cost)."""
        self.trie = {}
        for word, phones, cost in entries:
            node = self.trie
            for ph in phones:
                node = node.setdefault(ph, {})
            best = node.get("", (None, 1e9, 0))
            if cost < best[1]:
                node[""] = (word, cost, len(phones))
        self.language_net = None      # set to a langnet.LanguageNet to listen for one language

    def matches(self, phones, start):
        """Words whose pronunciation fits phones[start:...]. Yields (end, word, cost)."""
        found = {}
        stack = [(self.trie, start, 0.0)]
        n = len(phones)
        while stack:
            node, j, cost = stack.pop()
            if "" in node and j > start:
                word, wcost, length = node[""]
                if cost <= _budget(length):
                    total = cost * 3.0 + wcost
                    if total < found.get((j, word), 1e9):
                        found[(j, word)] = total
            if j < n and cost + _gap(phones[j]) <= MAX_COST and node is not self.trie:
                stack.append((node, j + 1, cost + _gap(phones[j])))       # extra sound heard
            for ph, child in node.items():
                if ph == "":
                    continue
                if j < n:
                    c = cost + _sub(ph, phones[j])
                    if c <= MAX_COST:
                        stack.append((child, j + 1, c))
                if node is not self.trie and cost + _gap(ph) <= MAX_COST:
                    stack.append((child, j, cost + _gap(ph)))             # sound not heard
        return [(j, w, c) for (j, w), c in found.items()]

    def decode_group(self, phones):
        """Best cut of one pause-free run of phones into words. Returns tokens."""
        n = len(phones)
        best = [math.inf] * (n + 1)
        back = [None] * (n + 1)
        best[0] = 0.0
        for i in range(n):
            if best[i] == math.inf:
                continue
            if best[i] + UNKNOWN_COST < best[i + 1]:
                best[i + 1], back[i + 1] = best[i] + UNKNOWN_COST, (i, None)
            heard = self.matches(phones, i)
            if self.language_net is not None:
                heard = heard + self.language_net.candidates(phones, i)
            for j, word, cost in heard:
                if best[i] + cost < best[j]:
                    best[j], back[j] = best[i] + cost, (i, word)
        spans, j = [], n
        while j > 0:
            i, word = back[j]
            spans.append((i, j, word))
            j = i
        return spans[::-1]

    def decode(self, phonemes):
        """wav2vec2 phonemes -> list of tokens: words, ~sound-spellings, and '/'."""
        tokens, group = [], []
        protected = set(CODE_WORDS) | set(self.language_net.tokens if self.language_net else ())

        def flush():
            if not group:
                return
            phones = [p for p, _ in group]
            items = [{"word": w, "phones": phones[i:j], "src": [s for _, s in group[i:j]]}
                     for i, j, w in self.decode_group(phones)]
            for item in _tidy_unknowns(items, protected):
                if item["word"] is None:
                    sounds = respell([phonemes[k] for k in dict.fromkeys(item["src"])])
                    tokens.append("~" + sounds.replace("-", ""))
                else:
                    tokens.append(item["word"])
            group.clear()

        for ph, src in to_arpabet(phonemes):
            if ph == PAUSE:
                flush()
                tokens.append(PAUSE)
            else:
                group.append((ph, src))
        flush()
        return tokens


VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())


def _join(a, b):
    return {"word": None, "phones": a["phones"] + b["phones"], "src": a["src"] + b["src"]}


def _tidy_unknowns(items, protected=frozenset(CODE_WORDS)):
    """Glue stray sounds into whole names.

    A leftover with no vowel cannot be a word on its own, so it joins the word
    next to it and the result is kept as a sound. Neighbouring sounds then merge:
    ~s or ~bl at  ->  ~sorblat
    """
    merged = []
    for item in items:                       # unknown sounds arrive one phone at a time
        if item["word"] is None and merged and merged[-1]["word"] is None:
            merged[-1] = _join(merged[-1], item)
        else:
            merged.append(item)
    items, out, i = merged, [], 0
    while i < len(items):
        item = items[i]
        lone = item["word"] is None and not VOWELS & set(item["phones"])
        if lone and i + 1 < len(items) and items[i + 1]["word"] not in protected:
            item = _join(item, items[i + 1])
            i += 1
        elif lone and out:
            item = _join(out.pop(), item)
        if item["word"] is None and out and out[-1]["word"] is None:
            item = _join(out.pop(), item)
        out.append(item)
        i += 1
    return out


def _cmudict_path():
    cache = Path(os.environ.get("VOICEWIRED_CACHE", Path.home() / ".cache" / "voicewired"))
    path = cache / "cmudict.dict"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CMUDICT_URL, path)
    return path


def pronunciations():
    """word -> list of pronunciations, for the whole dictionary."""
    out = {}
    for line in open(_cmudict_path(), encoding="utf-8"):
        head, *phones = line.split("#")[0].split()
        out.setdefault(head.split("(")[0], []).append([p.rstrip("012") for p in phones])
    return out


def load(max_words=40000):
    """The default lexicon: common English words (by pronunciation) plus code words and letters."""
    try:
        from wordfreq import top_n_list, zipf_frequency
    except ImportError as e:
        raise RuntimeError(f"the sound-matching stage needs extra libraries ({e}). "
                           'Run: pip install -e ".[phoneme]"') from None
    common = set(top_n_list("en", max_words))
    entries = []
    for line in open(_cmudict_path(), encoding="utf-8"):
        head, *phones = line.split("#")[0].split()
        word = head.split("(")[0]
        if word in common and word.isalpha() and (len(word) > 1 or word in "ai"):
            phones = [p.rstrip("012") for p in phones]
            entries.append((word, phones, max(0.3, 7.5 - zipf_frequency(word, "en")) * 0.6))
    for word, prons in CODE_WORDS.items():
        for pron in prons.split(" | "):
            entries.append((word, pron.split(), 0.5))
    for letter, pron in LETTERS.items():
        entries.append((letter, pron.split(), 0.8))
    return Lexicon(entries)
