"""Made-up speech for the tests: random programs, as spoken words and as the code they should give."""
import random

from voicewired import grammar_source as G

SAID = {**G.COMMANDS, **G.NUMBERS, **G.WORDS}
# Left out because no listener could tell them apart: "values e" is "value z", "for o" is
# "for row", and "def length of x" contains the phrase "length of".
NAMES = [w for w in G.WORDS if w not in ("e", "o", "length")]
SILENCE_1S = "<1 s>"


def frames(words, rng, sloppy=False):
    """Spoken words -> acoustic frames: random variant, random lengths, blanks between sounds."""
    out = []
    for w in words:
        if w == SILENCE_1S:
            out += [G.BLANK] * 55
            continue
        for phone in rng.choice(G.pronunciations(SAID[w])):
            if sloppy and rng.random() < 0.08:
                continue
            if sloppy and rng.random() < 0.08:
                phone = rng.randrange(1, len(G.PHONES))
            out += [phone] * rng.choice([1, 1, 2, 3])
            out += [G.BLANK] * rng.choice([1, 1, 2, 4])
        if rng.random() < 0.1:
            out += [G.BLANK] * 25               # a short pause between words
    return out


class Program:
    """Builds words and the expected code together, statement by statement."""

    def __init__(self, rng):
        self.rng, self.words, self.code, self.indent = rng, [], "", 0

    def name(self, in_call=False):
        r = self.rng
        kind = r.random()
        if kind < 0.6:
            w = r.choice(NAMES)
            return [w], w
        if kind < 0.7 and in_call:
            return ["CALL_SET"], "s"
        if kind < 0.8:
            w = r.choice(["CALL_SET", "CALL_RANGE", "PLUS", "OF", "7", "item"])
            return ["LITERAL", w], G.SPELLING.get(w) or G.DIGIT_WORDS.get(w, w)
        parts = [r.choice(NAMES)] + [r.choice(NAMES + ["2", "CALL_SET", "CALL_RANGE"]) for _ in range(r.randint(0, 2))]
        spelled = [G.SPELLING.get(p, p) for p in parts]
        words = list(parts)
        if len(parts) > 1 and r.random() < 0.3:
            words, spelled = words + ["LITERAL", "IN"], spelled + ["in"]
        if r.random() < 0.5:
            return ["CASE_SNAKE"] + words, "_".join(spelled)
        return ["CASE_CAMEL"] + words, spelled[0] + "".join(s[0].upper() + s[1:] for s in spelled[1:])

    def value(self, in_call, depth, last):
        """-> words, code, open: whether what comes next would still go inside it."""
        r = self.rng
        k = r.random()
        if k < 0.2:
            n = r.choice(list(G.NUMBERS) + ["4"])
            return ["FOR" if n == "4" else n], n, False
        if k < 0.35 and depth < 3:
            w, c, still_open = self.value(True, depth + 1, last)
            return ["CALL_LEN"] + w, f"len({c})", still_open
        if k < 0.5 and depth < 3 and last:
            return self.range_call(depth + 1)
        if k < 0.55 and not in_call and last:
            if r.random() < 0.5:
                return ["CALL_SET"], "set()", True
            w, c, _ = self.expression(True, depth + 1, True)
            if w[0] == "FOR":                   # "set for" ends the call: set() then a loop
                w[0], c = "5", "5" + c[1:]
            return ["CALL_SET"] + w, f"set({c})", True
        if k < 0.6:
            w, c, still_open = self.value(in_call, depth, last)
            return ["MINUS"] + w, "-" + c, still_open
        return *self.name(in_call), False

    def expression(self, in_call, depth, last):
        words, code, still_open = [], "", False
        for left in reversed(range(self.rng.choice([1, 1, 1, 2, 3]))):
            w, c, still_open = self.value(in_call, depth, last and left == 0)
            words, code = words + w, code + c
            if left:
                op = self.rng.choice(["PLUS", "MINUS", "TIMES"])
                words.append(op)
                code += {"PLUS": " + ", "MINUS": " - ", "TIMES": " * "}[op]
        return words, code, still_open

    def range_call(self, depth):
        words, args = ["CALL_RANGE"], []
        for left in reversed(range(self.rng.randint(1, 3))):
            w, c, _ = self.expression(True, depth, left == 0)
            words += w + (["COMMA"] if left else [])
            args.append(c)
        return words, f"range({', '.join(args)})", True

    def statement(self, kind):
        r, pad = self.rng, "  " * self.indent
        if kind == "for":
            w, c = self.name()
            e, ec, _ = self.expression(False, 0, True)
            self.words += ["FOR"] + w + ["IN"] + e
            self.code += f"{pad}for {c} in {ec}:\n"
            self.indent += 1
        elif kind == "def":
            w, c = self.name()
            params = [self.name(True) for _ in range(r.randint(0, 3))]
            self.words += ["DEF"] + w + (["OF"] if params else [])
            for i, (pw, _) in enumerate(params):
                self.words += (["COMMA"] if i else []) + pw
            self.code += f"{pad}def {c}({', '.join(pc for _, pc in params)}):\n"
            self.indent += 1
        elif kind == "return":
            w, c, _ = self.expression(False, 0, True) if r.random() < 0.8 else ([], "", False)
            self.words += ["RETURN"] + w
            self.code += f"{pad}return {c}".rstrip() + "\n"
        elif kind == "assign":
            w, c = self.name()
            e, ec, _ = self.expression(False, 0, True)
            self.words += w + ["EQUALS"] + e
            self.code += f"{pad}{c} = {ec}\n"

    def build(self, n):
        r, kinds = self.rng, []
        for i in range(n):
            kind = r.choice(["for", "def", "return", "assign", "assign"])
            if self.indent == G.MAX_INDENT and kind in ("for", "def"):
                kind = "assign"
            if kinds:
                # the statement before this one must be ended by something
                bare_return = self.words[-1] == "RETURN" or (kinds[-1] == "return" and kind == "for")
                if kind == "assign" or bare_return or r.random() < 0.3:
                    self.words.append(r.choice(["NEWLINE", SILENCE_1S]))
                if kinds[-1] in ("return", "assign"):
                    while self.indent and r.random() < 0.4:
                        self.words.append("DEDENT")
                        self.indent -= 1
            kinds.append(kind)
            self.statement(kind)
        if kinds[-1] in ("for", "def"):         # a header needs a body
            self.words.append("NEWLINE")
            self.statement("assign")
        return self.words, self.code


def program(rng, statements=3):
    return Program(rng).build(statements)
