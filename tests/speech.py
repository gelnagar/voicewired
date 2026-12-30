"""Made-up speech for the tests: random programs, as spoken words and as the code they should give."""
import random

from voicewired import grammar_source as G

SAID = {**G.COMMANDS, **G.NUMBERS, **G.WORDS}
# Left out because no listener could tell them apart: "values e" is "value z", "for o" is "for row",
# "z row" is "zero".
NAMES = [w for w in G.WORDS if w not in ("e", "o", "z")]
SILENCE_1S = "<1 s>"


def frames(words, rng, sloppy=False):
    """Spoken words -> acoustic frames: random variant, random lengths, blanks between sounds."""
    out = []
    for w in words:
        if w == SILENCE_1S:
            out += [G.BLANK] * 55
            continue
        said = G.pronunciations(SAID[w])
        if w == "IN":
            said = said[:3]                         # not "and": "and f" cannot be told from "in def"
        for phone in rng.choice(said):
            if sloppy and rng.random() < 0.08:
                continue
            if sloppy and rng.random() < 0.08:
                phone = rng.randrange(1, len(G.PHONES))
            out += [phone] * rng.choice([1, 1, 2, 3])
            out += [G.BLANK] * rng.choice([1, 1, 2, 4])
        if rng.random() < 0.1:
            out += [G.BLANK] * 25               # a short pause between words
    return out


class Retry(Exception):
    """Too many brackets or too long a stretch for one statement: make another one."""


class Program:
    """Builds words and the expected code together, statement by statement.

    A call or index is said in one of two ways: "done" where it ends, or nothing, which leaves the
    closing to the rules. `strict` asks for "done" everywhere, because a "done" further on would
    otherwise belong to the call left open here.
    """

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
            w = r.choice(["CALL_SET", "CALL_RANGE", "CALL_LEN", "SORT", "PLUS", "OF", "DONE", "7", "item"])
            return ["LITERAL", w], G.SPELLING.get(w) or G.DIGIT_WORDS.get(w, w)
        parts = [r.choice(NAMES)] + [r.choice(NAMES + ["2", "CALL_SET", "CALL_RANGE"]) for _ in range(r.randint(0, 2))]
        spelled = [G.SPELLING.get(p, p) for p in parts]
        words = list(parts)
        if len(parts) > 1 and r.random() < 0.3:
            words, spelled = words + ["LITERAL", "OF"], spelled + ["of"]
        if r.random() < 0.5:
            return ["CASE_SNAKE"] + words, "_".join(spelled)
        return ["CASE_CAMEL"] + words, spelled[0] + "".join(s[0].upper() + s[1:] for s in spelled[1:])

    def opened(self):
        self.brackets += 1
        if self.brackets > 6:
            raise Retry

    def value(self, in_call, depth, strict, last, bare=False):
        """-> words, code. bare: no call that a word after it could still go into."""
        r = self.rng
        k = r.random()
        if k < 0.2:
            n = r.choice(list(G.NUMBERS) + ["4"])
            return ["FOR" if n == "4" else n], n
        if k < 0.3:
            said = [r.choice(NAMES + ["FOR", "5", "CALL_LEN", "COMMA"]) for _ in range(r.randint(0, 3))]
            words, spelled = [w for s in said for w in [s]], [G.SPELLING.get(s, s) for s in said]
            if r.random() < 0.2:
                words, spelled = words + ["LITERAL", "DONE"], spelled + ["done"]
            return ["STRING"] + words + ["DONE"], '"' + " ".join(spelled) + '"'
        if k < 0.35:
            w, c = self.value(in_call, depth, strict, last, bare)
            return ["MINUS"] + w, "-" + c
        if k < 0.55 and depth < 3:
            f = r.choice([f for f, how in G.FUNCTIONS.items() if how[1] == G.ONE or last or strict])
            how = G.FUNCTIONS[f]
            if f == "CALL_PRINT" or (bare and not strict and how[1] == G.ONE):
                return self.name(in_call)
            return self.call([f], how, depth, strict, last, must_fill=f == "CALL_SET" and depth > 0)
        return self.chain(in_call, depth, strict, last, bare)

    def chain(self, in_call, depth, strict, last, bare):
        """A name, and what may follow it: attributes, indexes and methods."""
        r = self.rng
        words, code = self.name(in_call)
        if words == ["CALL_SET"]:                       # the name s, unless something follows
            return words, code
        while r.random() < (0.45 if depth < 3 and not bare else 0):
            k, joined = r.random(), words[0].startswith("CASE") and len(words) and code.isidentifier()
            if k < 0.35 and not joined:
                w = r.choice([n for n in NAMES if n != "add"])      # "add" after a value is heard as "at"
                words, code = words + [w], f"{code}.{w}"
            elif k < 0.65:
                w, c, _ = self.index(depth, strict)
                words, code = words + w, code + c
            elif k < 0.8:
                m = r.choice([m for m, how in G.METHODS.items() if how[1] == G.WHOLE])
                words, code = words + [m], code + G.METHODS[m][0]
            elif last or strict:
                m = r.choice([m for m, how in G.METHODS.items() if how[1] != G.WHOLE] + ["OF"])
                how = G.METHODS.get(m, ("(", G.RUN, 8, True))
                if m == "OF" and not (code.isidentifier() and words[-2:-1] != ["LITERAL"]):
                    continue
                w, c = self.call([m], how, depth, strict, last)
                words, code = words + w, code + c
                if w[-1] != "DONE" or not strict:
                    break
        return words, code

    def index(self, depth, strict):
        r = self.rng
        self.opened()
        if strict or r.random() < 0.4:
            # (what follows a value inside an index is outside it once a call around both has closed)
            w, c = self.expression(True, depth + 1, True, True, sure=False, bare_first=depth > 0)
            self.fits(c)
            return ["AT"] + w + ["DONE"], f"[{c}]", True
        w = r.choice(NAMES + list(G.NUMBERS))
        minus = r.random() < 0.2
        return ["AT"] + ["MINUS"] * minus + [w], f"[{'-' * minus}{w}]", False

    def fits(self, code):
        if len(code) > 45:
            raise Retry

    def call(self, words, how, depth, strict, last, must_fill=False):
        r = self.rng
        opening, kind, most, may_be_empty = how
        self.opened()
        done = strict or r.random() < 0.4 or (kind == G.RUN and not last)
        if may_be_empty and not must_fill and (done or last) and r.random() < 0.2:
            return words + ["DONE"] * done, opening + ")"
        args = []
        n = r.randint(1, min(most, 3))
        for i in range(n):
            if kind == G.ONE and not done:
                w, c = self.value(True, depth + 1, False, last)
            else:
                w, c = self.expression(True, depth + 1, done, i == n - 1, sure=kind == G.RUN)
            if words[-1] in ("CALL_SET", "OF") or r.random() < 0.1:
                w = ["OF"] + w if words[-1] != "OF" and i == 0 else w
            words = words + (["COMMA"] if i else []) + w
            args.append(c)
        code = ", ".join(args)
        self.fits(code)
        return words + ["DONE"] * done, f"{opening}{code})"

    def expression(self, in_call, depth, strict, last, sure=True, bare_first=False):
        # not sure: the call closed by itself at the first operator, so "set" may not count as inside it
        words, code = [], ""
        for left in reversed(range(self.rng.choice([1, 1, 1, 2, 3]))):
            w, c = self.value(in_call, depth, strict, last and left == 0, bare=bare_first and not words)
            in_call = in_call and sure
            words, code = words + w, code + c
            if left:
                op = self.rng.choice(["PLUS", "MINUS", "TIMES", "DIVIDE"])
                words.append(op)
                code += {"PLUS": " + ", "MINUS": " - ", "TIMES": " * ", "DIVIDE": " / "}[op]
        return words, code

    def target(self):
        w, c = self.name()
        if self.rng.random() < 0.3:
            iw, ic, _ = self.index(0, self.rng.random() < 0.5)
            w, c = w + iw, c + ic
        if self.rng.random() < 0.2 and c[-1] == "]" or (len(w) == 1 and self.rng.random() < 0.2):
            a = self.rng.choice([n for n in NAMES if n != "add"])
            w, c = w + [a], f"{c}.{a}"
        return w, c

    def statement(self, kind):
        while True:
            before = list(self.words), self.code, self.indent
            self.brackets = 0
            try:
                return self.try_statement(kind)
            except Retry:
                self.words, self.code, self.indent = before

    def try_statement(self, kind):
        r, pad = self.rng, "  " * self.indent
        if kind == "for":
            w, c = self.name()
            e, ec = self.expression(False, 0, False, True)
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
            w, c = self.expression(False, 0, False, True) if r.random() < 0.8 else ([], "")
            self.words += ["RETURN"] + w
            self.code += f"{pad}return {c}".rstrip() + "\n"
        elif kind == "print":
            w, c = self.call(["CALL_PRINT"], G.FUNCTIONS["CALL_PRINT"], 0, False, True)
            self.words += w
            self.code += f"{pad}{c}\n"
        elif kind == "call":
            w, c = self.name()
            m = r.choice(["APPEND", "INSERT", "REMOVE", "POP"])
            mw, mc = self.call([m], G.METHODS[m], 0, False, True)
            self.words += w + mw
            self.code += f"{pad}{c}{mc}\n"
        elif kind == "assign":
            w, c = self.target()
            e, ec = self.expression(False, 0, False, True)
            self.words += w + ["EQUALS"] + e
            self.code += f"{pad}{c} = {ec}\n"

    def build(self, n):
        r, kinds = self.rng, []
        for i in range(n):
            kind = r.choice(["for", "def", "return", "assign", "assign", "print", "call"])
            if self.indent == G.MAX_INDENT and kind in ("for", "def"):
                kind = "assign"
            if kinds:
                # the statement before this one must be ended by something
                empty_call = self.words[-1] in ("CALL_SET", "CALL_INPUT", "CALL_PRINT", "POP", "OF")
                bare_return = self.words[-1] == "RETURN" or (empty_call and kind == "for") or (kinds[-1] == "return" and kind in ("for", "print"))
                if kind in ("assign", "call") or bare_return or r.random() < 0.3:
                    self.words.append(r.choice(["NEWLINE", SILENCE_1S]))
                if kinds[-1] not in ("for", "def"):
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
