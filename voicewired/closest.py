"""Sounds to the closest listed words: what `Dictation` does, without needing every sound to be right.

`Dictation` keeps only the likeliest sound of each 20 ms frame, and a word must match it exactly.
`Closest` uses the scores of all sounds. It follows the listed pronunciations through them, and
the cost of a word is how much less likely its sounds are than the likeliest ones. Any word may
follow any other at the same price: there is no language model. Only words that the rules in
`grammar_source.py` accept at that place are followed.

A word is handed to the compiled machine, for good, once
  - every reading that starts with another word costs at least MARGIN more, and
  - its own cost is at most LIMIT.
Otherwise it is in doubt. Then nothing more is written until the next pause, and the line stays
open: what was typed is right as far as it goes, and you go on from the word in doubt.
"""
import numpy as np
import torch

from . import grammar_source as G
from .compiler import Dictation

MARGIN = 1.5                  # these are natural logarithms: 1.5 means 4 to 5 times as likely
LIMIT = 4.0
WORD = 7.0                    # what each word costs, so that one long word is preferred to two short ones
KEEP = 6                      # readings followed at the same time
BEAM = 20.0                   # a reading that costs this much more than the best is dropped
FOREIGN = 3.0                 # held against sounds that English does not use: usually they are noise
PAUSE = G.WORD_PAUSE // G.TICKS      # this many silent frames end a word
NEVER = -1e9


def accepted(state, token):
    """The machine's state after one more word, or None if the word does not fit there."""
    s = list(state)
    s[G.QUEUE], s[G.QUEUED] = token, 1
    while s[G.QUEUED]:
        G.count_written(s)
        s[G.OUT] = s[G.ERROR] = 0
        G.write(s)
        if s[G.ERROR]:
            return None
    return s


def spelled(token):
    name = G.TOKENS[token]
    return G.SPELLING.get(name) or G.DIGIT_WORDS.get(name, name)


def distinct(scores, ends, node, keep):
    """The `keep` best per column, of those that stand for different words."""
    order = np.argsort(-scores, 0, kind="stable")
    scores, ends = np.take_along_axis(scores, order, 0), np.take_along_axis(ends, order, 0)
    nodes = node[ends]
    for i in range(1, len(scores)):
        scores[i, (nodes[:i] == nodes[i]).any(0)] = NEVER
    order = np.argsort(-scores, 0, kind="stable")[:keep]
    return np.take_along_axis(scores, order, 0), np.take_along_axis(ends, order, 0)


class Search:
    """Follows the best readings of the sound since the last pause, frame by frame.

    A node is a sequence of words. An end is a node together with when it ended: its score then, and
    the end before it. Scores are minus the cost, so 0 is the best there is.
    """

    def __init__(self, state, margin=MARGIN, limit=LIMIT, word=WORD, keep=KEEP):
        self.margin, self.limit, self.word, self.keep = margin, limit, word, keep
        said = [(codes, tokens[0]) for codes, tokens in G.SPOKEN.items() if len(tokens) == 1]
        self.sound = np.array([p for codes, _ in said for p in codes])
        self.token = np.array([token for codes, token in said for _ in codes])
        self.first = np.array([i == 0 for codes, _ in said for i in range(len(codes))])
        self.last = np.array([i == len(codes) - 1 for codes, _ in said for i in range(len(codes))])
        self.twice = np.append(False, self.sound[1:] == self.sound[:-1]) & ~self.first
        self.lasts = np.flatnonzero(self.last)
        self.restart(state)

    def restart(self, state):
        shape = self.keep, len(self.sound)
        self.on, self.off = np.full(shape, NEVER), np.full(shape, NEVER)          # in a sound, after it
        self.on_end, self.off_end = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
        self.nodes = [(-1, 0, state)]                        # (node before, token, state of the machine)
        self.node_of = {}
        self.ends = [(-1, 0.0)]                              # (end before, score)
        self.node = np.zeros(1024, np.int64)                 # of each end
        self.start, self.start_end = [0.0], [0]              # readings in which the next word may begin
        self.root = 0                                        # the node that has been handed over
        self.fresh = True

    def step(self, l):
        """l: the score of each sound in this frame, at most 0."""
        self.fresh = False
        start = np.full(self.keep, NEVER)
        start[:len(self.start)] = self.start
        start_end = np.zeros(self.keep, np.int64)
        start_end[:len(self.start)] = self.start_end

        def before(a, empty):
            return np.concatenate([np.full((self.keep, 1), empty, a.dtype), a[:, :-1]], 1)

        from_on = np.where(self.first | self.twice, NEVER, before(self.on, NEVER))
        from_off = np.where(self.first, start[:, None] - self.word, before(self.off, NEVER))
        from_off_end = np.where(self.first, start_end[:, None], before(self.off_end, 0))
        on, on_end = distinct(np.concatenate([self.on, from_on, from_off]),
                              np.concatenate([self.on_end, before(self.on_end, 0), from_off_end]), self.node, self.keep)
        off, off_end = distinct(np.concatenate([self.off, self.on]),
                                np.concatenate([self.off_end, self.on_end]), self.node, self.keep)
        self.on, self.on_end, self.off, self.off_end = on + l[self.sound], on_end, off + l[G.BLANK], off_end
        self._end_words(l[G.BLANK])

    def _end_words(self, blank):
        """Which readings are the best ones now, if the last word is complete?"""
        found = [(score + blank, end, 0) for score, end in zip(self.start, self.start_end)]
        scores = np.concatenate([self.on[:, self.lasts], self.off[:, self.lasts]])
        ends = np.concatenate([self.on_end[:, self.lasts], self.off_end[:, self.lasts]])
        top = max(self.on.max(), self.off.max(), found[0][0])
        for row, column in zip(*np.nonzero(scores > top - BEAM)):
            found.append((float(scores[row, column]), int(ends[row, column]), int(self.token[self.lasts[column]])))
        found.sort(key=lambda f: -f[0])
        self.start, self.start_end, seen = [], [], set()
        for score, end, token in found:
            node = self._node(int(self.node[end]), token) if token else int(self.node[end])
            if node is None or node in seen:
                continue
            seen.add(node)
            self.start.append(score)
            self.start_end.append(self._end(end, score, node) if token else end)
            if len(seen) == self.keep:
                break
        if not self.start:                                   # no reading is complete
            self.start, self.start_end = [NEVER], [0]

    def _node(self, before, token):
        if (before, token) not in self.node_of:
            state = accepted(self.nodes[before][2], token)
            self.node_of[before, token] = None if state is None else len(self.nodes)
            if state is not None:
                self.nodes.append((before, token, state))
        return self.node_of[before, token]

    def _end(self, before, score, node):
        if len(self.ends) == len(self.node):
            self.node = np.append(self.node, np.zeros_like(self.node))
        self.node[len(self.ends)] = node
        self.ends.append((before, score))
        return len(self.ends) - 1

    def _next(self, end):
        """The end of the first word after those handed over, or None if nothing came after them."""
        found = None
        while end >= 0 and self.node[end] != self.root:
            found, end = end, self.ends[end][0]
        return found if end >= 0 else -1                     # -1: another reading of what was handed over

    def _cost(self, end):
        before, score = self.ends[end]
        return self.ends[before][1] - score - self.word

    def certain(self):
        """-> (token, cost) of the next word if no other reading comes close, otherwise None"""
        top = max(self.on.max(), self.off.max(), self.start[0])
        best = None                                          # (score, end of the next word)
        token = 0
        for scores, ends in ((self.on, self.on_end), (self.off, self.off_end)):
            for row, column in zip(*np.nonzero(scores > top - self.margin)):
                end = self._next(int(ends[row, column]))
                if end is None:                              # still in the next word
                    if not self.last[column]:
                        return None
                    this = int(self.token[column])
                elif end == -1:                              # still in the word that was handed over
                    return None
                else:
                    this = self.nodes[self.node[end]][1]
                    if best is None or scores[row, column] > best[0]:
                        best = scores[row, column], end
                if token and this != token:
                    return None
                token = this
        for score, end in zip(self.start, self.start_end):
            if score > top - self.margin:
                end = self._next(end)
                if end is None or end == -1 or token and self.nodes[self.node[end]][1] != token:
                    return None
                token = self.nodes[self.node[end]][1]
                if best is None or score >= best[0]:
                    best = score, end
        if best is None:
            return None
        taken = self._take(best[1])
        self._forget_others()
        return taken

    def _take(self, end):
        self.root = int(self.node[end])
        return self.nodes[self.root][1], self._cost(end)

    def _forget_others(self):
        """Drop every reading that does not begin with the words handed over."""
        before, token, _ = self.nodes[self.root]
        for scores, ends in ((self.on, self.on_end), (self.off, self.off_end)):
            for end in np.unique(ends):
                if self._next(int(end)) == -1:
                    here = ends == end
                    if self.node[end] == before:             # it may still be holding the last sound of the word
                        here &= ~(self.last & (self.token == token))
                    scores[here] = NEVER
        kept = [(s, e) for s, e in zip(self.start, self.start_end) if self._next(e) != -1]
        self.start, self.start_end = map(list, zip(*kept)) if kept else ([NEVER], [0])

    def finish(self):
        """After a pause: what is left, as [(token, cost)], and what is wrong with the rest: (doubt, noise)."""
        paths, words = sorted(zip(self.start, self.start_end), key=lambda p: -p[0]), []
        while True:
            paths = [(score, end, self._next(end)) for score, end, *_ in paths]
            paths = [p for p in paths if p[2] != -1 and p[0] > NEVER / 2]
            if not paths:
                return words, "", False
            silence = next((p for p in paths if p[2] is None), None)
            if silence and self.ends[silence[1]][1] - silence[0] > self.limit:
                # Something was said here, so silence is no reading of it. Is there a word that is?
                said = [p for p in paths if p[2] is not None]
                if paths[0] is silence and not (said and self._cost(said[0][2]) <= self.limit):
                    return words, "", True
                paths = said
            score, _, word = paths[0]
            if word is None:
                return words, "", False
            name = lambda e: "nothing" if e is None else f'"{spelled(self.nodes[self.node[e]][1])}"'
            token = self.nodes[self.node[word]][1]
            others = [p for p in paths if p[2] is None or self.nodes[self.node[p[2]]][1] != token]
            if others and score - others[0][0] < self.margin:
                return words, f"not sure: {name(word)} or {name(others[0][2])}", False
            if self._cost(word) > self.limit:
                return words, f"not sure: {name(word)}", False
            words.append(self._take(word))


class Closest(Dictation):
    """Acoustic logits in, code out, like `Dictation`: the closest words, then the same compiled machine."""

    def __init__(self, vocab, net=None, **settings):
        self.columns = np.zeros((max(vocab.values()) + 1, len(G.PHONES)))
        for symbol, column in vocab.items():
            self.columns[column, G.phone_code(symbol)] = 1
        self.search = Search(G.new_state(), **settings)
        super().__init__(vocab, net)

    def reset(self):
        super().reset()
        self.silent = PAUSE                    # frames without a sound
        self.doubt = self.open = False         # doubt: write nothing until the next pause. open: nor end the line
        self.search.fresh = True

    def scores(self, logits):
        """logits: [1, frames, vocabulary] -> the score of every sound in each frame, 0 for the likeliest"""
        x = logits[0].double().cpu().numpy()
        silence = np.ptp(x, axis=1) <= 1                     # what the frontend writes when it did not run the model
        x = np.exp(x - x.max(1, initial=0, keepdims=True)) @ self.columns
        x = np.log(np.maximum(x, 1e-12))
        x[:, G.OTHER] -= FOREIGN
        x -= x.max(1, initial=NEVER, keepdims=True)
        x[silence] = -20
        x[silence, G.BLANK] = 0
        return x

    def feed(self, logits):
        return [r for l in self.scores(logits) for r in self.hear(l)]

    def hear(self, l):
        """One frame. -> list of (code written, error message)"""
        self.silent = self.silent + 1 if l[G.BLANK] == 0 else 0
        if self.silent < PAUSE:
            if self.doubt:
                return []
            out = []
            if self.search.fresh:
                out += self._work()                          # the end of the last line may still be in the queue
                self.search.restart([int(x) for x in self.state[0]])
            self.search.step(l)
            while not self.doubt and (word := self.search.certain()):
                token, cost = word
                if cost > self.search.limit:
                    out += self._refuse(f"not sure: \"{spelled(token)}\"")
                else:
                    out += self._say(token)
            return out
        if self.silent == PAUSE:
            return self._pause()
        return [] if self.open else self._step(torch.zeros(1, 1))      # the machine counts the silence

    def _pause(self):
        out = []
        if not self.doubt and not self.search.fresh:
            words, doubt, noise = self.search.finish()
            for token, _ in words:
                out += self._say(token)
            if doubt:
                out += self._refuse(doubt)
            elif noise:
                out.append(("", G.ERRORS[G.E_UNKNOWN]))
        self.doubt, self.search.fresh = False, True
        self.state[0, G.SILENCE] = G.WORD_PAUSE
        return out

    def _refuse(self, problem):
        self.doubt = self.open = True
        return [("", problem)]

    def _say(self, token):
        """Hand a word to the machine and let it write."""
        self.open = False
        self.state[0, G.QUEUE], self.state[0, G.QUEUED], self.state[0, G.SILENCE] = token, 1, 0
        return self._work()

    def _work(self):
        out = []
        while self.state[0, G.QUEUED]:
            out += self._step(torch.zeros(1, 1))
        return out

    def flush(self):
        out = self._pause() if self.silent < PAUSE else []
        self.silent = PAUSE
        return out if self.open else out + super().flush()
