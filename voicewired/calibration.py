"""Learns how one person says the words: known lines in, extra pronunciations out.

`python main.py --calibrate` shows lines to read aloud. The sounds that were heard are lined
up with the sounds that were expected, and where a word was heard in another way, that way
becomes one more pronunciation of it. Nothing is trained and nothing is guessed later on:
the word finder gets a longer list, and the network is compiled from it as always.

What is stored is a list of sounds for each line read. No recording is kept.
"""
import json
from pathlib import Path

from . import grammar_source as G

VOICE = Path.home() / ".voicewired" / "voice.json"
# Every word that can be said is in here at least once.
LINES = """
for i in range ten
def start of self comma key
return data at index minus one
print length list
x equals y plus z
count equals total divided by two
names append name
number equals integer input done
result equals sum values times three
for item in sorted items
node equals current at next
user score equals float text
file equals path lower
list insert zero comma a
row equals column plus five
message replace b comma c
keys remove d done new line
print string hello world done
for j in enumerate error
e equals set f
g equals h times six
size equals get minus seven
return min of k comma l
m equals max of n dedent
o equals p plus eight
q equals r minus nine
s equals t plus u
v equals string join w
value equals line strip
literal set equals items pop
camel user add equals word split
snake word yes equals path upper
values sort
""".strip().splitlines()
TWO_WORDS = {"divided by": "divided", "new line": "newline"}
SPOKEN_AS = {**{said: token for token, said in G.SPELLING.items()}, **{said: n for n, said in G.DIGIT_WORDS.items()},
             "literal": "LITERAL"}
VOWELS = "ɑː æ ə aʊ aɪ ɛ ɚ eɪ ɪ iː oʊ ɔɪ ʊ uː ɔːɹ ɑːɹ əl ju iə ɛɹ ɪɹ".split()
ALIKE = ["t d", "s z", "k ɡ", "p b", "f v θ ð", "ʃ ʒ tʃ dʒ", "m n ŋ", "ɹ l w", "ɪ iː j iə", "ʊ uː ju", "ɚ ə ɹ",
         "ɔːɹ ɑːɹ oʊ ɑː", "əl l oʊ", "ɛ æ eɪ", "ɛɹ ɛ ɚ", "ɪɹ ɪ ɚ"]
EXTRA = 1.0                   # a sound too many or one missing
MOST = 0.4                    # of a word may differ, or it is taken for a mistake
UNSURE = 0.3                  # another way to cut the line that is this close: learn nothing from it


def words_of(line):
    """"length x" -> ["CALL_LEN", "x"]"""
    for two, one in TWO_WORDS.items():
        line = line.replace(two, one)
    return [SPOKEN_AS.get(w, w) for w in line.split()]


def _difference(a, b):
    if a == b:
        return 0
    a, b = G.PHONES[a], G.PHONES[b]
    if any(a in group.split() and b in group.split() for group in ALIKE):
        return 0.4
    return 0.6 if a in VOWELS and b in VOWELS else 1.2 if a not in VOWELS and b not in VOWELS else 1.6


COST = [[_difference(a, b) for b in range(len(G.PHONES))] for a in range(len(G.PHONES))]


def distance(said, heard):
    """How far the sounds of every beginning of `heard` are from `said`."""
    row = [EXTRA * n for n in range(len(heard) + 1)]
    for a in said:
        above, row = row, [row[0] + EXTRA]
        for n, b in enumerate(heard):
            row.append(min(above[n] + COST[a][b], above[n + 1] + EXTRA, row[n] + EXTRA))
    return row


def sounds(frames):
    """Phone codes, one per frame -> the sounds, without silence and repeats."""
    return [p for p, before in zip(frames, [G.BLANK, *frames]) if p != before and p != G.BLANK]


def cut(words, heard):
    """Cut the sounds of a line into its words. -> [(first, end, cost, sure)] for each word"""
    ways = [[c for c, t in G.SPOKEN.items() if t == (G.TOKEN[w],)] for w in words]
    far, size, none = 1e9, len(heard), range(len(heard) + 1)
    piece = []                                               # piece[word][first][length] -> cost
    for w in ways:
        most = max(map(len, w)) + 3
        piece.append([[min(c) for c in zip(*(distance(said, heard[k:k + most]) for said in w))] for k in none])
    left = [[0] + [far] * size]                              # left[n][k]: the first n words are the first k sounds
    for p in piece:
        left.append([min(left[-1][k] + p[k][j - k] for k in range(j + 1) if j - k < len(p[k])) for j in none])
    right = [[far] * size + [0]]
    for p in reversed(piece):
        right.insert(0, [min(right[0][k + n] + p[k][n] for n in range(len(p[k]))) for k in none])
    found = []
    for i, p in enumerate(piece):
        options = sorted((left[i][k] + p[k][n] + right[i + 1][k + n], k, k + n)
                         for k in none for n in range(len(p[k])))
        cost, first, end = options[0]
        found.append((first, end, p[first][end - first], options[1][0] - cost > UNSURE))
    return found


def words_heard(heard):
    """The sounds of a line -> its words, by the word finder alone."""
    s, tokens = G.new_state(), []
    for phone in [x for p in heard for x in (p, G.BLANK)] + [G.BLANK] * G.FLUSH_FRAMES:
        for _ in range(G.TICKS):
            G.hear(s, phone)
            tokens += s[G.QUEUE:G.QUEUE + s[G.QUEUED]]
            s[G.QUEUED] = 0
    return [G.TOKENS[t] for t in tokens[:-1]]


def whole_words(heard, spoken):
    """Are these sounds nothing but whole words, one after the other?"""
    return heard in spoken or any(heard[:n] in spoken and whole_words(heard[n:], spoken) for n in range(1, len(heard)))


def differences(lines):
    """[(words, sounds)] -> [(word, the other way it was said)], each once"""
    found = []
    for words, heard in lines:
        for word, (first, end, cost, sure) in zip(words, cut(words, heard)):
            way = tuple(heard[first:end])
            # A sound that two words share was not left out: "equals zero" is said with one z.
            shared = way and (heard[first - 1:first] == [way[0]] or heard[end:end + 1] == [way[-1]])
            if (0 < cost <= MOST * len(way) and sure and not shared and len(way) > 1
                    and not whole_words(way, G.SPOKEN) and (word, way) not in found):
                found.append((word, way))
    return found


def right(lines):
    return sum(words_heard(heard) == words for words, heard in lines)


def learn(lines):
    """[(words, sounds)] -> (pronunciations for `grammar_source.learn`, lines right before, lines right after)

    Each other way of saying a word is tried on all the lines, and kept if none of them gets worse.
    """
    G.learn({})
    voice, before = {}, right(lines)
    best = before
    for word, way in differences(lines):
        more = {**voice, word: voice.get(word, []) + [" ".join(G.PHONES[p] for p in way)]}
        try:
            G.learn(more)
        except AssertionError:             # the network would need more than its three steps per frame
            continue
        now = right(lines)
        if now >= best:
            voice, best = more, now
    G.learn(voice)
    return voice, before, best


# ---- the file --------------------------------------------------------------------
def load(path=None):
    """Use the voice that was saved, if there is one. -> how many pronunciations it adds"""
    path = path or VOICE
    G.learn({})
    if not path.exists():
        return 0
    try:
        voice = json.loads(path.read_text(encoding="utf-8"))["pronunciations"]
        G.learn({word: ways for word, ways in voice.items() if word in G.TOKEN})
    except (ValueError, KeyError, TypeError, AttributeError, AssertionError) as problem:
        G.learn({})
        raise RuntimeError(f"{path} cannot be used ({problem!r}). Calibrate again, or delete it") from None
    return sum(map(len, voice.values()))


def save(new, path=None):
    """Add lines, [(line, sounds)], to those read before and learn from all of them. -> what `learn` returns"""
    path = path or VOICE
    try:
        lines = json.loads(path.read_text(encoding="utf-8"))["lines"]
    except (OSError, ValueError, KeyError, TypeError):
        lines = []
    lines += [[line, " ".join(G.PHONES[p] for p in heard)] for line, heard in new]
    known = [(words_of(line), [G.PHONE[p] for p in heard.split()]) for line, heard in lines]
    learned = learn([(words, heard) for words, heard in known if all(w in G.TOKEN for w in words)])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pronunciations": learned[0], "lines": lines}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return learned


# ---- reading aloud ---------------------------------------------------------------
class Reading:
    """Someone reading the lines aloud, without any hardware: used live and by the tests.

    A line is over after a second of silence. One that does not sound like it at all is asked for again, once.
    """

    def __init__(self, frontend, phones, show=print, lines=LINES):
        """phones: the acoustic model's scores -> phone codes, one per frame"""
        self.frontend, self.phones, self.show, self.lines = frontend, phones, show, lines
        self.read, self.at, self.again = [], 0, False
        self._next()

    def _next(self):
        self.frontend.reset()
        self.frames = []
        if not self.done:
            self.show(f"\n{self.at + 1:3} of {len(self.lines)}   {self.lines[self.at]}")

    @property
    def done(self):
        return self.at == len(self.lines)

    def hear(self, samples):
        """One chunk of sound (60 ms)."""
        self.frames += self.phones(self.frontend.push(samples))
        loudness = self.frontend.loudness
        if self.done or not G.END_PAUSE // G.TICKS <= loudness.silence() < loudness.frames:
            return
        heard = sounds(self.frames + self.phones(self.frontend.flush()))
        if len(heard) > 1:                 # otherwise it was only a noise
            words = words_of(self.lines[self.at])
            fits = sum(cost for _, _, cost, _ in cut(words, heard)) <= MOST * len(heard)
            if fits:
                self.read.append((self.lines[self.at], heard))
            if fits or self.again:
                self.at, self.again = self.at + 1, False
            else:
                self.again = True
                self.show("      That did not sound like this line. Once more, please.")
        self._next()
