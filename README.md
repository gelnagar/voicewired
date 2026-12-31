# voicewired

Say Python out loud and get exactly that Python, typed at your cursor.

> "for i in range length of set" → `for i in range(len(s)):`

- **No language model** is involved at any point. Each stretch of sound is compared
  with a fixed list of words, and fixed rules turn the words into code.
- **It says when it is not sure.** If no word is close, or two are about equally close,
  it stops there and names them. It does not type its best guess.
- **Punctuation is added for you:** parentheses, square brackets, periods, quotes,
  colons and indentation.
- **Runs on your own machine.** The microphone is open only while dictation is on.

```
microphone ─► CTC phoneme model ─► closest words ─► compiled state machine ─► keystrokes
              (frozen, raw scores)  (fixed list)     (weights from code)
```

## Set up

```bash
pip install -e .
```

The first run downloads the phoneme model (1.3 GB). With the Python libraries it
takes about 1.8 GB of disk space, and 1.7 GB of memory while it runs. On a Mac, the app you start
it from (Terminal, iTerm, ...) needs three permissions in System Settings →
Privacy & Security: Microphone, Input Monitoring (to see the hotkey) and
Accessibility (to type).

## Use

| Command | What it does |
|---|---|
| `python main.py` | Live on a Mac: Option+Space starts and stops |
| `python main.py --rules` | Everything you can say, as a page in your browser, with a box to try it |
| `python main.py --stream line` | Type by `character`, `word` (the default) or `line`. Option+Tab switches while it runs. |
| `python main.py --calibrate` | Read 33 lines aloud once, so that it learns how you say the words (about 3 minutes) |
| `python main.py --match exact` | Accept only words in which every sound was heard exactly as listed |
| `python main.py --speed` | Time this computer, and name the fastest settings |
| `python main.py --update` | Pull the latest code from GitHub first, then start |
| `python main.py --wav clip.wav` | Write the code for a recording, on any machine |
| `python main.py --dtype float16` | Half-size numbers, for a GPU |

While it runs, the terminal shows `[STATE | STACK_DEPTH | LAST_EMITTED]`, what
was refused, and in line mode what is waiting to be typed.

## What you can say

You never say parentheses, brackets, periods, quotes or colons. There is one
closing word, **done**.

| Say | Get | Rule |
|---|---|---|
| length x plus one | `len(x) + 1` | A function takes one value and closes by itself |
| length x plus one **done** | `len(x + 1)` | "done" says where it ends instead |
| items at zero | `items[0]` | "at" opens square brackets around the next word |
| items at i plus one **done** | `items[i + 1]` | More than one word: end with "done" |
| self count | `self.count` | Two names in a row get a period |
| items append x plus one | `items.append(x + 1)` | print, range, append, insert, remove and replace run to the end of the line, or to "done" |
| name equals string hello world **done** | `name = "hello world"` | Quotes go from "string" to "done" |
| total equals max of a comma b | `total = max(a, b)` | "of" after a name calls it |
| for i in range length of set | `for i in range(len(s)):` | Headers get their colon and indentation |
| snake max value, camel max value | `max_value`, `maxValue` | |
| lit sum | `sum` | "lit" writes the word itself |

With more than one bracket open, each "done" goes with the latest one that has
not had one. "new line" or one second of silence ends a statement that is
complete, and "dedent" steps out one level.

`python main.py --rules` lists every function, method, name and number. To teach
a word, add a line to `grammar_source.py`; the page and the network follow.

## How exact is the network?

Every value is a small whole number, and the compiler refuses to build a network
in which any sum could pass 2²⁴, where 32-bit floats stop being exact. The tests
run 500 made-up phoneme sequences through both versions and compare the complete
state after every step, with no rounding.

## How well does it hear?

Measured on synthesized speech, streamed through the real phoneme model the way the live
app does it, every sentence a dictation of its own. **A real voice and a real microphone
have not been tested.** In brackets: wrong without a warning.

| Clips | Exactly right | With `--match exact` |
|---|---|---|
| 7 American voices, 40 sentences | 220 of 280 (5) | 193 of 280 (3) |
| 2 British voices and 4 with a foreign accent, 20 sentences | 60 of 120 (6) | 34 of 120 (2) |
| Ordinary talk that is not code, 4 voices, 10 sentences | 40 of 40 refused, after two words at most | |

None of these sentences were used to choose the settings. One small fix, for single letters
at the end of a line, was made after seeing half of them; without it, 218 instead of 220.

What still goes wrong most: "at" against "add", and single letters such as "a" and "e".

### How the closest word is found

The phoneme model scores every sound in every 20 ms. `closest.py` follows the listed
pronunciations through those scores, and keeps the six best readings. Words that the
rules do not allow at that place are left out. A word is typed once both of these hold:

- every reading with another word there is at least 4 times less likely, and
- its own sounds are not too far from what was heard.

Otherwise it writes nothing more until you pause, shows `not sure: "name" or "names"`, and
leaves the line open. Say that word again and go on from there. Once typed, a word is
never taken back.

This is a search for the likeliest words, so it can be wrong. It is not a language model:
any word may follow any other at the same price, and the same sound always gives the same
code. The three numbers it needs were set on 220 of the clips, not on those in the table.

With `--match exact` every sound must be heard exactly as listed. That refuses far more.

### Calibration

`python main.py --calibrate` shows 33 lines to read aloud, which contain every word
once. Where a word was heard in another way than listed ("length" as "lengs"), that way
becomes one more pronunciation. It is kept only if no line gets worse, if it cannot be
taken for another word, and if it is clear which word the changed sound belongs to. The
network is then compiled from the longer list, so it stays exact.

Your voice is stored in `~/.voicewired/voice.json` as lists of sounds, not as a recording.
Calibrating again adds to it. Delete the file to go back.

The gain is small. With `--match exact`, on 20 other sentences per voice:

| Synthesized voices | Without | Calibrated |
|---|---|---|
| 7 American | 88 of 140 | 91 of 140 |
| 2 British, 4 with a foreign accent | 29 of 120 | 34 of 120 |

Most sounds that go wrong do so by chance ("tex" for "text", a stray "t" between words),
not in the same way each time, and a list of pronunciations cannot catch those. The closest
words do. On top of them, calibration gave 63 instead of 60 of the 120 clips with an accent.

## How fast is it?

`python main.py --speed` times your own computer and names the fastest setting.

What decides the delay, and what was tried (synthesized speech):

| Part | Setting | Why |
|---|---|---|
| Sound kept in view | 4 s | With 2 s, 41 of 80 sentences were right instead of 57 |
| Lookahead: sound needed after a word | 0.24 s, or 0.48 s until it has heard 2 s of you | With no earlier speech of the same voice in view, one voice fell from 12 to 9 of 20 with the short one |
| Time between reads | 0.12, 0.24, 0.48 or 0.96 s | Shorter costs no accuracy, only computing. At the start it picks the shortest that keeps the model busy at most half of the time. |
| Silence | The model does not run | Pauses cost nothing, and the end of a line is noticed 0.5 s sooner |
| Closest words | Searched as the sound comes in | About 0.06 s for a second of speech. Words come 0.08 s sooner than with `--match exact`. |
| Rules network | Runs in NumPy, without the weights that are 0 | 0.12 s instead of 0.32 s for a second of speech |

The phoneme model runs on the GPU if there is one. On a Mac that is unmeasured. A
cloud machine with 4 cores and no GPU needs 0.9 to 1.3 s for each read, which is too
slow for live use. The rules always run on the processor: 0.12 s for a second of speech.

A smaller phoneme model (94 instead of 315 million weights) was two and a half times as
fast, but got 33 of 80 sentences right where this one got 61. No pronunciations had
been adjusted to it.

## Typing by character, word or line

The finished text is the same in all three. Tested on 2,800 made-up programs and
30 synthesized recordings:

| Setting | What you see | Pick it when |
|---|---|---|
| `word` (default) | Each word about half a second after you say it. "done" may move a bracket that is already there. | Normally |
| `character` | The same moment as `word`, one character at a time | You like to watch it type, or an app drops characters |
| `line` | Nothing until the line ends, about 1.2 s after its last word. Nothing changes afterwards. | An editor reacts badly to the arrow keys |

## Known limits

- **Set up your editor first.** Editors that add indentation or closing brackets by
  themselves will add theirs to the ones typed. In VS Code:

  ```json
  "editor.autoIndent": "none",
  "editor.autoClosingBrackets": "never",
  "editor.autoClosingQuotes": "never",
  "editor.acceptSuggestionOnEnter": "off"
  ```

- Do not click elsewhere in the middle of a line: "done" counts from where it was typing.
- Every dictation starts at the left edge. To add to a block, dictate the block
  again from its first line.
- Between statements, pause for a second or say "new line". Otherwise two names
  join up: "x equals y count" is `x = y.count`.
- "done" can reach back 60 characters, and 7 things can be open at once.
- After "not sure" the line stays open, however long you wait. Say "new line" to leave it.
  With `--match exact` a refused word leaves a gap instead, and the words around it are
  still typed if they fit.
- Live use on a Mac (microphone, hotkeys, typing, GPU speed, float16) is written
  but has never been run on one.

## The code

| File | Job |
|---|---|
| `voicewired/ctc_frontend.py` | Streams 60 ms chunks through wav2vec2 and returns its raw scores, 50 frames a second |
| `voicewired/grammar_source.py` | The rules, as plain Python branches: sounds → words → code. This is the specification. |
| `voicewired/closest.py` | Finds the listed words closest to the sound, or says that it is not sure |
| `voicewired/compiler.py` | Reads the code of `grammar_source.py` and turns it into linear layers with ReLU, after [handwired](https://chenglou.me/handwired/). No training. |
| `voicewired/calibration.py` | Lines up what you read aloud with what it heard, and keeps your own pronunciations |
| `voicewired/macos_runtime.py` | Microphone, hotkeys, typing by character, word or line, status line |
| `voicewired/rules_page.py`, `rules.html` | The page of everything you can say. Its "try it" box is the writing half of `grammar_source.py`, translated to JavaScript. |
| `voicewired/audio.py`, `hardware.py`, `update.py` | Read a WAV file; use half the fast cores; pull the latest code |
| `main.py` | The command |

```bash
pip install -e ".[test]"
```

```bash
python -m pytest -q
```

That takes a few minutes on one core. The 500-sequence test is split in four, so
with `pytest-xdist` installed `python -m pytest -q -n 4` is faster.

## License

MIT. See [LICENSE](LICENSE).
