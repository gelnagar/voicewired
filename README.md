# voicewired

Say Python out loud and get exactly that Python, typed at your cursor.

> "for i in range length of set" → `for i in range(len(s)):`

- **Nothing is guessed.** No language model is involved at any point. Fixed rules
  turn speech sounds into code. A sound that matches no listed pronunciation, or a
  word that does not fit where you said it, is refused and reported.
- **Punctuation is added for you:** parentheses, square brackets, periods, quotes,
  colons and indentation.
- **Runs on your own machine.** The microphone is open only while dictation is on.

```
microphone ─► CTC phoneme model ─► compiled state machine ─► keystrokes
              (frozen, raw scores)  (weights from code)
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

This is the weak point. Measured on synthesized speech, streamed through the
real phoneme model the way the live app does it, every sentence a dictation of its own:

| Test | Exactly right |
|---|---|
| 20 sentences, 7 voices | 92 of 140 |
| The best voice, the worst voice | 19 of 20, 8 of 20 |

With no language model, nothing repairs a sound that was heard wrong. Nearly
always the engine refuses the word and says so. In 5 of the 140 the code was wrong
without an error, mostly because "names sort" sounds the same as "name sort".
A real voice and a real microphone have not been tested.

### Calibration

`python main.py --calibrate` shows 33 lines to read aloud, which contain every word
once. Where a word was heard in another way than listed ("length" as "lengs"), that way
becomes one more pronunciation. It is kept only if no line gets worse, if it cannot be
taken for another word, and if it is clear which word the changed sound belongs to. The
network is then compiled from the longer list, so it stays exact.

Your voice is stored in `~/.voicewired/voice.json` as lists of sounds, not as a recording.
Calibrating again adds to it. Delete the file to go back.

The gain is small. On 20 other sentences per voice, none of which were used to build it:

| Synthesized voices | Without | Calibrated |
|---|---|---|
| 7 American | 88 of 140 | 91 of 140 |
| 2 British, 4 with a foreign accent | 29 of 120 | 34 of 120 |

Most sounds that go wrong do so by chance ("tex" for "text", a stray "t" between words),
not in the same way each time, and a list of pronunciations cannot catch those.

## How fast is it?

`python main.py --speed` times your own computer and names the fastest setting.

What decides the delay, and what was tried (synthesized speech):

| Part | Setting | Why |
|---|---|---|
| Sound kept in view | 4 s | With 2 s, 41 of 80 sentences were right instead of 57 |
| Lookahead: sound needed after a word | 0.24 s, or 0.48 s until it has heard 2 s of you | With no earlier speech of the same voice in view, one voice fell from 12 to 9 of 20 with the short one |
| Time between reads | 0.12, 0.24, 0.48 or 0.96 s | Shorter costs no accuracy, only computing. At the start it picks the shortest that keeps the model busy at most half of the time. |
| Silence | The model does not run | Pauses cost nothing, and the end of a line is noticed 0.5 s sooner |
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
- A refused word leaves a gap: the words around it are still typed if they fit.
  Look at the status line, which shows what was refused.
- Live use on a Mac (microphone, hotkeys, typing, GPU speed, float16) is written
  but has never been run on one.

## The code

| File | Job |
|---|---|
| `voicewired/ctc_frontend.py` | Streams 60 ms chunks through wav2vec2 and returns its raw scores, 50 frames a second |
| `voicewired/grammar_source.py` | The rules, as plain Python branches: sounds → words → code. This is the specification. |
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
