# voicewired

Say Python out loud and get exactly that Python, typed at your cursor.

> "for i in range length of set" → `for i in range(len(s)):`

- **Nothing is guessed.** No language model is involved at any point. Fixed rules
  turn speech sounds into code. A sound that matches no listed pronunciation, or a
  word that does not fit where you said it, is refused and reported.
- **Brackets, colons and indentation are added for you.**
- **Runs on your own machine.** The microphone is open only while dictation is on.

```
microphone ─► CTC phoneme model ─► compiled state machine ─► keystrokes
              (frozen, raw scores)  (weights from code)
```

## Set up

```bash
pip install -e .
```

The first run downloads the phoneme model (1.3 GB). On a Mac, the app you start
it from (Terminal, iTerm, ...) needs three permissions in System Settings →
Privacy & Security: Microphone, Input Monitoring (to see the hotkey) and
Accessibility (to type).

## Use

| Command | What it does |
|---|---|
| `python main.py` | Live on a Mac: Option+Space starts and stops |
| `python main.py --update` | Pull the latest code from GitHub first, then start |
| `python main.py --wav clip.wav` | Write the code for a recording, on any machine |
| `python main.py --dtype float16` | Half-size numbers, for a GPU |

While it runs, the terminal shows `[STATE | STACK_DEPTH | LAST_EMITTED]`, and
what was refused, if anything.

## What you can say

| Say | Get |
|---|---|
| for … in …, def …, return … | The statement. Its colon, brackets and indentation are added for you. |
| range …, length of … | `range(…)` with 1 to 3 values, `len(…)` with exactly one |
| set | `s` inside a call, `set(…)` anywhere else |
| comma, plus, minus, times, equals | `,` `+` `-` `*` `=` |
| snake max value, camel max value | `max_value`, `maxValue` |
| lit set, lit range | The word itself: `set`, `range` |
| new line, dedent | End the statement; step out one level |
| a to z, zero to ten, and about 40 names | Listed in `COMMANDS`, `NUMBERS` and `WORDS` in `grammar_source.py`. Add a line to teach a word. |

One second of silence ends a statement that is complete, and is ignored in one
that is not. A few phrases sound exactly the same and always come out one way:
"values e" as `value z`, "for o" as "for row".

## How exact is the network?

Every value is a small whole number, and the compiler refuses to build a network
in which any sum could pass 2²⁴, where 32-bit floats stop being exact. The tests
run 500 made-up phoneme sequences through both versions and compare the complete
state after every step, with no rounding.

## How well does it hear?

Measured on synthesized speech, streamed through the real phoneme model:

| Test | Exactly right |
|---|---|
| "for i in range length of set", 5 voices | 5 of 5 |
| 16 other sentences, 5 voices | 51 of 80 (12 of 16 for the best voices, 6 of 16 for the worst) |

This is the weak point. The phoneme model often writes a sound slightly
differently from the dictionary ("equals" with its first vowel dropped, "zero"
run into the word before it), and with no language model nothing repairs that. The
engine then refuses the word and says so: of all the clips run while testing,
one came out wrong without an error ("j" was heard as "g"). A real voice and a
real microphone have not been tested. To help it with your voice, add the way
you say a word as another pronunciation in `grammar_source.py`.

On the 4-core test machine, with no GPU, it needs about 0.8 s of computing per
second of speech, which only just keeps up. A Mac's GPU should be faster, but
that is unmeasured.

## Known limits

- A refused word leaves a gap: the words around it are still typed if they fit.
  Look at the status line, which shows what was refused.
- Text appears about half a second to a second after you say it, because the
  phoneme model needs to hear what follows a sound.
- Editors that indent new lines by themselves will add their own spaces to the
  ones typed. Turn automatic indentation off.
- Live use on a Mac (microphone, hotkey, typing, GPU speed, float16) is written
  but has never been run on one.

## The code

| File | Job |
|---|---|
| `voicewired/ctc_frontend.py` | Streams 60 ms chunks through wav2vec2 and returns its raw scores, 50 frames a second |
| `voicewired/grammar_source.py` | The rules, as plain Python branches: sounds → words → code. This is the specification. |
| `voicewired/compiler.py` | Reads the code of `grammar_source.py` and turns it into linear layers with ReLU, after [handwired](https://chenglou.me/handwired/). No training. |
| `voicewired/macos_runtime.py` | Microphone, Option+Space, typing at the cursor, status line |
| `voicewired/audio.py`, `hardware.py`, `update.py` | Read a WAV file; use half the fast cores; pull the latest code |
| `main.py` | The command |

```bash
pip install -e ".[test]"
```

```bash
python -m pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
