# voicewired

Talk through the code you want, in plain language, and get the code.

- **Sound in, code out.** Your microphone audio goes straight into
  [Voxtral](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507), Mistral's
  open audio model. There is no speech-to-text transcript in between.
- **Runs on your laptop.** Nothing leaves the machine. Settings are picked from
  your chip so it stays cool.
- **Works like Wispr Flow.** Hold a hotkey and talk, or double-tap it to keep
  listening hands-free. The code is pasted where your cursor is.
- **Hardly any commands.** You describe what you want in plain language.
- **JavaScript first, then whatever you like.** Add languages and other neural
  networks in a settings file.

## Status

Checked on a Linux test machine with no GPU:

- A spoken clip ("I want a function called add that takes two numbers...")
  went through the voice gate and Voxtral and came back as correct JavaScript.
- `pytest` passes (24 tests), including the hold and double-tap logic.

Not yet checked: a live microphone, the real hotkey and paste, and a real
laptop. The test machine had no
microphone and no GPU, where one answer took over a minute. A laptop GPU should
be far faster, but that speed is unmeasured.

## Set up (Mac)

```bash
brew install llama.cpp
```

```bash
pip install -e .
```

```bash
voicewired doctor
```

`doctor` prints your chip, the settings chosen for it, and anything missing.
On Linux, install llama.cpp your usual way and add PortAudio for the
microphone (`apt install libportaudio2`).

## Use

```bash
voicewired listen
```

Then, in any app:

| Do this | What happens |
|---|---|
| Hold right Option, talk, let go | Records while held, then writes the code |
| Double-tap right Option | Keeps recording hands-free |
| Tap right Option once more | Finishes and writes the code |

The microphone is only open while it is recording. For example, say:

> "Okay, so I want a function called add that takes two numbers, A and B, and
> gives back their sum. Then make a constant called total and set it to add of
> two and three."

```javascript
const add = (a, b) => a + b;

const total = add(2, 3);
```

The code is pasted at your cursor, printed in the terminal and left on the
clipboard. The first run downloads the model (about 3.2 GB).

On a Mac, the app you run this from (Terminal, iTerm, ...) needs three
permissions in System Settings → Privacy & Security: Microphone, Input
Monitoring (to see the hotkey) and Accessibility (to paste).

| Command | What it does |
|---|---|
| `voicewired listen` | Hotkey mode: hold or double-tap, then talk |
| `voicewired listen -k f8` | Use another hotkey |
| `voicewired listen --no-paste` | Only copy to the clipboard, do not paste |
| `voicewired listen --auto` | No hotkey: start on speech, stop at a pause |
| `voicewired listen -l python` | Same, in another language |
| `voicewired listen -o notes.js` | Also append the code to a file |
| `voicewired update` | Pull the latest code from GitHub (reinstalls if dependencies changed) |
| `voicewired listen -u` | Pull first, then start listening |
| `voicewired listen --literal` | Write exactly the symbols I name ("open paren", "dot", "comma"), do not interpret |
| `voicewired learn NAME --say "..."` | Teach a language's network a new name |
| `voicewired file clip.wav` | Write code from a recorded WAV file |
| `voicewired backends` | List the networks and languages available |
| `voicewired add NAME FILE.py` | Add your own neural network |
| `voicewired doctor` | Show chip, settings and what is missing |

## Staying cool

- One small model: Voxtral Mini 3B, compressed to 4 bits (about 2.5 GB plus a
  0.7 GB audio part).
- It uses half of the fast cores, and the built-in GPU on Apple Silicon.
- The model only works after you finish an utterance. Between utterances
  nothing runs, and the microphone is closed.
- Each answer is capped in length (`max_tokens`).

## Customize

Settings live in `~/.config/voicewired/config.toml`. Everything is optional.

```toml
language = "javascript"      # the default output language
backend = "voxtral"          # the default network
hotkey = "alt_r"             # right Option; also ctrl_r, cmd_r, f8, ... or one character
paste = true                 # paste at the cursor
literal = false              # true: always write exactly what is dictated
auto_update = false          # true: every `voicewired listen` pulls the latest code first
pause_seconds = 1.5          # --auto mode: how long a silence ends an utterance

# Add a language. The examples teach the model how you dictate symbols.
[languages.rust]
name = "Rust"
hint = "Write idiomatic Rust."
examples = [["let x equals vec bang open bracket one comma two close bracket semicolon",
             "let x = vec![1, 2];"]]

# Add a model file from your computer
[backends.my-model]
type = "llama-server"
model_path = "~/models/some-audio-model.gguf"
mmproj_path = "~/models/its-audio-part.gguf"
port = 8793

# Add a server that is already running (LM Studio, Ollama, another llama-server).
# It must accept audio in the OpenAI chat format.
[backends.other]
type = "server"
url = "http://localhost:1234"
model = "model-name"
```

### Add your own neural network

Any Python file that defines this one function can be plugged in, whether you
wrote it by hand or had it written in a Claude session:

```python
def speech_to_code(wav_bytes, language, instructions):
    """wav_bytes: a 16 kHz mono WAV file. Return the code as a string."""
    ...
```

```bash
voicewired add echo examples/echo_net.py
```

```bash
voicewired listen --backend echo
```

`add` copies the file next to your settings and registers it. Only add files
you trust: the file runs as ordinary Python on your machine.

## How it works

```
hotkey ─► microphone ─► utterance ─► Voxtral ─► code ─► paste at cursor
                        (WAV)        (llama.cpp)
```

In `--auto` mode there is no hotkey. A hand-wired neural network (built with
[Handwired-Python-neural-network](https://github.com/gelnagar/Handwired-Python-neural-network))
listens to loudness and decides when you started and stopped talking.

| File | Job |
|---|---|
| `voicewired/handwired.py` | Builds neural networks from rules instead of training |
| `voicewired/hotkey.py` | Hold and double-tap logic, recording, paste |
| `voicewired/gate.py` | `--auto` mode's voice gate: start after 3 loud frames, stop after a pause |
| `voicewired/audio.py` | Loudness, WAV reading and writing |
| `voicewired/hardware.py` | Reads the chip and memory, picks cool settings |
| `voicewired/backends.py` | The pluggable networks, including the sounds-first chain |
| `voicewired/phonemes.py` | Sounds-first stage 1: wav2vec2 speech to phonemes |
| `voicewired/langnet.py` | Sounds-first stage 2: the hand-wired network for each language |
| `voicewired/lexicon.py` | Sounds-first stage 2b: ordinary words by pronunciation, and the search that lines everything up |
| `voicewired/prompts.py` | The instruction sent with the audio, per language |
| `voicewired/config.py` | Defaults and the settings file |
| `voicewired/cli.py` | The commands |

## Tests

```bash
pip install -e ".[test]"
```

```bash
python -m pytest -q
```

## Sounds first

A second backend that goes by pronunciation before any language model is
involved. The sounds pass through a hand-wired neural network for the language
you chose, and a Mistral model cleans up what that network heard.

```
microphone ─► wav2vec2 ─► phonemes ─► language network ─► Mistral cleanup ─► code
              (hears)     (sounds)    (hand-wired, per     (tidies names
                                       language)            and spacing)
```

| Stage | What it does | What it knows |
|---|---|---|
| 1. wav2vec2 | Writes down the speech sounds (phonemes) | Sounds only. No words, no code. |
| 2. Language network | Hears the chosen language's keywords, names and, in literal mode, every key on the keyboard | Weights computed from pronunciations. No training. |
| 2b. Dictionary | Fits ordinary English words to whatever the network did not claim | A pronunciation dictionary. No language model. |
| 3. Mistral cleanup | Tidies the result into code | The same Mistral model file as the default backend, used as text only |

### The language network

Each language has its own network, built with the `Circuit` code from
[Handwired-Python-neural-network](https://github.com/gelnagar/Handwired-Python-neural-network).
One unit listens for one pronunciation. The weight from "slot 3 holds the sound
EH" to the unit for `paren` is 1 if EH belongs there, 0.6 for a near miss, 0
otherwise. Nothing is trained; choosing `-l python` loads Python's weights and
`-l javascript` loads JavaScript's.

| Network | Units | Weights |
|---|---|---|
| Python | 94 | 4,761 |
| Python, literal (adds the keyboard) | 223 | 12,154 |
| JavaScript | 78 | 4,213 |
| JavaScript, literal | 207 | 11,606 |

In literal mode the network writes the characters itself, so "open paren"
arrives at the cleanup step already as `(`. If the cleanup model then changes
any dictated symbol, its answer is thrown away and the dictated line is used as
heard. Anything that fits no pronunciation is kept as its sound, so a made-up
name like "zorblat" comes through as `sorblat`.

```bash
pip install -e ".[phoneme]"
```

```bash
voicewired listen --backend sounds --literal -l python
```

It prints what it heard at each stage:

```
  sounds: print / ohpuhnperren / kwoht / huhlohkahmuhwerld / kwoht / klohzperren
  words:  print / ( / " / hello , world / " / )
print("hello, world")
```

The first run downloads the wav2vec2 model (1.3 GB) and a pronunciation
dictionary (3.5 MB). Set `backend = "sounds"` in the settings to make it the
default.

### Teaching it a new name

```bash
voicewired learn matplotlib -l python --say "mat plot lib"
```

That adds a unit for `matplotlib` to the Python network, with weights computed
from how those words are pronounced. Leave out `--say` and the Mistral model is
asked how the name is said. In testing the small Mistral model was poor at
this: of four names it got none right, and every answer was refused by the
built-in check. So for now, give the words yourself.

### Test results

Seven synthesized clips through the real models:

| Result | Clips |
|---|---|
| Correct (5) | the plain-language `add` function, `df = pd.DataFrame()`, `print("hello, world")`, `const items = [1, 2, 3];`, and made-up names `sorblat = flimp.kwahzul()` |
| Partly right (2) | a two-line pandas clip (first line right, second garbled), and a JavaScript clip of made-up names (symbols right, names split into fragments) |

Stages 1 and 2 take under 5 seconds on a CPU. The weak point is still stage 3:
the 3B Mistral model sometimes rewrites what it is given, which is what the
symbol guard catches. You can point the cleanup at a larger Mistral model with
`model =` under `[backends.sounds]`; that is untested.

## Literal dictation

You can also say the symbols themselves: "D F equals P D dot data frame, open
paren, close paren" for `df = pd.DataFrame()`.

Tested with four synthesized clips (three Python, one JavaScript):

| Mode | Result |
|---|---|
| Default | 3 of 4 correct. The model sometimes guesses at what you meant: the clip above became `pd.read_csv(...)`. |
| `--literal` | 4 of 4 correct. |

So use `--literal` (or `literal = true` in the settings) when you want exactly
what you say. These were clear synthetic voices and short lines; real speech
and longer dictation are untested.

## Limits

- llama.cpp labels its audio support experimental.
- Only one compression level of the model is published for llama.cpp, so there
  is no smaller option for low-memory machines. It needs about 3.2 GB free.
- The Fn key (Wispr Flow's default) cannot be used as the hotkey; the default
  is right Option.
- Pasting replaces whatever was on your clipboard.
- In `--auto` mode the voice gate works on loudness, so a loud room can trigger it.
- Each utterance is independent: the model does not remember earlier code.

## License

MIT. See [LICENSE](LICENSE).
