# voicewired

Talk through the code you want, in plain language, and get the code.

- **Sound in, code out.** Your microphone audio goes straight into
  [Voxtral](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507), Mistral's
  open audio model. There is no speech-to-text transcript in between.
- **Runs on your laptop.** Nothing leaves the machine. Settings are picked from
  your chip so it stays cool.
- **Hardly any commands.** You speak, you pause, the code appears. A small
  hand-wired neural network (from
  [Handwired-Python-neural-network](https://github.com/gelnagar/Handwired-Python-neural-network))
  hears when you start and stop.
- **JavaScript first, then whatever you like.** Add languages and other neural
  networks in a settings file.

## Status

Checked on a Linux test machine with no GPU:

- A spoken clip ("I want a function called add that takes two numbers...")
  went through the voice gate and Voxtral and came back as correct JavaScript.
- `pytest` passes (9 tests).

Not yet checked: a live microphone, and a real laptop. The test machine had no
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

Stay quiet for a second while it measures the room, then talk. For example:

> "Okay, so I want a function called add that takes two numbers, A and B, and
> gives back their sum. Then make a constant called total and set it to add of
> two and three."

```javascript
const add = (a, b) => a + b;

const total = add(2, 3);
```

The code is printed and copied to the clipboard. The first run downloads the
model (about 3.2 GB).

| Command | What it does |
|---|---|
| `voicewired listen` | Listen to the microphone and write code as you talk |
| `voicewired listen -l python` | Same, in another language |
| `voicewired listen -o notes.js` | Also append the code to a file |
| `voicewired file clip.wav` | Write code from a recorded WAV file |
| `voicewired backends` | List the networks and languages available |
| `voicewired add NAME FILE.py` | Add your own neural network |
| `voicewired doctor` | Show chip, settings and what is missing |

## Staying cool

- One small model: Voxtral Mini 3B, compressed to 4 bits (about 2.5 GB plus a
  0.7 GB audio part).
- It uses half of the fast cores, and the built-in GPU on Apple Silicon.
- The model only works after you finish an utterance. While you talk or sit
  silent, only the 25-unit voice gate runs.
- Each answer is capped in length (`max_tokens`).

## Customize

Settings live in `~/.config/voicewired/config.toml`. Everything is optional.

```toml
language = "javascript"      # the default output language
backend = "voxtral"          # the default network
pause_seconds = 1.5          # how long a silence ends an utterance

# Add a language
[languages.rust]
name = "Rust"
hint = "Write idiomatic Rust."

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
microphone ─► 30 ms frames ─► voice gate ─► utterance ─► Voxtral ─► code
                              (hand-wired)   (WAV)        (llama.cpp)
```

| File | Job |
|---|---|
| `voicewired/handwired.py` | Builds neural networks from rules instead of training |
| `voicewired/gate.py` | The voice gate: start after 3 loud frames, stop after a pause |
| `voicewired/audio.py` | Loudness, WAV reading and writing |
| `voicewired/hardware.py` | Reads the chip and memory, picks cool settings |
| `voicewired/backends.py` | The pluggable networks |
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

## Limits

- llama.cpp labels its audio support experimental.
- Only one compression level of the model is published for llama.cpp, so there
  is no smaller option for low-memory machines. It needs about 3.2 GB free.
- The voice gate works on loudness, so a loud room can trigger it.
- The code goes to the terminal and clipboard. It is not typed at your cursor.
- Each utterance is independent: the model does not remember earlier code.
