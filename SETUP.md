# Set up voicewired on my laptop

*Paste this whole file into a Claude chat. It is written for Claude to follow
with me, one step at a time.*

## What I want from you

Help me install and try **voicewired** on my laptop. Go one step at a time:
give me one command, wait for me to paste back what it printed, then decide
the next step. Do not give me the whole list at once. If something fails,
diagnose it from the output before moving on.

If you can run commands on my laptop yourself (Claude Code or the desktop app
with access to my machine), run them yourself and only ask me to do the parts
that need a human: granting permissions, pressing the hotkey and speaking.

## What voicewired is

- Repository: https://github.com/gelnagar/voicewired (public, Python).
- I hold a hotkey and describe code out loud in plain language. The audio goes
  straight into Mistral's Voxtral Mini 3B model running locally through
  llama.cpp, and JavaScript is pasted at my cursor. There is no transcript step.
- Hold right Option to talk and release to get the code. Double-tap right
  Option to keep recording hands-free, and tap once more to finish.
- The README in the repository has the full details. Read it if you can.

## What is and is not tested

It was built in a cloud machine with no microphone, keyboard or GPU.

- Tested there: a recorded voice clip turned into correct JavaScript through
  the real model, and 15 unit tests pass.
- **Never tested:** a real microphone, the real hotkey, pasting at the cursor,
  macOS, and speed on a laptop GPU. Expect that some of these need fixing, and
  treat a failure here as a likely bug in voicewired and not my mistake.

## Steps

### 1. Find out what machine this is

Ask me for the output of:

```bash
uname -sm && sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null
```

The steps below assume a Mac with Apple Silicon. If it is something else,
adapt them (llama.cpp and PortAudio install differently on Linux and Windows).
The model needs about 3.2 GB of disk and about the same in memory.

### 2. Install the tools

voicewired needs Python 3.11 or newer. The Python that ships with macOS is
older, so use Homebrew's.

```bash
brew install llama.cpp python@3.12
```

If `brew` is missing, help me install Homebrew first.

### 3. Get the code and install it

```bash
git clone https://github.com/gelnagar/voicewired.git ~/voicewired
```

```bash
cd ~/voicewired && python3.12 -m venv .venv && .venv/bin/pip install -e ".[test]"
```

Make the command available everywhere (the folder must be on my PATH; check
with me and pick another folder if it is not):

```bash
mkdir -p ~/.local/bin && ln -sf ~/voicewired/.venv/bin/voicewired ~/.local/bin/voicewired
```

### 4. Check the install

```bash
cd ~/voicewired && .venv/bin/python -m pytest -q
```

Expect `15 passed`.

```bash
voicewired doctor
```

Expect my chip, a thread count, "GPU" on Apple Silicon, and "found" for
llama.cpp, the microphone library and the hotkey library. Fix anything marked
MISSING before going on.

### 5. Grant macOS permissions

The app I run voicewired from (Terminal, iTerm, ...) needs three permissions
in System Settings → Privacy & Security:

| Permission | Needed for |
|---|---|
| Microphone | recording |
| Input Monitoring | seeing the hotkey |
| Accessibility | pasting at the cursor |

Walk me through adding the terminal app to each. I must quit and reopen the
terminal afterwards.

### 6. First run

```bash
voicewired listen --no-paste
```

The first run downloads about 3.2 GB, so it can sit on "starting the model"
for several minutes. When it says "ready":

1. Hold right Option and say: "I want a function called add that takes two
   numbers, A and B, and gives back their sum."
2. Let go. JavaScript should be printed in the terminal.

Have me time how long it takes from letting go to seeing the code, and tell
you. Then try the double-tap: double-tap right Option, speak, tap once more.

### 7. Try pasting at the cursor

Stop it with Ctrl-C, run plain `voicewired listen`, click into a text editor,
and repeat the hold-and-speak test. The code should appear in the editor.

### 8. Turn on automatic updates (optional)

`voicewired update` pulls the newest code from GitHub. To make every
`voicewired listen` pull first, create `~/.config/voicewired/config.toml`
containing:

```toml
auto_update = true
```

## If something goes wrong

| Symptom | Likely cause |
|---|---|
| Nothing happens when I hold the key | Input Monitoring not granted, or the terminal was not restarted |
| "recording" appears but no code | Microphone permission, or the clip was shorter than 0.4 s |
| Code prints but is not pasted | Accessibility not granted |
| `llama-server stopped while starting` | Run the command it prints to see the real error; often memory or an old llama.cpp |
| Right Option is awkward or clashes | Use another key: `voicewired listen -k f8` |
| Very slow or the laptop gets hot | Tell me the timing and the `voicewired doctor` output |

Useful facts for debugging:

- The code is small: `voicewired/hotkey.py` (hotkey and recording),
  `voicewired/backends.py` (starts `llama-server` and sends the audio),
  `voicewired/cli.py` (commands).
- voicewired starts `llama-server` on port 8791 with
  `-hf ggml-org/Voxtral-Mini-3B-2507-GGUF:Q4_K_M`.
- `voicewired file some.wav --no-copy` runs the model on a recorded WAV file,
  which separates model problems from microphone and hotkey problems.
- `voicewired listen --auto` skips the hotkey and starts on speech, which
  separates hotkey problems from microphone problems.

## At the end, give me a report

A short list I can pass back to the session that wrote voicewired:

- my chip and memory
- which steps worked and which failed, with the exact error text
- seconds from releasing the key to seeing the code
- whether the hold, the double-tap and the paste each worked
- any changes you made to the code to get it working
