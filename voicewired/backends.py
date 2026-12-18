"""Backends: the neural network that turns sound into code.

Four kinds, chosen by "type" in the config:
  llama-server  a local model file run by llama.cpp (Voxtral hears the audio itself)
  sounds        sounds first: wav2vec2 writes down the phonemes, they are matched
                to words by pronunciation, and a Mistral model cleans that up into code
  server        any already-running server that speaks the OpenAI chat format
                and accepts audio
  python        your own network in a .py file that defines
                    speech_to_code(wav_bytes, language, instructions) -> str
"""
import base64
import importlib.util
import json
import shutil
import subprocess
import time
import urllib.error
import sys
import urllib.request
from pathlib import Path

SOUNDS_NOTE = """

You are not given audio. A phoneme recogniser heard the speaker and matched words by sound only, so expect wrong homophones and near-misses (to/two, at/add, some/sum, be/B, one/want). " / " is a pause, and a token starting with ~ is a raw sound.

Heard: {words}"""

LITERAL_NOTE = """This is {language} code that was dictated aloud and matched to words by sound. The symbols are already in place. Tidy it into valid {language} code:
- remove the extra spaces
- join names that were split into small words (for example "read _ csv" is read_csv)
- a token starting with ~ is a name spelled by its sound: keep it as a name, without the ~
- "\\n" means start a new line
- do not add, remove or change any symbol
Output only the code, with no explanation and no Markdown fences.

Dictated: {line}"""


class Server:
    """Talks to an OpenAI-compatible /v1/chat/completions endpoint with audio input."""

    def __init__(self, url, model=None, max_tokens=600, **_):
        self.url, self.model, self.max_tokens = url.rstrip("/"), model, max_tokens

    def payload(self, wav, instructions):
        audio = {"data": base64.b64encode(wav).decode(), "format": "wav"}
        body = {"messages": [{"role": "user", "content": [
                    {"type": "input_audio", "input_audio": audio},
                    {"type": "text", "text": instructions}]}],
                "temperature": 0, "max_tokens": self.max_tokens}
        if self.model:
            body["model"] = self.model
        return body

    def post(self, body):
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    def speech_to_code(self, wav, language, instructions):
        return self.post(self.payload(wav, instructions))

    def healthy(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def close(self):
        pass


class LlamaServer(Server):
    """Starts llama-server on first use, with the cool-running hardware profile."""

    def __init__(self, model=None, model_path=None, mmproj_path=None, port=8791,
                 max_tokens=600, profile=None, **_):
        super().__init__(f"http://127.0.0.1:{port}", max_tokens=max_tokens)
        self.port, self.profile, self.process = port, profile, None
        self.hf_model, self.model_path, self.mmproj_path = model, model_path, mmproj_path

    def command(self):
        cmd = ["llama-server", "--port", str(self.port), "-c", "4096"]
        if self.model_path:
            cmd += ["-m", str(Path(self.model_path).expanduser())]
            if self.mmproj_path:
                cmd += ["--mmproj", str(Path(self.mmproj_path).expanduser())]
        else:
            cmd += ["-hf", self.hf_model]
        if self.profile:
            cmd += ["-t", str(self.profile.threads), "-ngl", str(self.profile.gpu_layers)]
        return cmd

    def start(self, wait_seconds=1800, log=print):
        if self.healthy():            # one is already running: use it
            return
        if not shutil.which("llama-server"):
            raise RuntimeError("llama-server was not found. Install llama.cpp first "
                               "(on a Mac: brew install llama.cpp).")
        log("starting the model (the first run downloads about 3.2 GB)...")
        self.process = subprocess.Popen(self.command(), stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL)
        deadline = time.time() + wait_seconds
        while not self.healthy():
            if self.process.poll() is not None:
                raise RuntimeError("llama-server stopped while starting; run this to see why:\n  "
                                   + " ".join(self.command()))
            if time.time() > deadline:
                raise RuntimeError("the model did not become ready in time")
            time.sleep(1)

    def speech_to_code(self, wav, language, instructions):
        self.start()
        return super().speech_to_code(wav, language, instructions)

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=10)


class SoundsFirst(LlamaServer):
    """Sounds first. Three stages, one after the other:

      1. wav2vec2 hears the audio and writes phonemes (pronunciation only)
      2. the phonemes are matched to words by pronunciation (no language model)
      3. a Mistral model cleans that up into code in the chosen language
    """

    def __init__(self, phoneme_model=None, show_sounds=True, **kw):
        super().__init__(**kw)
        from . import lexicon, phonemes
        self._phonemes, self._lexicon_module = phonemes, lexicon
        self.recogniser = phonemes.PhonemeModel(phoneme_model or phonemes.MODEL)
        self.lexicon, self.show_sounds = None, show_sounds
        self.literal = False             # set by the command line for --literal
        self.language_key = None         # set by the command line: "python", "javascript", ...
        self.vocabulary = {}             # extra pronunciations per language (voicewired learn)
        self._nets, self._prons = {}, None

    def start(self, **kw):
        super().start(**kw)
        self.recogniser.load()
        if self.lexicon is None:
            self.lexicon = self._lexicon_module.load()

    def hear(self, wav):
        """WAV bytes -> (tokens matched by sound, sound spelling)."""
        import io
        import wave

        import numpy as np
        with wave.open(io.BytesIO(wav)) as w:
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if self.lexicon is None:
            self.lexicon = self._lexicon_module.load()
        self.lexicon.language_net = self.language_net()
        heard = self.recogniser.phonemes(samples)
        return self.lexicon.decode(heard), self._phonemes.respell(heard).replace("-", "")

    def language_net(self):
        """The hand-wired network for the chosen language (built once, weights computed)."""
        key = (self.language_key, self.literal)
        if key[0] is None:
            return None
        if key not in self._nets:
            from . import langnet
            if self._prons is None:
                self._prons = self._lexicon_module.pronunciations()
            self._nets[key] = langnet.build(key[0], lambda w: self._prons.get(w, []), self.literal,
                                            self.vocabulary.get(key[0]))
        return self._nets[key]

    def cleanup_prompt(self, tokens, language, instructions):
        if self.literal:
            line = " ".join(self._lexicon_module.symbolize(tokens)).replace("\n", "\\n")
            return LITERAL_NOTE.format(language=language, line=line)
        return instructions + SOUNDS_NOTE.format(words=" ".join(tokens))

    def speech_to_code(self, wav, language, instructions):
        tokens, sounds = self.hear(wav)
        if self.show_sounds:
            print(f"  sounds: {sounds}\n  words:  {' '.join(tokens)}", file=sys.stderr)
        if not [t for t in tokens if t != "/"]:
            return ""
        self.start()
        text = self.cleanup_prompt(tokens, language, instructions)
        code = self.post({"messages": [{"role": "user", "content": text}],
                          "temperature": 0, "max_tokens": self.max_tokens})
        if self.literal:
            # The cleanup may tidy names and spacing but must not touch the dictated symbols.
            lex = self._lexicon_module
            dictated = lex.format_literal(lex.symbolize(tokens))
            from .prompts import clean_code
            if lex.symbols_of(clean_code(code)) != lex.symbols_of(dictated):
                if self.show_sounds:
                    print("  cleanup changed the symbols; using the dictated line as heard", file=sys.stderr)
                return dictated
        return code

    def learn(self, token, language):
        """Ask the Mistral model how a name is said aloud, as ordinary words and letters.

        Returns e.g. "say: mat plot lib". Every word is checked against the pronunciation
        dictionary, so a made-up answer is refused instead of saved.
        """
        self.start()
        ask = (f"How does a {language} programmer say the name '{token}' out loud? Break it into "
               "ordinary English words and single capital letters. Answer with those words only.\n"
               "numpy -> num pie\nDataFrame -> data frame\nkwargs -> K W args\nstrftime -> S T R F time\n"
               f"{token} ->")
        reply = self.post({"messages": [{"role": "user", "content": ask}],
                           "temperature": 0, "max_tokens": 30})
        import difflib
        line = reply.strip().splitlines()[0] if reply.strip() else ""
        for junk in ("->", "`", "'", '"', "*"):
            line = line.replace(junk, " ")
        words = [w for w in line.split() if w.lower() != token.lower()]
        if self._prons is None:
            self._prons = self._lexicon_module.pronunciations()
        known = lambda w: (len(w) == 1 and w.isalpha()) or w.lower() in self._prons
        covers = difflib.SequenceMatcher(None, "".join(words).lower(), token.lower()).ratio() >= 0.7
        if not words or len(words) > 8 or not all(known(w) for w in words) or not covers:
            raise RuntimeError(f"the model's answer was not usable: {reply.strip()!r}. "
                               'Give the words yourself with --say "..."')
        return "say: " + " ".join(w.upper() if len(w) == 1 else w.lower() for w in words)


class PythonNet:
    """Your own network: a .py file with speech_to_code(wav_bytes, language, instructions)."""

    def __init__(self, path, **_):
        path = Path(path).expanduser()
        spec = importlib.util.spec_from_file_location(f"voicewired_net_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not callable(getattr(module, "speech_to_code", None)):
            raise ValueError(f"{path} must define speech_to_code(wav_bytes, language, instructions)")
        self.fn = module.speech_to_code

    def speech_to_code(self, wav, language, instructions):
        return self.fn(wav, language, instructions)

    def close(self):
        pass


KINDS = {"llama-server": LlamaServer, "sounds": SoundsFirst, "server": Server, "python": PythonNet}


def make(cfg, name=None, profile=None):
    name = name or cfg["backend"]
    try:
        spec = dict(cfg["backends"][name])
    except KeyError:
        known = ", ".join(sorted(cfg["backends"]))
        raise ValueError(f"unknown backend {name!r}; known: {known}") from None
    kind = spec.pop("type", None)
    if kind not in KINDS:
        raise ValueError(f"backend {name!r} has type {kind!r}; use one of: {', '.join(KINDS)}")
    spec.setdefault("max_tokens", cfg["max_tokens"])
    return KINDS[kind](profile=profile, **spec)
