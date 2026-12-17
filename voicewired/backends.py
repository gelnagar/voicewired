"""Backends: the neural network that turns sound into code.

Three kinds, chosen by "type" in the config:
  llama-server  a local model file run by llama.cpp (the default, Voxtral)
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
import urllib.request
from pathlib import Path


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

    def speech_to_code(self, wav, language, instructions):
        req = urllib.request.Request(self.url + "/v1/chat/completions",
                                     json.dumps(self.payload(wav, instructions)).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["choices"][0]["message"]["content"]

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


KINDS = {"llama-server": LlamaServer, "server": Server, "python": PythonNet}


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
