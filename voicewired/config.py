"""Settings: built-in defaults, overridden by a TOML file you can edit.

The file lives at ~/.config/voicewired/config.toml (or wherever the
VOICEWIRED_CONFIG environment variable points).
"""
import copy
import os
import shutil
import tomllib
from pathlib import Path

DEFAULTS = {
    "language": "javascript",     # what comes out
    "backend": "voxtral",         # which neural network listens
    "hotkey": "alt_r",            # hold to talk, double-tap for hands-free (alt_r = right Option)
    "literal": False,             # true: always write exactly what is dictated, never interpret
    "auto_update": False,         # true: every `voicewired listen` pulls the latest code first
    "paste": True,                # paste the code where your cursor is
    "pause_seconds": 1.5,         # --auto mode: silence that ends an utterance
    "max_seconds": 60,            # longest single utterance
    "max_tokens": 600,            # cap on the length of the code written per utterance
    "languages": {
        # "examples" show the model how literal dictation maps to characters.
        # Without them it tends to guess at what you meant instead.
        "javascript": {
            "name": "JavaScript",
            "hint": "Use modern JavaScript: const and let, arrow functions where natural.",
            "examples": [
                ["const x equals open bracket one comma two close bracket semicolon",
                 "const x = [1, 2];"],
                ["console dot log open paren quote hi quote close paren semicolon",
                 'console.log("hi");']]},
        "typescript": {
            "name": "TypeScript", "hint": "Add type annotations.",
            "examples": [
                ["const n colon number equals five semicolon", "const n: number = 5;"],
                ["console dot log open paren quote hi quote close paren semicolon",
                 'console.log("hi");']]},
        "python": {
            "name": "Python", "hint": "Follow PEP 8.",
            "examples": [
                ["x equals n p dot zeros open paren three close paren", "x = np.zeros(3)"],
                ["s equals p d dot series open paren close paren", "s = pd.Series()"]]},
    },
    # Extra pronunciations per language, added with `voicewired learn`:
    # vocabulary.python = { "sklearn" = "S K L ER N" }
    "vocabulary": {},
    "backends": {
        "voxtral": {"type": "llama-server",
                    "model": "ggml-org/Voxtral-Mini-3B-2507-GGUF:Q4_K_M",
                    "port": 8791},
        # Sounds first: phonemes -> words by pronunciation -> Mistral cleanup.
        # The cleanup uses the same Mistral model file as "voxtral", as text only.
        "sounds": {"type": "sounds",
                   "phoneme_model": "facebook/wav2vec2-lv-60-espeak-cv-ft",
                   "model": "ggml-org/Voxtral-Mini-3B-2507-GGUF:Q4_K_M",
                   "port": 8791},
    },
}


def config_path():
    return Path(os.environ.get("VOICEWIRED_CONFIG",
                               Path.home() / ".config" / "voicewired" / "config.toml"))


def _merge(base, extra):
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load(path=None):
    cfg = copy.deepcopy(DEFAULTS)
    path = Path(path) if path else config_path()
    if path.exists():
        _merge(cfg, tomllib.loads(path.read_text()))
    return cfg


def add_net(name, source, path=None):
    """Copy a Python network file next to the config and register it as a backend."""
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("the name may contain only letters, digits, - and _")
    path = Path(path) if path else config_path()
    if name in load(path)["backends"]:
        raise ValueError(f"a backend named {name!r} already exists")
    nets = path.parent / "nets"
    nets.mkdir(parents=True, exist_ok=True)
    dest = nets / f"{name}.py"
    shutil.copyfile(source, dest)
    with path.open("a") as f:
        f.write(f'\n[backends.{name}]\ntype = "python"\npath = "{dest.as_posix()}"\n')
    return dest


def add_pronunciation(language, token, phones, path=None):
    """Remember how a token is pronounced, for one language's network."""
    path = Path(path) if path else config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load(path).get("vocabulary", {}).get(language, {})
    if token in existing:
        raise ValueError(f"{token!r} already has a pronunciation for {language}: {existing[token]}")
    text = path.read_text() if path.exists() else ""
    header = f"[vocabulary.{language}]"
    line = f'"{token}" = "{phones}"\n'
    if header in text:
        text = text.replace(header + "\n", header + "\n" + line, 1)
    else:
        text += f"\n{header}\n{line}"
    path.write_text(text)
