import json
import random
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from voicewired import audio, backends, cli, config, hardware, prompts
from voicewired.gate import VoiceGate, build_gate, gate_reference


def test_gate_network_matches_plain_python():
    params = dict(on_db=40, off_db=35, start_frames=3, stop_frames=8)
    circuit, outs = build_gate(**params)
    rng = random.Random(1)
    state, starts = (0, 0, 0), 0
    for _ in range(20000):
        # runs of similar loudness, so the gate really opens and closes
        level = rng.choice([20, 34, 35, 39, 40, 41, 70]) if rng.random() < 0.2 else level_prev(state, rng)
        got = tuple(int(v) for v in circuit.run(outs, level=level, speaking=state[0],
                                                loud=state[1], quiet=state[2]))
        assert got == gate_reference(level, *state, **params)
        starts += got[0] and not state[0]
        state = got
    assert starts > 50


def level_prev(state, rng):
    return 60 if (state[1] > 0) ^ (rng.random() < 0.1) else 20


def _tone(seconds, amplitude):
    t = np.arange(int(seconds * audio.RATE)) / audio.RATE
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def test_utterances_cut_at_pauses():
    rng = np.random.default_rng(0)
    quiet = lambda s: rng.integers(-20, 20, int(s * audio.RATE)).astype(np.int16)
    stream = np.concatenate([quiet(1), _tone(2, 8000), quiet(0.3), _tone(1, 8000), quiet(2),
                             _tone(1.5, 8000), quiet(2)])
    gate = VoiceGate(on_db=40, off_db=35, stop_frames=30)
    cuts = list(cli.utterances(audio.frames(stream), gate, max_frames=2000))
    lengths = [len(c) / audio.RATE for c in cuts]
    assert len(cuts) == 2                       # the 0.3 s gap does not split the first one
    assert 3.3 < lengths[0] < 4.7 and 1.5 < lengths[1] < 2.9


def test_utterance_is_cut_at_the_maximum_length():
    gate = VoiceGate(on_db=40, off_db=35)
    cuts = list(cli.utterances(audio.frames(_tone(10, 8000)), gate, max_frames=100))
    assert cuts and all(len(c) <= 110 * audio.FRAME for c in cuts)


def test_wav_round_trip(tmp_path):
    x = _tone(0.5, 5000)
    (tmp_path / "a.wav").write_bytes(audio.wav_bytes(x))
    assert np.array_equal(audio.read_wav(tmp_path / "a.wav"), x)
    assert audio.level_db(np.zeros(480, dtype=np.int16)) == 0
    assert audio.level_db(x[:480]) > 60


def test_profile_uses_half_the_cores_and_the_gpu_on_apple_silicon():
    mac = hardware.Hardware("Darwin", "arm64", "Apple M3", cores=8, ram_gb=16)
    p = hardware.profile(mac)
    assert (p.threads, p.gpu_layers) == (4, 99)
    intel = hardware.Hardware("Linux", "x86_64", "Intel", cores=4, ram_gb=4)
    p = hardware.profile(intel)
    assert (p.threads, p.gpu_layers) == (2, 0)
    assert any("memory" in n for n in p.notes)
    assert hardware.detect().cores >= 1


def test_javascript_is_the_default_language_and_fences_are_removed():
    cfg = config.load("/nonexistent/config.toml")
    name, text = prompts.instructions(cfg)
    assert name == "JavaScript" and "JavaScript" in text
    assert prompts.instructions(cfg, "python")[0] == "Python"
    with pytest.raises(ValueError):
        prompts.instructions(cfg, "cobol")
    assert prompts.clean_code("```javascript\nconst a = 1;\n```") == "const a = 1;"
    assert prompts.clean_code("const a = 1;") == "const a = 1;"


def test_config_file_adds_languages_and_networks(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('language = "rust"\n[languages.rust]\nname = "Rust"\nhint = "Idiomatic."\n')
    net = tmp_path / "my_net.py"
    net.write_text("def speech_to_code(wav, language, instructions):\n"
                   "    return f'{language}:{len(wav)}'\n")
    config.add_net("mine", net, path)
    cfg = config.load(path)
    assert prompts.instructions(cfg)[0] == "Rust"
    assert "voxtral" in cfg["backends"]                 # defaults are kept
    backend = backends.make(cfg, "mine")
    assert backend.speech_to_code(b"12345", "Rust", "") == "Rust:5"
    with pytest.raises(ValueError):
        config.add_net("mine", net, path)               # no silent overwrite
    with pytest.raises(ValueError):
        backends.make(cfg, "nope")


class _Fake(BaseHTTPRequestHandler):
    seen = []

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.seen.append(body)
        reply = {"choices": [{"message": {"content": "```js\nconst x = 1;\n```"}}]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_server():
    server = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Fake.seen.clear()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_file_command_sends_audio_and_prints_code(fake_server, tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'backend = "local"\n[backends.local]\ntype = "server"\nurl = "{fake_server}"\n')
    monkeypatch.setenv("VOICEWIRED_CONFIG", str(cfg))
    wav = tmp_path / "a.wav"
    wav.write_bytes(audio.wav_bytes(_tone(0.5, 5000)))
    out = tmp_path / "out.js"
    cli.main(["file", str(wav), "--no-copy", "--out", str(out)])
    assert capsys.readouterr().out.strip() == "const x = 1;"
    assert out.read_text() == "const x = 1;\n\n"
    audio_part, text_part = _Fake.seen[0]["messages"][0]["content"]
    assert audio_part["type"] == "input_audio" and audio_part["input_audio"]["format"] == "wav"
    assert "JavaScript" in text_part["text"]
    assert _Fake.seen[0]["temperature"] == 0


def test_llama_server_command_uses_the_cool_profile():
    prof = hardware.Profile(threads=4, gpu_layers=99, notes=[])
    b = backends.make(config.load("/nonexistent"), profile=prof)
    cmd = b.command()
    assert cmd[0] == "llama-server" and "ggml-org/Voxtral-Mini-3B-2507-GGUF:Q4_K_M" in cmd
    assert cmd[cmd.index("-t") + 1] == "4" and cmd[cmd.index("-ngl") + 1] == "99"


# ---- hotkey -------------------------------------------------------------
from voicewired.hotkey import HotkeyMachine, loop


def test_hold_to_talk():
    m = HotkeyMachine()
    assert m.down(0.0) == "start"
    assert m.down(0.5) is None                 # auto-repeat is ignored
    assert m.up(2.0) == "send"
    assert m.state == "idle"


def test_double_tap_locks_on_and_one_more_tap_finishes():
    m = HotkeyMachine()
    assert m.down(0.0) == "start"
    assert m.up(0.1) is None                   # first tap
    assert m.tick(0.2) is None
    assert m.down(0.3) is None and m.state == "locked"
    assert m.up(0.4) is None
    assert m.tick(30.0) is None                # stays on with hands off the keyboard
    assert m.down(31.0) == "send"
    assert m.up(31.1) is None and m.state == "idle"


def test_single_stray_tap_is_thrown_away():
    m = HotkeyMachine()
    assert m.down(0.0) == "start"
    assert m.up(0.1) is None
    assert m.tick(0.3) is None
    assert m.tick(0.6) == "cancel" and m.state == "idle"


class _FakeRecorder:
    def __init__(self):
        self.log = []

    def start(self):
        self.log.append("start")

    def stop(self):
        self.log.append("stop")
        return np.zeros(audio.RATE * 2, dtype=np.int16)


def _play(script, **kw):
    """script: list of (clock time, event or None)."""
    it, now = iter(script + [(None, "quit")]), [0.0]

    def next_event():
        t, e = next(it)
        if e == "quit":
            return "quit"
        now[0] = t
        return (e, t) if e else None

    rec, handled = _FakeRecorder(), []
    loop(next_event, HotkeyMachine(), rec, handled.append, clock=lambda: now[0],
         say=lambda text: None, **kw)
    return rec.log, handled


def test_loop_records_on_hold_and_sends_on_release():
    log, handled = _play([(0.0, "down"), (1.0, None), (2.0, "up")])
    assert log == ["start", "stop"] and len(handled) == 1


def test_loop_cancels_a_stray_tap_and_stops_a_forgotten_session():
    log, handled = _play([(0.0, "down"), (0.1, "up"), (0.6, None)])
    assert log == ["start", "stop"] and handled == []
    log, handled = _play([(0.0, "down"), (0.1, "up"), (0.2, "down"), (0.3, "up"),
                          (5.0, None), (11.0, None), (12.0, "down"), (12.1, "up")],
                         max_seconds=10)
    assert log[:2] == ["start", "stop"] and len(handled) >= 1


# ---- update -------------------------------------------------------------
import subprocess

from voicewired import update as updater


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                    "commit.gpgsign=false", *args], cwd=cwd, check=True, capture_output=True)


def test_update_pulls_new_commits_and_reinstalls_only_when_needed(tmp_path):
    origin, laptop = tmp_path / "origin", tmp_path / "laptop"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    (origin / "pyproject.toml").write_text("v1")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-qm", "one")
    _git(tmp_path, "clone", "-q", str(origin), str(laptop))
    said, installs = [], []
    run = lambda: updater.update(laptop, log=said.append, install=installs.append)

    assert run() is False and said[-1] == "already up to date."

    (origin / "code.py").write_text("x = 1")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-qm", "add code")
    assert run() is True and (laptop / "code.py").exists() and installs == []
    assert "add code" in said[-1]

    (origin / "pyproject.toml").write_text("v2")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-qm", "new dependency")
    assert run() is True and installs == [laptop]

    with pytest.raises(RuntimeError):
        updater.update(tmp_path / "nowhere")


def test_literal_mode_uses_the_literal_instruction_with_examples():
    cfg = config.load("/nonexistent/config.toml")
    normal = prompts.instructions(cfg, "python")[1]
    literal = prompts.instructions(cfg, "python", literal=True)[1]
    assert "plain language" in normal and "plain language" not in literal
    assert "pd.Series()" in normal and "pd.Series()" in literal
    cfg["languages"]["rust"] = {"name": "Rust"}          # a language without examples still works
    assert "Examples" not in prompts.instructions(cfg, "rust", literal=True)[1]


# ---- sounds-first backend ------------------------------------------------
from voicewired import lexicon, phonemes


def _small_lexicon():
    entries = [(w, p.split(), 0.5) for w, prons in lexicon.CODE_WORDS.items()
               for p in prons.split(" | ")]
    entries += [(l, p.split(), 0.8) for l, p in lexicon.LETTERS.items()]
    entries += [("hello", "HH AH L OW".split(), 1.0), ("world", "W ER L D".split(), 1.0),
                ("one", "W AH N".split(), 1.0), ("to", "T UW".split(), 0.3),
                ("three", "TH R IY".split(), 1.0), ("items", "AY T AH M Z".split(), 1.5)]
    return lexicon.Lexicon(entries)


def test_ctc_decode_merges_repeats_drops_blanks_and_marks_pauses():
    names = {1: "p", 2: "ɪ", 3: "n"}
    ids = [0, 1, 1, 0, 2, 2, 2, 0, 0, 3] + [0] * 12 + [1, 1]
    assert phonemes.ctc_decode(ids, 0, names) == ["p", "ɪ", "n", "/", "p"]
    assert phonemes.respell(["oʊ", "p", "ə", "n", "/", "k", "w", "oʊ", "t"]) == "oh-p-uh-n / k-w-oh-t"


def test_sounds_are_matched_to_words_by_pronunciation():
    lex = _small_lexicon()
    heard = ("p ɹ ɪ n t / oʊ p ə n p ɚ ɹ ɛ n / k w oʊ t / h ə l oʊ k ɑː m ə w ɜː l d / "
             "k w oʊ t / k l oʊ z p ɚ ɹ ɛ n").split()
    tokens = lex.decode(heard)
    assert " ".join(tokens) == ("print / open paren / quote / hello comma world / "
                                "quote / close paren")
    assert " ".join(lexicon.symbolize(tokens)) == 'print ( " hello , world " )'


def test_mishearings_letters_numbers_and_unknown_names():
    lex = _small_lexicon()
    # "paren" heard with a wrong vowel still matches; D F said as letters becomes df
    tokens = lex.decode("d iː ɛ f iː k w əl z oʊ p ə n p ɚ ɹ ɪ n".split())
    assert lexicon.symbolize(tokens) == ["df", "=", "("]
    # "to" between symbols is the number two
    tokens = lex.decode("oʊ p ə n b ɹ æ k ɪ t w ʌ n k ɑː m ə t uː k ɑː m ə θ ɹ iː".split())
    assert lexicon.symbolize(tokens) == ["[", "1", ",", "2", ",", "3"]
    # a made-up name fits no pronunciation, so it is kept as its sound
    tokens = lex.decode("z oːɹ b l æ t iː k w əl z".split())
    assert tokens == ["~zorblat", "equals"]


class _FakeRecogniser:
    def load(self):
        pass

    def phonemes(self, samples):
        return "p ɹ ɪ n t / oʊ p ə n p ɚ ɹ ɛ n / k l oʊ z p ɚ ɹ ɛ n".split()


def test_sounds_backend_sends_text_not_audio_to_the_cleanup_model(fake_server):
    cfg = config.load("/nonexistent")
    cfg["backends"]["sounds"]["port"] = int(fake_server.rsplit(":", 1)[1])
    for literal, expect in ((True, "Dictated: print ( )"),
                            (False, "Heard: print / open paren / close paren")):
        b = backends.make(cfg, "sounds")
        b.recogniser, b.lexicon, b.show_sounds, b.literal = _FakeRecogniser(), _small_lexicon(), False, literal
        name, text = prompts.instructions(cfg, "python", literal)
        out = b.speech_to_code(audio.wav_bytes(_tone(0.5, 5000)), name, text)
        # the fake model answers "const x = 1;", which changes the dictated symbols:
        # in literal mode that answer is refused and the dictated line is used as heard
        assert prompts.clean_code(out) == ("print()" if literal else "const x = 1;")
        content = _Fake.seen[-1]["messages"][0]["content"]
        assert isinstance(content, str) and expect in content     # text only: no audio part


# ---- language network ---------------------------------------------------
from voicewired import langnet

_PRONS = {"print": [["P", "R", "IH", "N", "T"]], "open": [["OW", "P", "AH", "N"]],
          "data": [["D", "EY", "T", "AH"]], "frame": [["F", "R", "EY", "M"]],
          "mat": [["M", "AE", "T"]], "plot": [["P", "L", "AA", "T"]], "lib": [["L", "IH", "B"]]}
_lookup = lambda w: _PRONS.get(w, [])


def test_unit_weights_are_computed_from_the_pronunciation_and_match_the_circuit():
    pron = "P ER EH N".split()
    w, bias = langnet.unit_weights(pron)
    circuit, out, names = langnet.as_circuit(pron)
    for heard in ("P ER EH N", "P ER IH N", "B ER EH N", "K AA M AH", "P ER EH N Z", "P ER EH"):
        x = langnet.encode(heard.split())
        matrix = max(0.0, float(w @ x + bias))
        wired = float(circuit.run(out, **dict(zip(names, x))))
        assert abs(matrix - wired) < 1e-5
    fires = lambda heard: float(w @ langnet.encode(heard.split()) + bias) > 0
    assert fires("P ER EH N") and fires("P ER IH N")         # exact, and one near miss
    assert not fires("K AA M AH") and not fires("P ER EH N Z") and not fires("P ER EH")


def test_each_language_gets_its_own_network_and_literal_adds_the_keyboard():
    py = langnet.build("python", _lookup)
    js = langnet.build("javascript", _lookup)
    assert "elif" in py.tokens and "elif" not in js.tokens
    assert "const" in js.tokens and "const" not in py.tokens
    assert "(" not in py.tokens
    lit = langnet.build("python", _lookup, literal=True)
    assert {"(", "_", ";", "="} <= set(lit.tokens)
    heard = "D EH F OW P AH N P ER R IH N".split()            # "def open paren", paren misheard
    assert ("def" in [t for _, t, _ in lit.candidates(heard, 0)]
            and "(" in [t for _, t, _ in lit.candidates(heard, 3)])
    assert "DataFrame" in [t for _, t, _ in py.candidates("D EY T AH F R EY M".split(), 0)]


def test_learned_names_join_the_network_and_symbols_are_guarded():
    net = langnet.build("python", _lookup, extra={"matplotlib": "say: mat plot lib", "sk": "EH S K EY"})
    assert "matplotlib" in [t for _, t, _ in net.candidates("M AE T P L AA T L IH B".split(), 0)]
    assert "sk" in net.tokens
    assert lexicon.format_literal(["~sorblat", "=", "~flimp", ".", "~kwahzul", "(", ")"]) == "sorblat = flimp.kwahzul()"
    assert lexicon.format_literal('print ( " hello , world " )'.split()) == 'print("hello, world")'
    assert lexicon.symbols_of("a = f.g()") != lexicon.symbols_of("a = f_g()")


def test_add_pronunciation_writes_the_settings_file(tmp_path):
    path = tmp_path / "config.toml"
    config.add_pronunciation("python", "sklearn", "say: S K learn", path)
    config.add_pronunciation("python", "matplotlib", "say: mat plot lib", path)
    assert config.load(path)["vocabulary"]["python"] == {"sklearn": "say: S K learn",
                                                         "matplotlib": "say: mat plot lib"}
    with pytest.raises(ValueError):
        config.add_pronunciation("python", "sklearn", "say: x", path)
