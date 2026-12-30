"""The command itself, reading recordings, and pulling the latest code."""
import subprocess
import wave

import numpy as np
import pytest

import main
from voicewired import audio, hardware
from voicewired import update as updater


def save(path, samples, rate=16_000, channels=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return path


def test_recordings_are_read_as_the_microphone_would_give_them(tmp_path):
    x = audio.read_wav(save(tmp_path / "a.wav", [0, 16384, -32768]))
    assert x.dtype == np.float32 and x.tolist() == [0, 0.5, -1]
    stereo = audio.read_wav(save(tmp_path / "b.wav", [100, 300, -100, -300], channels=2))
    assert np.allclose(stereo * 32768, [200, -200])
    tone = 9000 * np.sin(2 * np.pi * 220 * np.arange(44_100) / 44_100)
    slower = audio.read_wav(save(tmp_path / "c.wav", tone, rate=44_100))
    assert len(slower) == 16_000
    assert np.allclose(slower, 9000 / 32768 * np.sin(2 * np.pi * 220 * np.arange(16_000) / 16_000), atol=1e-3)
    assert len(audio.read_wav(save(tmp_path / "d.wav", []))) == 0


def test_half_of_the_fast_cores_are_used(monkeypatch):
    monkeypatch.setattr(hardware, "fast_cores", lambda: 8)
    assert hardware.cool_threads() == 4
    monkeypatch.setattr(hardware, "fast_cores", lambda: 1)
    assert hardware.cool_threads() == 2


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


def test_new_code_restarts_without_the_update_flag_and_no_network_does_not_stop_it(monkeypatch, capsys):
    started = []
    monkeypatch.setattr(main.os, "execv", lambda program, args: started.append(args[2:]))
    monkeypatch.setattr(main.update, "update", lambda log: True)
    main.pull_then_restart(["--update", "--wav", "a.wav"])
    assert started == [["--wav", "a.wav"]]
    monkeypatch.setattr(main.update, "update", lambda log: False)
    main.pull_then_restart(["--update"])

    def offline(log):
        raise RuntimeError("git pull failed: no network")
    monkeypatch.setattr(main.update, "update", offline)
    main.pull_then_restart(["--update"])
    assert len(started) == 1 and "no network" in capsys.readouterr().err


def test_speed_times_every_way_to_run_and_names_the_fastest(monkeypatch, capsys):
    class Frontend:
        vocab = {"<pad>": 0}

        def __init__(self, dtype, device):
            self.took = {("mps", "float32"): 0.2, ("mps", "float16"): 0.1, ("cpu", "float32"): 1.5}[device, dtype]
            self.hop = 3840 if self.took < 1 else 15360

        def tune(self):
            return self.took

    class Dictation:
        def __init__(self, vocab):
            self.net = self

        def run(self, phones):
            assert phones.shape == (1, 200)

    monkeypatch.setattr(main.CTCFrontend, "from_pretrained", Frontend)
    monkeypatch.setattr(main, "Dictation", Dictation)
    monkeypatch.setattr(main.hardware, "device", lambda: "mps")
    main.main(["--speed"])
    said = capsys.readouterr().out.splitlines()
    assert "100 ms a read, so it reads every 0.24 s" in said[1] and said[2].endswith("too slow for live use")
    assert said[-1] == "fastest: python main.py --device mps --dtype float16"
