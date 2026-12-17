"""Command line:  voicewired doctor | listen | file | add | backends"""
import argparse
import queue
import shutil
import subprocess
import sys

import numpy as np

from . import audio, backends, config, hardware, prompts
from .gate import VoiceGate


def copy_to_clipboard(text):
    for cmd in (["pbcopy"], ["wl-copy"], ["xclip", "-selection", "clipboard"], ["clip"]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, input=text.encode(), check=False)
            return True
    return False


def emit(code, args):
    print(code + "\n")
    if args.out:
        with open(args.out, "a") as f:
            f.write(code + "\n\n")
    if not args.no_copy:
        copy_to_clipboard(code)


def utterances(frames, gate, max_frames, pre_roll=10):
    """Cut a stream of 30 ms frames into utterances, using the voice gate."""
    recent, current = [], None
    for frame in frames:
        event = gate.step(audio.level_db(frame))
        if event == "start":
            current = recent[-pre_roll:]
        if current is not None:
            current.append(frame)
            if event == "stop" or len(current) >= max_frames:
                yield np.concatenate(current)
                current, recent = None, []
                gate.speaking = gate.loud = gate.quiet = 0
        recent = (recent + [frame])[-pre_roll:]


def mic_frames():
    try:
        import sounddevice as sd
    except (ImportError, OSError) as e:
        sys.exit(f"The microphone library is missing ({e}). Run: pip install sounddevice")
    q = queue.Queue()
    stream = sd.InputStream(samplerate=audio.RATE, channels=1, dtype="int16",
                            blocksize=audio.FRAME,
                            callback=lambda data, *_: q.put(data[:, 0].copy()))
    with stream:
        while True:
            yield q.get()
            if q.qsize() > 100:              # we were busy writing code: skip the backlog
                with q.mutex:
                    q.queue.clear()


def cmd_doctor(args, cfg):
    hw = hardware.detect()
    prof = hardware.profile(hw)
    print(f"chip        {hw.chip} ({hw.system} {hw.machine})")
    print(f"memory      {hw.ram_gb} GB")
    print(f"settings    {prof.threads} threads, {'GPU' if prof.gpu_layers else 'CPU only'}")
    for note in prof.notes:
        print(f"            {note}")
    print(f"llama.cpp   {'found' if shutil.which('llama-server') else 'MISSING (brew install llama.cpp)'}")
    try:
        import sounddevice  # noqa: F401
        print("microphone  library found")
    except (ImportError, OSError):
        print("microphone  library MISSING (pip install sounddevice)")
    print(f"language    {cfg['language']}")
    print(f"backend     {cfg['backend']}")
    print(f"config      {config.config_path()}")


def cmd_backends(args, cfg):
    for name, spec in cfg["backends"].items():
        mark = "*" if name == cfg["backend"] else " "
        detail = spec.get("model") or spec.get("model_path") or spec.get("url") or spec.get("path")
        print(f"{mark} {name:16} {spec.get('type'):13} {detail}")
    print("\nlanguages: " + ", ".join(cfg["languages"]))


def cmd_add(args, cfg):
    dest = config.add_net(args.name, args.path)
    print(f"added {args.name} ({dest}). Use it with: voicewired listen --backend {args.name}")


def _backend(args, cfg):
    return backends.make(cfg, args.backend, hardware.profile(hardware.detect()))


def cmd_file(args, cfg):
    name, text = prompts.instructions(cfg, args.language)
    backend = _backend(args, cfg)
    try:
        wav = audio.wav_bytes(audio.read_wav(args.path))
        emit(prompts.clean_code(backend.speech_to_code(wav, name, text)), args)
    finally:
        backend.close()


def cmd_listen(args, cfg):
    name, text = prompts.instructions(cfg, args.language)
    backend = _backend(args, cfg)
    try:
        if hasattr(backend, "start"):
            backend.start()
        frames = mic_frames()
        print("measuring room noise, stay quiet for a second...")
        floor = int(np.median([audio.level_db(next(frames)) for _ in range(33)]))
        gate = VoiceGate(on_db=floor + 10, off_db=floor + 5,
                         stop_frames=round(cfg["pause_seconds"] / 0.03))
        print(f"listening. Talk through the {name} you want, then pause. Ctrl-C to quit.\n")
        max_frames = round(cfg["max_seconds"] / 0.03)
        for samples in utterances(frames, gate, max_frames):
            print(f"[{len(samples) / audio.RATE:.1f} s heard, writing...]", file=sys.stderr)
            code = prompts.clean_code(backend.speech_to_code(audio.wav_bytes(samples), name, text))
            if code:
                emit(code, args)
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        backend.close()


def main(argv=None):
    p = argparse.ArgumentParser(prog="voicewired", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="show the chip, the chosen settings and what is missing")
    sub.add_parser("backends", help="list the networks and languages you can use")
    add = sub.add_parser("add", help="add your own network from a .py file")
    add.add_argument("name")
    add.add_argument("path")
    for name, text in (("listen", "listen to the microphone and write code as you talk"),
                       ("file", "write code from a recorded WAV file")):
        s = sub.add_parser(name, help=text)
        if name == "file":
            s.add_argument("path")
        s.add_argument("--language", "-l", help="output language (default: javascript)")
        s.add_argument("--backend", "-b", help="which network to use (default: voxtral)")
        s.add_argument("--out", "-o", help="also append the code to this file")
        s.add_argument("--no-copy", action="store_true", help="do not copy to the clipboard")
    args = p.parse_args(argv)
    try:
        cfg = config.load()
        {"doctor": cmd_doctor, "backends": cmd_backends, "add": cmd_add,
         "file": cmd_file, "listen": cmd_listen}[args.command](args, cfg)
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f"voicewired: {e}")


if __name__ == "__main__":
    main()
