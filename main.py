"""Say Python, get exactly that Python. No language model is involved.

    python main.py                    live on a Mac: Option+Space starts and stops
    python main.py --update           the same, but pull the latest code from GitHub first
    python main.py --rules            everything you can say, as a page in your browser
    python main.py --calibrate        read lines aloud, so that it learns how you say the words
    python main.py --speed            how fast this computer is, and which settings suit it
    python main.py --wav clip.wav     write the code for a recording, on any machine
"""
import argparse
import os
import subprocess
import sys
import time
from collections import Counter

from voicewired import audio, calibration, hardware, macos_runtime, rules_page, update
from voicewired.closest import Closest
from voicewired.compiler import Dictation
from voicewired.ctc_frontend import RATE, CTCFrontend
from voicewired.grammar_source import PIECES, SPELLING, render


def pull_then_restart(argv):
    """Pull; if new code arrived, start again so that the new code is what runs."""
    try:
        changed = update.update(log=lambda line: print(line, file=sys.stderr))
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        print(f"could not update, carrying on with the current code ({e})", file=sys.stderr)
        return
    if changed:
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *(a for a in argv if a != "--update")])


def speed(device):
    """Time the sound model in each way this computer can run it, and the rules."""
    import torch
    best = {}
    for where in dict.fromkeys([device or hardware.device(), "cpu"]):
        for dtype in ("float32", "float16") if where != "cpu" else ("float32",):
            frontend = CTCFrontend.from_pretrained(dtype=dtype, device=where)
            took = frontend.tune()
            best[took] = f"--device {where} --dtype {dtype}"
            every = frontend.hop / RATE
            print(f"sound model, {where:4} {dtype}: {took * 1000:5.0f} ms a read, so it reads every {every:.2f} s"
                  + ("" if took < every else ", which is too slow for live use"), flush=True)
    dictation, seconds = Dictation(frontend.vocab), 4
    start = time.perf_counter()
    dictation.net.run(torch.randint(2, 40, (1, seconds * 50)))
    print(f"rules network:            {(time.perf_counter() - start) / seconds * 1000:5.0f} ms for a second of speech")
    print(f"fastest: python main.py {best[min(best)]}")


def calibrate(frontend, dictation):
    """Read lines aloud, and keep how this voice says the words."""
    print("\nRead each line aloud when you see it, the way you would dictate it. After a second of silence\n"
          "the next one follows. It takes about 3 minutes. Ctrl-C stops early and keeps what you read.")
    reading = calibration.Reading(frontend, lambda scores: dictation.phones(scores)[0].int().tolist())
    macos_runtime.listen_to(reading)
    if not reading.read:
        return print("Nothing was read, so nothing changed.")
    print("\nLearning from it...", flush=True)
    voice, before, after = calibration.save(reading.read)
    for word, ways in voice.items():
        print(f"  {SPELLING.get(word, word):10} {' | '.join(ways)}")
    print(f"Lines heard exactly right: {before} before, {after} with your {sum(map(len, voice.values()))} own "
          f"pronunciations.\nThey are used from now on. To go back, delete {calibration.VOICE}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--wav", help="write the code for this 16-bit WAV file and exit")
    p.add_argument("--rules", action="store_true", help="show everything you can say, and exit")
    p.add_argument("--calibrate", action="store_true", help="read lines aloud, so that it learns how you say the words")
    p.add_argument("--speed", action="store_true", help="time this computer, and exit")
    p.add_argument("--stream", choices=macos_runtime.STREAMS, default="word",
                   help="how much is typed at a time (Option+Tab switches while it runs)")
    p.add_argument("--update", action="store_true", help="pull the latest code from GitHub first")
    p.add_argument("--match", choices=("closest", "exact"), default="closest",
                   help="write the closest word when it is clear which one that is, or only what matches exactly")
    p.add_argument("--dtype", choices=("float32", "float16"), default="float32", help="float16 is for a GPU")
    p.add_argument("--device", help="cpu, mps or cuda (default: the GPU if there is one)")
    args = p.parse_args(argv)
    if args.update:
        pull_then_restart(argv)
    if args.rules:
        print(f"opened {rules_page.show()}")
        return
    if not (args.wav or args.speed) and sys.platform != "darwin":
        p.error("live dictation needs a Mac; use --wav to try a recording")

    import torch
    torch.set_num_threads(hardware.cool_threads())
    print("loading (the first run downloads 1.3 GB)...", file=sys.stderr)
    if args.speed:
        return speed(args.device)
    frontend = CTCFrontend.from_pretrained(dtype=args.dtype, device=args.device)
    if args.calibrate:
        frontend.tune()
        return calibrate(frontend, Dictation(frontend.vocab))
    own = calibration.load()
    if own:
        print(f"using your voice: {own} own pronunciations", file=sys.stderr)
    dictation = (Closest if args.match == "closest" else Dictation)(frontend.vocab)
    if args.wav:
        results = (dictation.feed(frontend.push(audio.read_wav(args.wav)))
                   + dictation.feed(frontend.flush()) + dictation.flush())
        print(render(PIECES.index(piece) for piece, _ in results).rstrip())
        for problem, times in Counter(error for _, error in results if error).items():
            print(f"refused {times}x: {problem}", file=sys.stderr)
        return
    took, every = frontend.tune(), frontend.hop / RATE
    print(f"one read takes {took:.2f} s, so it reads every {every:.2f} s"
          + ("" if took < every else ". That is too slow: the typing will fall behind"), file=sys.stderr)
    macos_runtime.run(frontend, dictation, args.stream)


if __name__ == "__main__":
    main()
