"""Say Python, get exactly that Python. No language model is involved.

    python main.py                    live on a Mac: Option+Space starts and stops
    python main.py --update           the same, but pull the latest code from GitHub first
    python main.py --rules            everything you can say, as a page in your browser
    python main.py --wav clip.wav     write the code for a recording, on any machine
"""
import argparse
import os
import subprocess
import sys
from collections import Counter

import numpy as np

from voicewired import audio, hardware, macos_runtime, rules_page, update
from voicewired.compiler import Dictation
from voicewired.ctc_frontend import CTCFrontend
from voicewired.grammar_source import PIECES, render


def pull_then_restart(argv):
    """Pull; if new code arrived, start again so that the new code is what runs."""
    try:
        changed = update.update(log=lambda line: print(line, file=sys.stderr))
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        print(f"could not update, carrying on with the current code ({e})", file=sys.stderr)
        return
    if changed:
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *(a for a in argv if a != "--update")])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--wav", help="write the code for this 16-bit WAV file and exit")
    p.add_argument("--rules", action="store_true", help="show everything you can say, and exit")
    p.add_argument("--stream", choices=macos_runtime.STREAMS, default="word",
                   help="how much is typed at a time (Option+Tab switches while it runs)")
    p.add_argument("--update", action="store_true", help="pull the latest code from GitHub first")
    p.add_argument("--dtype", choices=("float32", "float16"), default="float32", help="float16 is for a GPU")
    p.add_argument("--device", help="cpu, mps or cuda (default: the GPU if there is one)")
    args = p.parse_args(argv)
    if args.update:
        pull_then_restart(argv)
    if args.rules:
        print(f"opened {rules_page.show()}")
        return
    if not args.wav and sys.platform != "darwin":
        p.error("live dictation needs a Mac; use --wav to try a recording")

    import torch
    torch.set_num_threads(hardware.cool_threads())
    print("loading (the first run downloads 1.3 GB)...", file=sys.stderr)
    frontend = CTCFrontend.from_pretrained(dtype=args.dtype, device=args.device)
    dictation = Dictation(frontend.vocab)
    if args.wav:
        results = (dictation.feed(frontend.push(audio.read_wav(args.wav)))
                   + dictation.feed(frontend.flush()) + dictation.flush())
        print(render(PIECES.index(piece) for piece, _ in results).rstrip())
        for problem, times in Counter(error for _, error in results if error).items():
            print(f"refused {times}x: {problem}", file=sys.stderr)
        return
    frontend.push(np.zeros(frontend.window, np.float32))    # the first run of the model is slow: do it now
    macos_runtime.run(frontend, dictation, args.stream)


if __name__ == "__main__":
    main()
