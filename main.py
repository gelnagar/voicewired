"""Say Python, get exactly that Python. No language model is involved.

    python main.py                    live on a Mac: Option+Space starts and stops
    python main.py --wav clip.wav     write the code for a recording, on any machine
"""
import argparse
import sys
from collections import Counter

import numpy as np

from voicewired import audio, hardware, macos_runtime
from voicewired.compiler import Dictation
from voicewired.ctc_frontend import CTCFrontend
from voicewired.grammar_source import PIECES, render


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wav", help="write the code for this 16-bit WAV file and exit")
    p.add_argument("--dtype", choices=("float32", "float16"), default="float32", help="float16 is for a GPU")
    p.add_argument("--device", help="cpu, mps or cuda (default: the GPU if there is one)")
    args = p.parse_args(argv)
    if not args.wav and sys.platform != "darwin":
        p.error("live dictation needs a Mac; use --wav to try a recording")

    import torch
    torch.set_num_threads(hardware.profile(hardware.detect()).threads)      # half the fast cores: stay cool
    print("loading (the first run downloads 1.3 GB)...", file=sys.stderr)
    frontend = CTCFrontend.from_pretrained(dtype=args.dtype, device=args.device)
    dictation = Dictation(frontend.vocab)
    if args.wav:
        samples = audio.read_wav(args.wav).astype(np.float32) / 32768
        results = dictation.feed(frontend.push(samples)) + dictation.feed(frontend.flush()) + dictation.flush()
        print(render(PIECES.index(piece) for piece, _ in results).rstrip())
        for problem, times in Counter(error for _, error in results if error).items():
            print(f"refused {times}x: {problem}", file=sys.stderr)
        return
    frontend.push(np.zeros(frontend.window, np.float32))    # the first run of the model is slow: do it now
    macos_runtime.run(frontend, dictation)


if __name__ == "__main__":
    main()
