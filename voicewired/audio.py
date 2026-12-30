"""Read a recording: 16 kHz mono float32, the same as the microphone gives."""
import wave

import numpy as np

from .ctc_frontend import RATE


def read_wav(path):
    """A 16-bit WAV file at any rate, any number of channels -> samples in -1..1."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit WAV files are supported")
        rate, channels = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, channels).mean(axis=1) / 32768
    if rate != RATE and len(x):
        x = np.interp(np.arange(0, len(x), rate / RATE), np.arange(len(x)), x)
    return x.astype(np.float32)
