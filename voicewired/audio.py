"""Audio helpers: frames, loudness, WAV in and out. 16 kHz mono throughout."""
import io
import wave

import numpy as np

RATE = 16_000
FRAME = 480          # 30 ms


def level_db(frame):
    """Loudness of a frame of int16 samples as a whole number of decibels, 0 to 90."""
    x = np.asarray(frame, dtype=np.float64)
    rms = np.sqrt(np.mean(x * x)) if x.size else 0.0
    return int(round(20 * np.log10(rms + 1.0)))


def wav_bytes(samples):
    """int16 samples -> the bytes of a WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
    return buf.getvalue()


def read_wav(path):
    """Read a 16-bit WAV file as int16 samples at 16 kHz mono."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit WAV files are supported")
        rate, channels = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    if rate != RATE:
        n = int(len(x) * RATE / rate)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return np.asarray(x, dtype=np.int16)


def frames(samples):
    for i in range(0, len(samples) - FRAME + 1, FRAME):
        yield samples[i:i + FRAME]
