"""The voice gate: a hand-wired neural network that decides, from loudness
alone, when you started and stopped talking. No words, no keys, no training.

It runs once per 30 ms frame of microphone audio. Inputs are whole numbers, so
the network is exact (see handwired.py).
"""
from .handwired import Circuit

MAX_COUNT = 10_000   # the host caps the counters here


def gate_reference(level, speaking, loud, quiet, on_db, off_db, start_frames, stop_frames):
    """The same rules in plain Python. The tests check the network against this."""
    loud = loud + 1 if level >= on_db else 0
    quiet = quiet + 1 if level < off_db else 0
    if not speaking and loud >= start_frames:
        speaking = 1
    elif speaking and quiet >= stop_frames:
        speaking = 0
    return speaking, loud, quiet


def build_gate(on_db, off_db, start_frames, stop_frames):
    c = Circuit(["level", "speaking", "loud", "quiet"])
    loud = c.select(c.ge(c.level, on_db), off=0.0, on=c.affine([(c.loud, 1.0)], 1.0))
    quiet = c.select(c.lt(c.level, off_db), off=0.0, on=c.affine([(c.quiet, 1.0)], 1.0))
    start = c.all(c.not_(c.speaking), c.ge(loud, start_frames))
    stop = c.all(c.speaking, c.ge(quiet, stop_frames))
    speaking = c.select(start, off=c.select(stop, off=c.speaking, on=0.0), on=1.0)
    return c, [speaking, loud, quiet]


class VoiceGate:
    """Feeds the network its own outputs back as state, one frame at a time."""

    def __init__(self, on_db, off_db, start_frames=3, stop_frames=30):
        self.circuit, self.outputs = build_gate(on_db, off_db, start_frames, stop_frames)
        self.speaking = self.loud = self.quiet = 0

    def step(self, level):
        """level: loudness of one frame, whole decibels. Returns 'start', 'stop' or None."""
        was = self.speaking
        s, l, q = self.circuit.run(self.outputs, level=level, speaking=self.speaking,
                                   loud=self.loud, quiet=self.quiet)
        self.speaking = int(s)
        self.loud, self.quiet = min(int(l), MAX_COUNT), min(int(q), MAX_COUNT)
        if self.speaking and not was:
            return "start"
        if was and not self.speaking:
            return "stop"
        return None
