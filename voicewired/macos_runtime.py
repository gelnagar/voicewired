"""The Mac end of the dictation engine: microphone in, keystrokes out.

Option+Space turns dictation on and off. While it is on, sound goes through
`CTCFrontend` and `Dictation`, and each piece of code is typed at the cursor as
soon as it is certain. The microphone is closed while dictation is off.

sounddevice, pynput and Quartz are imported only when used, so this file can be
imported (and `Session` tested) on a machine that has none of them.
"""
import queue
import sys

import numpy as np

from .ctc_frontend import CHUNK, RATE

SPACE, RETURN, DELETE = 49, 36, 51             # Mac key codes


class Session:
    """What happens to sound, without any hardware: used live and by the tests."""

    def __init__(self, frontend, dictation, type_text, show=lambda line: None):
        self.frontend, self.dictation = frontend, dictation
        self.type_text, self.show = type_text, show
        self.on, self.last = False, ""

    def start(self):
        self.frontend.reset()
        self.dictation.reset()
        self.on, self.last = True, ""
        self.show(self.line())

    def hear(self, samples):
        self._write(self.dictation.feed(self.frontend.push(samples)))

    def stop(self):
        self._write(self.dictation.feed(self.frontend.flush()) + self.dictation.flush())
        self.on = False
        self.show(self.line())

    def _write(self, results):
        problem = ""
        for piece, error in results:
            if piece:
                self.type_text(piece)
                self.last = piece
            problem = error or problem
        self.show(self.line(problem))

    def line(self, problem=""):
        """[STATE | STACK_DEPTH | LAST_EMITTED], and what was refused, if anything."""
        state, depth = self.dictation.status if self.on else ("OFF", 0)
        return f"[{state} | {depth} | {self.last!r}]" + (f"  {problem}" if problem else "")


def show_status(line):
    print(f"\r\x1b[K{line}", end="", file=sys.stderr, flush=True)


# ---- the Mac parts ----------------------------------------------------------------
def type_at_cursor(text):
    """Send text to the active window as key events, whatever keys are being held."""
    import Quartz

    def press(code, characters=None):
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(None, code, down)
            Quartz.CGEventSetFlags(event, 0)            # Option may still be down from the hotkey
            if characters:
                Quartz.CGEventKeyboardSetUnicodeString(event, len(characters), characters)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    plain = ""
    for c in text + "\0":
        if c in "\n\b\0":
            if plain:
                press(0, plain)
            plain = ""
            if c != "\0":
                press(RETURN if c == "\n" else DELETE)
        else:
            plain += c


def swallow_hotkey(event_type, event):
    """Keep Option+Space from typing a special space into the active window."""
    import Quartz
    held = Quartz.CGEventGetFlags(event)
    others = Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskControl | Quartz.kCGEventFlagMaskShift
    if (event_type in (Quartz.kCGEventKeyDown, Quartz.kCGEventKeyUp)
            and Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode) == SPACE
            and held & Quartz.kCGEventFlagMaskAlternate and not held & others):
        return None
    return event


def run(frontend, dictation):
    """Listen for Option+Space until Ctrl-C."""
    if sys.platform != "darwin":
        raise RuntimeError("live dictation needs a Mac. To try a recording here: python main.py --wav clip.wav")
    import sounddevice
    from pynput import keyboard

    events = queue.Queue()                             # microphone chunks and "toggle", in order
    microphone = lambda: sounddevice.InputStream(
        samplerate=RATE, channels=1, dtype="float32", blocksize=CHUNK,
        callback=lambda data, *_: events.put(data[:, 0].copy()))
    session = Session(frontend, dictation, type_at_cursor, show_status)
    hotkey = keyboard.GlobalHotKeys({"<alt>+<space>": lambda: events.put("toggle")},
                                    darwin_intercept=swallow_hotkey)
    hotkey.start()
    session.show("Option+Space starts and stops dictation. Ctrl-C quits.")
    stream = None
    try:
        while True:
            sound, toggle = _next(events)
            if len(sound) and session.on:
                session.hear(sound)
            if toggle and stream is None:
                session.start()
                stream = microphone()
                stream.start()
            elif toggle:
                stream.stop()                          # the chunks it still delivers are queued by now
                stream.close()
                stream = None
                session.hear(_waiting(events))
                session.stop()
    except KeyboardInterrupt:
        print(file=sys.stderr)
    finally:
        hotkey.stop()
        if stream is not None:
            stream.close()


def _next(events):
    """Wait for something, then take all the sound that is waiting: -> (samples, toggled)."""
    first = events.get()
    chunks = [] if isinstance(first, str) else [first]
    toggle = isinstance(first, str)
    while not toggle and not events.empty():
        item = events.get_nowait()
        if isinstance(item, str):
            toggle = True
        else:
            chunks.append(item)
    return np.concatenate([np.zeros(0, np.float32), *chunks]), toggle


def _waiting(events):
    """The sound still in the queue. A toggle in there (a double press) is dropped."""
    chunks = [np.zeros(0, np.float32)]
    while not events.empty():
        item = events.get_nowait()
        if not isinstance(item, str):
            chunks.append(item)
    return np.concatenate(chunks)
