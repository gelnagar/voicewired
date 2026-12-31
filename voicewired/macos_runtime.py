"""The Mac end of the dictation engine: microphone in, keystrokes out.

Option+Space turns dictation on and off. While it is on, sound goes through
`CTCFrontend` and `Dictation`, and the code is typed at the cursor: a character,
a word or a line at a time. Option+Tab switches between these. The microphone is closed while dictation is off.

sounddevice, pynput and Quartz are imported only when used, so this file can be
imported (and `Session` tested) on a machine that has none of them.
"""
import queue
import shutil
import sys
import threading
import time

import numpy as np

from .ctc_frontend import CHUNK, RATE
from .grammar_source import LEFT, RIGHT, typed

SPACE, TAB = 49, 48                            # Mac key codes
KEYS = {"\n": 36, "\b": 51, LEFT: 123, RIGHT: 124}
STREAMS = ("character", "word", "line")
CHARACTER_SECONDS = 0.012                      # between characters, so that they are seen one by one
EVENT_CHARACTERS = 20                          # a Mac cuts off a key event that carries more text than this


class Typist:
    """Passes code on to `type_text` a character, a word or a line at a time.

    A word is typed as soon as it is certain, and "done" may still go back to move a bracket.
    A line is typed when it is complete, so nothing in it changes afterwards.
    Indentation always waits for the first word of its line. So "dedent" deletes nothing in the
    editor, and stopping leaves the cursor at the left edge, where the next dictation begins.
    """

    def __init__(self, type_text, stream="word"):
        self.type_text, self.stream = type_text, stream
        self.reset()

    def reset(self):
        self.held, self.begun = "", False      # begun: code of this line has been typed already

    def write(self, piece):
        if not self.begun:
            piece, self.held = typed(self.held + piece), ""
        line, newline, rest = piece.rpartition("\n")
        if newline:
            self._type(line + newline)
            self.held, self.begun = rest, False
        elif self.begun or (self.stream != "line" and piece.strip()):
            self._type(piece)
            self.begun = True
        else:
            self.held = piece

    def flush(self):
        """Type the code that is being held."""
        if self.held.strip():
            self._type(self.held)
            self.held, self.begun = "", True

    def switch(self):
        self.flush()
        self.stream = STREAMS[(STREAMS.index(self.stream) + 1) % len(STREAMS)]

    def _type(self, text):
        for keys in text if self.stream == "character" else [text]:
            self.type_text(keys)


class Session:
    """What happens to sound, without any hardware: used live and by the tests."""

    def __init__(self, frontend, dictation, type_text, show=lambda line: None, stream="word"):
        self.frontend, self.dictation = frontend, dictation
        self.typist, self.show = Typist(type_text, stream), show
        self.on, self.last, self.problem = False, "", ""

    def start(self):
        self.frontend.reset()
        self.dictation.reset()
        self.typist.reset()
        self.on, self.last, self.problem = True, "", ""
        self.show(self.line())

    def hear(self, samples):
        self._write(self.dictation.feed(self.frontend.push(samples)))

    def stop(self):
        self._write(self.dictation.feed(self.frontend.flush()) + self.dictation.flush())
        if self.dictation.status[0] != "STATE_STATEMENT":
            self.typist.write("\n")            # unfinished: keep the next dictation off this line
        self.typist.flush()
        self.on = False
        self.show(self.line())

    def switch_stream(self):
        self.typist.switch()
        self.show(self.line() + f"  typing by {self.typist.stream}")

    def _write(self, results):
        if not results:
            return                             # what was refused stays in view until something else happens
        self.problem = ""
        for piece, error in results:
            if piece:
                self.typist.write(piece)
                if LEFT not in piece:          # moving a bracket is not worth showing
                    self.last = piece
            self.problem = error or self.problem
        self.show(self.line())

    def line(self):
        """[STATE | STACK_DEPTH | LAST_EMITTED], and what was refused, if anything."""
        state, depth = self.dictation.status if self.on else ("OFF", 0)
        held = self.typist.held
        waiting = f"waiting: {held.strip()}" if held.strip() else f"indented {len(held)}" if held and self.on else ""
        return "  ".join(filter(None, [f"[{state} | {depth} | {self.last!r}]", self.problem, waiting]))


def show_status(line):
    room = shutil.get_terminal_size().columns - 1      # a longer line would leave a copy behind each time
    if len(line) > room:
        line = line[:room // 2] + "…" + line[len(line) - (room - room // 2 - 1):]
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
        if c in KEYS or c == "\0":
            if plain:
                press(0, plain)
            plain = ""
            if c != "\0":
                press(KEYS[c])
        else:
            plain += c
            if len(plain) == EVENT_CHARACTERS:
                press(0, plain)
                plain = ""


class Paced:
    """Types in the background, so that waiting between characters does not hold up the listening."""

    def __init__(self, type_text, seconds=CHARACTER_SECONDS):
        self.waiting, self.type_text, self.seconds = queue.Queue(), type_text, seconds
        threading.Thread(target=self._type, daemon=True).start()

    def __call__(self, text):
        self.waiting.put(text)

    def _type(self):
        while True:
            text = self.waiting.get()
            try:
                self.type_text(text)
                if len(text) == 1 and text not in KEYS:
                    time.sleep(self.seconds)
            except Exception as problem:       # one key that fails must not end the typing
                print(f"\ncould not type {text!r}: {problem}", file=sys.stderr)
            finally:
                self.waiting.task_done()

    def finish(self):
        self.waiting.join()


def swallow_hotkey(event_type, event):
    """Keep Option+Space and Option+Tab out of the active window."""
    import Quartz
    held = Quartz.CGEventGetFlags(event)
    others = Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskControl | Quartz.kCGEventFlagMaskShift
    if (event_type in (Quartz.kCGEventKeyDown, Quartz.kCGEventKeyUp)
            and Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode) in (SPACE, TAB)
            and held & Quartz.kCGEventFlagMaskAlternate and not held & others):
        return None
    return event


def microphone(events):
    """A closed microphone that will put its sound in `events`, 60 ms at a time."""
    import sounddevice
    return sounddevice.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=CHUNK,
                                   callback=lambda data, *_: events.put(data[:, 0].copy()))


def listen_to(reading):
    """Give a `calibration.Reading` the sound of the microphone, until every line is read or Ctrl-C."""
    events = queue.Queue()
    try:
        with microphone(events):
            while not reading.done:
                reading.hear(events.get())
    except KeyboardInterrupt:
        print()


def run(frontend, dictation, stream="word"):
    """Listen for Option+Space and Option+Tab until Ctrl-C."""
    if sys.platform != "darwin":
        raise RuntimeError("live dictation needs a Mac. To try a recording here: python main.py --wav clip.wav")
    from pynput import keyboard

    events = queue.Queue()                             # microphone chunks and hotkeys, in order
    keys = Paced(type_at_cursor)
    session = Session(frontend, dictation, keys, show_status, stream)
    hotkey = keyboard.GlobalHotKeys({"<alt>+<space>": lambda: events.put("toggle"),
                                     "<alt>+<tab>": lambda: events.put("stream")},
                                    darwin_intercept=swallow_hotkey)
    hotkey.start()
    session.show("Option+Space starts and stops. Option+Tab: type by character, word or line "
                 f"(now {stream}). Ctrl-C quits.")
    open_microphone = None
    try:
        while True:
            sound, pressed = _next(events)
            if len(sound) and session.on:
                session.hear(sound)
            if pressed == "stream":
                session.switch_stream()
            elif pressed and open_microphone is None:
                session.start()
                open_microphone = microphone(events)
                open_microphone.start()
            elif pressed:
                open_microphone.stop()                 # the chunks it still delivers are queued by now
                open_microphone.close()
                open_microphone = None
                session.hear(_waiting(events))
                session.stop()
    except KeyboardInterrupt:
        print(file=sys.stderr)
    finally:
        hotkey.stop()
        if open_microphone is not None:
            open_microphone.close()
        keys.finish()


def _next(events):
    """Wait for something, then take all the sound that is waiting: -> (samples, hotkey or "")."""
    chunks, item = [], events.get()
    while not isinstance(item, str):
        chunks.append(item)
        if events.empty():
            item = ""
        else:
            item = events.get_nowait()
    return np.concatenate([np.zeros(0, np.float32), *chunks]), item


def _waiting(events):
    """The sound still in the queue. A hotkey in there (a double press) is dropped."""
    chunks = [np.zeros(0, np.float32)]
    while not events.empty():
        item = events.get_nowait()
        if not isinstance(item, str):
            chunks.append(item)
    return np.concatenate(chunks)
