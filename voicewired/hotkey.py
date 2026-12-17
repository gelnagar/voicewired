"""Hotkey control, in the style of Wispr Flow.

  hold the key        record while it is down, write code when you let go
  double-tap the key  keep recording hands-free; tap once more to finish

HotkeyMachine is the pure logic (tested without a keyboard). run() wires it to
the real keyboard and microphone.
"""
import queue
import sys
import time

import numpy as np

from . import audio

TAP = 0.3          # a press shorter than this is a tap, not a hold
DOUBLE_GAP = 0.4   # the second tap must begin within this long after the first


class HotkeyMachine:
    """Feed it key downs, key ups and clock ticks; it answers 'start', 'send', 'cancel' or None."""

    def __init__(self, tap=TAP, double_gap=DOUBLE_GAP):
        self.tap, self.double_gap = tap, double_gap
        self.state, self.since, self.pressed = "idle", 0.0, False

    def down(self, t):
        if self.pressed:                 # keyboard auto-repeat
            return None
        self.pressed = True
        if self.state == "idle":
            self.state, self.since = "holding", t
            return "start"
        if self.state == "tapped":       # second tap: lock on
            self.state = "locked"
            return None
        if self.state == "locked":       # tap again to finish
            self.state = "finishing"
            return "send"
        return None

    def up(self, t):
        self.pressed = False
        if self.state == "holding":
            if t - self.since < self.tap:
                self.state, self.since = "tapped", t
                return None
            self.state = "idle"
            return "send"
        if self.state == "finishing":
            self.state = "idle"
        return None

    def tick(self, t):
        if self.state == "tapped" and t - self.since > self.double_gap:
            self.state = "idle"          # a single stray tap: throw the audio away
            return "cancel"
        return None

    def reset(self):
        self.state, self.pressed = "idle", False


class Recorder:
    """Opens the microphone only while recording, so it is off the rest of the time."""

    def __init__(self):
        self.stream, self.chunks = None, []

    def start(self):
        import sounddevice as sd
        self.chunks = []
        self.stream = sd.InputStream(samplerate=audio.RATE, channels=1, dtype="int16",
                                     callback=lambda data, *_: self.chunks.append(data[:, 0].copy()))
        self.stream.start()

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype=np.int16)


def loop(next_event, machine, recorder, handle, max_seconds=60, min_seconds=0.4,
         clock=time.monotonic, say=lambda text: print(text, file=sys.stderr)):
    """next_event() returns ('down'|'up', time), None when nothing happened, or 'quit'."""
    started = None
    while True:
        event = next_event()
        if event == "quit":
            break
        now = clock()
        action = getattr(machine, event[0])(event[1]) if event else machine.tick(now)
        if started is not None and action is None and now - started > max_seconds:
            action = "send"              # safety stop for a forgotten hands-free session
            machine.reset()
        if action == "start":
            recorder.start()
            started = now
            say("● recording")
        elif action == "cancel":
            recorder.stop()
            started = None
        elif action == "send":
            samples, started = recorder.stop(), None
            if len(samples) / audio.RATE >= min_seconds:
                say(f"[{len(samples) / audio.RATE:.1f} s heard, writing...]")
                handle(samples)


def paste_at_cursor():
    """Press the paste shortcut in whatever app has the cursor."""
    from pynput.keyboard import Controller, Key
    kb = Controller()
    mod = Key.cmd if sys.platform == "darwin" else Key.ctrl
    with kb.pressed(mod):
        kb.press("v")
        kb.release("v")


def run(key_name, handle, max_seconds=60):
    """Listen for the hotkey system-wide until Ctrl-C."""
    try:
        from pynput import keyboard
    except ImportError:
        raise RuntimeError("the hotkey library is missing. Run: pip install pynput") from None
    except Exception as e:               # pynput raises its own errors with no desktop session
        raise RuntimeError("hotkeys need a desktop session; use --auto instead "
                           f"({str(e).splitlines()[0]})") from None
    target = getattr(keyboard.Key, key_name, None)
    if target is None:
        if len(key_name) != 1:
            raise ValueError(f"unknown hotkey {key_name!r}; use a name like alt_r, ctrl_r, "
                             "f8, or a single character")
        target = keyboard.KeyCode.from_char(key_name)
    events = queue.Queue()
    listener = keyboard.Listener(
        on_press=lambda k: events.put(("down", time.monotonic())) if k == target else None,
        on_release=lambda k: events.put(("up", time.monotonic())) if k == target else None)
    listener.start()

    def next_event():
        try:
            return events.get(timeout=0.05)
        except queue.Empty:
            return None

    def handle_and_drain(samples):
        handle(samples)
        while not events.empty():        # ignore key presses made while the model was busy
            events.get_nowait()
        machine.reset()

    machine = HotkeyMachine()
    try:
        loop(next_event, machine, Recorder(), handle_and_drain, max_seconds)
    finally:
        listener.stop()
