"""
mode_manager.py
---------------
Manages switching between MOUSE_MODE and GESTURE_MODE.

This separation is what prevents accidental system actions while moving
the cursor — the core UX insight of the dual-mode design.

MOUSE_MODE
----------
    Cursor moves with index fingertip.
    click  → thumb up
    scroll → pinch gesture

GESTURE_MODE
------------
    Cursor is locked (no movement).
    thumb_up  → volume up
    palm_open → play/pause
    v_sign    → screenshot

Toggle trigger: fist (gesture ID 3) in either mode.
"""

from enum import Enum, auto


class Mode(Enum):
    MOUSE   = auto()
    GESTURE = auto()


class ModeManager:

    def __init__(self, default: Mode = Mode.MOUSE):
        self.current = default

    def toggle(self):
        if self.current == Mode.MOUSE:
            self.current = Mode.GESTURE
        else:
            self.current = Mode.MOUSE

    def set(self, mode: Mode):
        self.current = mode

    def is_mouse(self) -> bool:
        return self.current == Mode.MOUSE

    def is_gesture(self) -> bool:
        return self.current == Mode.GESTURE
