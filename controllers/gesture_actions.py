"""
gesture_actions.py
------------------
System-level actions triggered in GESTURE_MODE.

Gesture → Action mapping
-------------------------
0  thumb_up    → volume up
1  palm_open   → play / pause
2  v_sign      → screenshot
3  fist        → (mode toggle — handled in main.py)

Platform notes:
    macOS   : osascript / screencapture
    Windows : pycaw / win32api
    Linux   : pactl / xdg
"""

import platform
import subprocess
import os
import time

_OS = platform.system()   # 'Darwin', 'Windows', 'Linux'


class GestureActions:

    def volume_up(self, step: int = 10):
        """Raise system volume by `step` percent."""
        print(f"[Action] volume_up +{step}")
        if _OS == "Darwin":
            _run(f"osascript -e 'set volume output volume "
                 f"(output volume of (get volume settings) + {step})'")
        elif _OS == "Linux":
            _run(f"pactl set-sink-volume @DEFAULT_SINK@ +{step}%")
        elif _OS == "Windows":
            # requires pycaw  (pip install pycaw)
            try:
                from ctypes import cast, POINTER
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(
                    IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                volume = cast(interface, POINTER(IAudioEndpointVolume))
                current = volume.GetMasterVolumeLevelScalar()
                volume.SetMasterVolumeLevelScalar(
                    min(1.0, current + step / 100), None)
            except ImportError:
                print("[Action] pycaw not installed — volume_up skipped")

    def volume_down(self, step: int = 10):
        print(f"[Action] volume_down -{step}")
        if _OS == "Darwin":
            _run(f"osascript -e 'set volume output volume "
                 f"(output volume of (get volume settings) - {step})'")
        elif _OS == "Linux":
            _run(f"pactl set-sink-volume @DEFAULT_SINK@ -{step}%")

    def play_pause(self):
        """Simulate media play/pause key."""
        print("[Action] play_pause")
        if _OS == "Darwin":
            _run("osascript -e 'tell application \"Spotify\" to playpause'")
        elif _OS in ("Windows", "Linux"):
            import pyautogui
            pyautogui.press("playpause")

    def screenshot(self):
        """Capture full-screen screenshot with timestamp filename."""
        ts   = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(os.path.expanduser("~"), "Desktop", f"screenshot_{ts}.png")
        print(f"[Action] screenshot → {path}")
        if _OS == "Darwin":
            _run(f"screencapture -x {path}")
        elif _OS == "Linux":
            _run(f"scrot {path}")
        elif _OS == "Windows":
            import pyautogui
            img = pyautogui.screenshot()
            img.save(path)


# ---------------------------------------------------------------------------
def _run(cmd: str):
    subprocess.run(cmd, shell=True, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
