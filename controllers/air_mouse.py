"""
air_mouse.py
------------
Maps filtered hand coordinates → actual system cursor actions.

Uses pyautogui for cross-platform mouse control.
"""

import pyautogui
import screeninfo

pyautogui.FAILSAFE = False   # disable corner-of-screen abort
pyautogui.PAUSE    = 0       # no inter-call sleep (we manage timing)


class AirMouse:
    """
    Parameters
    ----------
    frame_w, frame_h : int
        Camera resolution.
    margin : int
        Pixel margin cropped from frame edges before mapping,
        so the cursor can reach screen corners without forcing
        the hand to the extreme edge of frame.
    """

    def __init__(self, frame_w: int = 640, frame_h: int = 480,
                 margin: int = 80):
        self.frame_w  = frame_w
        self.frame_h  = frame_h
        self.margin   = margin

        screen = screeninfo.get_monitors()[0]
        self.screen_w = screen.width
        self.screen_h = screen.height

    # ------------------------------------------------------------------

    def move(self, x: float, y: float):
        """
        Map filtered frame coordinates to screen coordinates and move cursor.

        Parameters
        ----------
        x, y : float  pixel coords within camera frame
        """
        m = self.margin
        # clamp to active region
        cx = max(m, min(x, self.frame_w - m))
        cy = max(m, min(y, self.frame_h - m))

        # linear map from [margin, frame-margin] → [0, screen]
        sx = int((cx - m) / (self.frame_w  - 2 * m) * self.screen_w)
        sy = int((cy - m) / (self.frame_h  - 2 * m) * self.screen_h)

        pyautogui.moveTo(sx, sy)

    def click(self):
        """Single left click at current cursor position."""
        pyautogui.click()

    def right_click(self):
        pyautogui.rightClick()

    def double_click(self):
        pyautogui.doubleClick()

    def scroll(self, direction: int = 1, amount: int = 3):
        """
        Parameters
        ----------
        direction : int   +1 = scroll up, -1 = scroll down
        amount    : int   number of scroll units
        """
        pyautogui.scroll(direction * amount)
