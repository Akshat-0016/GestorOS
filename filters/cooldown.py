"""
cooldown.py
-----------
Prevents gesture actions from firing repeatedly during a held gesture.
"""

import time


class CooldownTimer:
    """
    Parameters
    ----------
    cooldown_ms : int
        Minimum milliseconds between accepted gesture events.
    """

    def __init__(self, cooldown_ms: int = 600):
        self.cooldown_ms = cooldown_ms
        self._last_trigger = 0.0

    def ready(self) -> bool:
        """Return True if enough time has passed since last trigger."""
        return (time.time() - self._last_trigger) * 1000 >= self.cooldown_ms

    def reset(self):
        """Call immediately after an action fires."""
        self._last_trigger = time.time()
