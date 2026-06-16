"""
smoothing.py
------------
Exponential Moving Average (EMA) smoother.

Why use this on top of Kalman?
    Kalman removes measurement noise (random sensor error).
    EMA removes high-frequency jitter caused by micro-tremors
    in the hand — something Kalman's motion model doesn't model.

    Kalman → correct position estimate
    EMA    → stable, jitter-free cursor feel
"""


class ExponentialSmoother:
    """
    Parameters
    ----------
    alpha : float  (0, 1)
        Smoothing factor.
        0.1 → very smooth, laggy
        0.5 → responsive, mild smoothing
        0.25 is a good default for cursor control.
    """

    def __init__(self, alpha: float = 0.25):
        if not (0 < alpha <= 1):
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.x: float = 0.0
        self.y: float = 0.0
        self._initialised = False

    def update(self, new_x: float, new_y: float) -> tuple[float, float]:
        """
        Parameters
        ----------
        new_x, new_y : float  Kalman-filtered coordinates

        Returns
        -------
        (smoothed_x, smoothed_y) : tuple[float, float]
        """
        if not self._initialised:
            # seed with first value to avoid startup drift
            self.x = new_x
            self.y = new_y
            self._initialised = True
        else:
            self.x = self.alpha * new_x + (1 - self.alpha) * self.x
            self.y = self.alpha * new_y + (1 - self.alpha) * self.y

        return self.x, self.y

    def reset(self):
        self._initialised = False
