"""
kalman_filter.py
----------------
OpenCV Kalman filter tracking 2D cursor position + velocity.

State vector  : [x, y, vx, vy]
Measurement   : [x, y]

Why Kalman here:
    Webcam hand landmarks contain measurement noise.
    Kalman estimates the *true* position using a motion model
    (constant-velocity) combined with new observations — it weighs
    trust in the model vs trust in the sensor automatically.
"""

import cv2
import numpy as np


class CursorKalman:

    def __init__(self, process_noise: float = 0.03,
                 measurement_noise: float = 0.1):
        # 4 state variables, 2 measured
        self.kf = cv2.KalmanFilter(4, 2)

        # H  —  measurement matrix  (extract x, y from state)
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0],
             [0, 1, 0, 0]],
            dtype=np.float32
        )

        # F  —  state transition  (constant-velocity model)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]],
            dtype=np.float32
        )

        # Q  —  process noise covariance
        self.kf.processNoiseCov = (
            np.eye(4, dtype=np.float32) * process_noise
        )

        # R  —  measurement noise covariance
        self.kf.measurementNoiseCov = (
            np.eye(2, dtype=np.float32) * measurement_noise
        )

    def update(self, x: float, y: float) -> tuple[float, float]:
        """
        Feed a new (x, y) measurement and return the filtered position.

        Parameters
        ----------
        x, y : float  raw pixel coordinates

        Returns
        -------
        (filtered_x, filtered_y) : tuple[float, float]
        """
        measurement = np.array(
            [[np.float32(x)],
             [np.float32(y)]]
        )
        self.kf.correct(measurement)
        prediction = self.kf.predict()

        return float(prediction[0][0]), float(prediction[1][0])
