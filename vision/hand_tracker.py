import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from config.settings import Settings


class HandTracker:
    """
    Wraps MediaPipe HandLandmarker.
    Returns a list of 21 NormalizedLandmark objects, or None.
    """

    def __init__(self):
        cfg = Settings()

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=cfg.LANDMARK_PATH
            ),
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame):
        """
        Parameters
        ----------
        rgb_frame : np.ndarray  (H, W, 3) uint8 RGB

        Returns
        -------
        list[NormalizedLandmark] | None
        """
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        result = self.detector.detect(mp_image)

        if result.hand_landmarks:
            return result.hand_landmarks[0]   # first hand only

        return None
