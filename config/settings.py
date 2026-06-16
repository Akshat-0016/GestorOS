class Settings:
    # Camera
    CAMERA_INDEX  = 0
    FRAME_WIDTH   = 640
    FRAME_HEIGHT  = 480

    # Smoothing
    EMA_ALPHA     = 0.25      # lower = smoother but more lag

    # Mouse
    MOUSE_MARGIN  = 80        # px to crop from frame edge before mapping

    # Gesture timing
    GESTURE_COOLDOWN_MS = 1200  # ms between accepted gestures

    # Model
    MODEL_PATH    = "models/gesture_model.pth"
    LANDMARK_PATH = "assets/hand_landmarker.task"

    # Data
    GESTURES_CSV  = "data/gestures.csv"
