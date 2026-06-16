import cv2
import numpy as np
from config.settings import Settings
from vision.hand_tracker import HandTracker
from vision.landmark_utils import normalize
from vision.gesture_classifier import GestureClassifier
from filters.kalman_filter import CursorKalman
from filters.smoothing import ExponentialSmoother
from filters.cooldown import CooldownTimer
from controllers.air_mouse import AirMouse
from controllers.gesture_actions import GestureActions
from controllers.mode_manager import ModeManager, Mode


def main():
    cfg = Settings()

    cap = cv2.VideoCapture(cfg.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_HEIGHT)

    tracker = HandTracker()
    classifier = GestureClassifier()
    kalman = CursorKalman()
    smoother = ExponentialSmoother(alpha=cfg.EMA_ALPHA)
    cooldown = CooldownTimer(cooldown_ms=cfg.GESTURE_COOLDOWN_MS)
    mouse = AirMouse(
        frame_w=cfg.FRAME_WIDTH,
        frame_h=cfg.FRAME_HEIGHT,
        margin=cfg.MOUSE_MARGIN
    )
    actions = GestureActions()
    mode_mgr = ModeManager()

    print("[gestureOS] Starting. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        landmarks = tracker.detect(rgb)

        if landmarks:
            features = normalize(landmarks)

            # --- Cursor movement (index fingertip = landmark 8) ---
            raw_x = landmarks[8].x * cfg.FRAME_WIDTH
            raw_y = landmarks[8].y * cfg.FRAME_HEIGHT

            kx, ky = kalman.update(raw_x, raw_y)
            sx, sy = smoother.update(kx, ky)

            if mode_mgr.current == Mode.MOUSE:
                mouse.move(sx, sy)

            # --- Gesture classification ---
            gesture_id = classifier.predict(features)

            # Toggle mode on fist (gesture 3)
            if gesture_id == 3 and cooldown.ready():
                mode_mgr.toggle()
                cooldown.reset()
                print(f"[ModeManager] Switched to {mode_mgr.current.name}")

            elif cooldown.ready():
                if mode_mgr.current == Mode.MOUSE:
                    if gesture_id == 0:          # thumb up
                        mouse.click()
                        cooldown.reset()
                    elif gesture_id == 4:        # pinch
                        mouse.scroll(direction=1)
                        cooldown.reset()
                    elif gesture_id == 5:        # pinch down
                        mouse.scroll(direction=-1)
                        cooldown.reset()

                elif mode_mgr.current == Mode.GESTURE:
                    if gesture_id == 0:          # thumb up → volume up
                        actions.volume_up()
                        cooldown.reset()
                    elif gesture_id == 1:        # palm → play/pause
                        actions.play_pause()
                        cooldown.reset()
                    elif gesture_id == 2:        # v-sign → screenshot
                        actions.screenshot()
                        cooldown.reset()

            # --- HUD overlay ---
            mode_label = f"Mode: {mode_mgr.current.name}"
            gesture_label = f"Gesture: {classifier.label(gesture_id)}"
            cv2.putText(frame, mode_label,   (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, gesture_label, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

            # Draw index fingertip dot
            ix = int(landmarks[8].x * cfg.FRAME_WIDTH)
            iy = int(landmarks[8].y * cfg.FRAME_HEIGHT)
            cv2.circle(frame, (ix, iy), 8, (0, 255, 0), -1)

        else:
            cv2.putText(frame, "No hand detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("gestureOS", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
