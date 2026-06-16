"""
collect_data.py
---------------
CLI tool for recording labelled gesture samples to data/gestures.csv.

Usage
-----
    python collect_data.py --gesture thumb_up --samples 200

Controls
--------
    SPACE  : start / stop recording
    Q      : quit and save CSV
"""

import argparse
import csv
import os
import cv2
import mediapipe as mp

from vision.hand_tracker import HandTracker
from vision.landmark_utils import normalize

GESTURES = ["thumb_up", "palm_open", "v_sign", "fist", "pinch_up", "pinch_down"]
OUTPUT   = "data/gestures.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gesture", choices=GESTURES, required=True)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()

    gesture_id = GESTURES.index(args.gesture)

    tracker = HandTracker()
    cap     = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    records   = []
    recording = False
    collected = 0

    print(f"\nCollecting [{args.gesture}] — target {args.samples} samples")
    print("SPACE = start/stop   Q = quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        landmarks = tracker.detect(rgb)
        status    = "RECORDING" if recording else "PAUSED"
        colour    = (0, 0, 255) if recording else (128, 128, 128)

        cv2.putText(frame, f"{status} | {args.gesture} | {collected}/{args.samples}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

        if landmarks and recording:
            features = normalize(landmarks)
            records.append([gesture_id] + features)
            collected += 1

            if collected >= args.samples:
                print(f"Target reached: {collected} samples collected.")
                break

        cv2.imshow("Data Collection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            recording = not recording
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Append to CSV
    os.makedirs("data", exist_ok=True)
    file_exists = os.path.isfile(OUTPUT)

    with open(OUTPUT, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ["label"] + [f"f{i}" for i in range(63)]
            writer.writerow(header)
        writer.writerows(records)

    print(f"Saved {len(records)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
