"""
gesture_classifier.py
---------------------
Loads a trained PyTorch model to classify hand gestures.

Gesture ID map
--------------
0  thumb_up
1  palm_open
2  v_sign
3  fist          ← mode toggle trigger
4  pinch_up      ← scroll up
5  pinch_down    ← scroll down (index finger curled, thumb out)
-1 unknown
"""

import os
import numpy as np
from config.settings import Settings

LABEL_MAP = {
    0:  "thumb_up",
    1:  "palm_open",
    2:  "v_sign",
    3:  "fist",
    4:  "pinch_up",
    5:  "pinch_down",
    -1: "unknown",
}


class GestureClassifier:

    def __init__(self):
        self._model = None
        self._load_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, features: list) -> int:
        """
        Parameters
        ----------
        features : list[float]  63-dim vector from landmark_utils.normalize()

        Returns
        -------
        int  gesture ID  (see LABEL_MAP above)
        """
        if self._model is not None:
            return self._predict_nn(features)
        return self._predict_rules(features)

    def label(self, gesture_id: int) -> str:
        return LABEL_MAP.get(gesture_id, "unknown")

    # ------------------------------------------------------------------
    # Neural-network path
    # ------------------------------------------------------------------

    def _load_model(self):
        cfg = Settings()
        if not os.path.exists(cfg.MODEL_PATH):
            print(f"[GestureClassifier] No model at {cfg.MODEL_PATH}. "
                  "Using rule-based fallback.")
            return

        try:
            import torch
            from models.gesture_net import GestureNet

            self._model = GestureNet(input_dim=63, num_classes=6)
            self._model.load_state_dict(
                torch.load(cfg.MODEL_PATH, map_location="cpu")
            )
            self._model.eval()
            print("[GestureClassifier] Model loaded from", cfg.MODEL_PATH)

        except Exception as e:
            print(f"[GestureClassifier] Load failed ({e}). "
                  "Using rule-based fallback.")

    def _predict_nn(self, features: list) -> int:
        import torch
        x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = self._model(x)
            return int(torch.argmax(logits, dim=1).item())

    # ------------------------------------------------------------------
    # Rule-based fallback  (good enough for a demo without trained weights)
    # ------------------------------------------------------------------

    def _predict_rules(self, features: list) -> int:
        """
        Heuristic classifier based on landmark geometry.
        Interprets the 63-dim wrist-relative feature vector.

        Landmark layout (every 3 floats = one landmark dx,dy,dz):
            index 0  = wrist (always 0,0,0 after normalization)
            index 4  = thumb tip
            index 8  = index tip
            index 12 = middle tip
            index 16 = ring tip
            index 20 = pinky tip
        """
        def tip(landmark_idx):
            base = landmark_idx * 3
            return features[base], features[base + 1]

        def mcp(landmark_idx):
            """Return MCP (knuckle) for comparison."""
            base = landmark_idx * 3
            return features[base], features[base + 1]

        # Fingertips
        thumb_tx, thumb_ty   = tip(4)
        index_tx, index_ty   = tip(8)
        middle_tx, middle_ty = tip(12)
        ring_tx,  ring_ty    = tip(16)
        pinky_tx, pinky_ty   = tip(20)

        # MCP knuckles (landmark 5, 9, 13, 17)
        _, index_my  = mcp(5)
        _, middle_my = mcp(9)
        _, ring_my   = mcp(13)
        _, pinky_my  = mcp(17)

        # "Finger extended" = tip y is ABOVE (smaller) its knuckle y
        index_up  = index_ty  < index_my
        middle_up = middle_ty < middle_my
        ring_up   = ring_ty   < ring_my
        pinky_up  = pinky_ty  < pinky_my

        # Thumb extended = tip x is to the side of the hand
        thumb_out = abs(thumb_tx) > 0.12

        extended = [index_up, middle_up, ring_up, pinky_up]
        n_up = sum(extended)

        # --- Rules ---
        if thumb_out and not any(extended):
            return 0   # thumb_up

        if n_up == 4:
            return 1   # palm_open

        if index_up and middle_up and not ring_up and not pinky_up:
            return 2   # v_sign

        if n_up == 0 and not thumb_out:
            return 3   # fist

        # Pinch: thumb and index close together
        pinch_dist = ((thumb_tx - index_tx)**2 + (thumb_ty - index_ty)**2)**0.5
        if pinch_dist < 0.06:
            if index_ty < 0:   # hand moved up relative to wrist
                return 4       # pinch_up (scroll up)
            else:
                return 5       # pinch_down (scroll down)

        return -1   # unknown
