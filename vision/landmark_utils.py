"""
landmark_utils.py
-----------------
Utility functions for processing MediaPipe hand landmarks.
"""


def normalize(hand):
    """
    Translate landmarks to wrist-relative coordinates.

    Why:
        Translation invariance — the classifier learns hand *shape*
        rather than where the hand sits in the frame.

    Parameters
    ----------
    hand : list[NormalizedLandmark]  — 21 landmarks from MediaPipe

    Returns
    -------
    list[float]  — 63 floats  (21 landmarks × 3 axes)
    """
    wrist = hand[0]
    features = []

    for lm in hand:
        features.extend([
            lm.x - wrist.x,
            lm.y - wrist.y,
            lm.z - wrist.z,
        ])

    return features


def fingertip(hand, finger_index: int):
    """
    Return (x, y) for a fingertip landmark (normalized 0-1).

    Fingertip landmark indices:
        4  = thumb
        8  = index
        12 = middle
        16 = ring
        20 = pinky
    """
    lm = hand[finger_index]
    return lm.x, lm.y


def pinch_distance(hand):
    """
    Euclidean distance between thumb tip (4) and index tip (8).
    Useful as a click/pinch trigger threshold.
    """
    tx, ty = fingertip(hand, 4)
    ix, iy = fingertip(hand, 8)
    return ((tx - ix) ** 2 + (ty - iy) ** 2) ** 0.5
