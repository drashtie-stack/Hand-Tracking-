"""
gestures.py

Simple rule-based gesture recognition built on top of MediaPipe Hands
21-point landmark output. Each function takes the list of landmarks for
a single hand (in MediaPipe's normalized image coordinates) and returns
a boolean or label.

Landmark index reference (MediaPipe Hands):
    0: WRIST
    1-4: THUMB (CMC, MCP, IP, TIP)
    5-8: INDEX (MCP, PIP, DIP, TIP)
    9-12: MIDDLE (MCP, PIP, DIP, TIP)
    13-16: RING (MCP, PIP, DIP, TIP)
    17-20: PINKY (MCP, PIP, DIP, TIP)
"""

import math

# Landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_TIPS = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_PIPS = [INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]


def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def _finger_is_extended(landmarks, tip_idx, pip_idx):
    """A non-thumb finger is 'extended' if its tip is higher (smaller y)
    than its PIP joint, using the wrist as a size-normalizing reference."""
    return landmarks[tip_idx].y < landmarks[pip_idx].y


def _thumb_is_extended(landmarks, handedness_label):
    """Thumb extension is checked on the x-axis since it moves sideways
    rather than up/down. Sign depends on which hand (left/right) it is."""
    tip = landmarks[THUMB_TIP]
    mcp = landmarks[THUMB_MCP]
    if handedness_label == "Right":
        return tip.x < mcp.x
    return tip.x > mcp.x


def get_extended_fingers(landmarks, handedness_label="Right"):
    """Returns a dict of which fingers are extended: thumb, index,
    middle, ring, pinky -> bool."""
    return {
        "thumb": _thumb_is_extended(landmarks, handedness_label),
        "index": _finger_is_extended(landmarks, INDEX_TIP, INDEX_PIP),
        "middle": _finger_is_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP),
        "ring": _finger_is_extended(landmarks, RING_TIP, RING_PIP),
        "pinky": _finger_is_extended(landmarks, PINKY_TIP, PINKY_PIP),
    }


def is_pinch(landmarks, threshold=0.045):
    """Thumb tip close to index tip = pinch gesture."""
    return _dist(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) < threshold


def is_fist(landmarks, handedness_label="Right"):
    fingers = get_extended_fingers(landmarks, handedness_label)
    return not any(fingers.values())


def is_open_palm(landmarks, handedness_label="Right"):
    fingers = get_extended_fingers(landmarks, handedness_label)
    return all(fingers.values())


def is_peace_sign(landmarks, handedness_label="Right"):
    fingers = get_extended_fingers(landmarks, handedness_label)
    return (
        fingers["index"]
        and fingers["middle"]
        and not fingers["ring"]
        and not fingers["pinky"]
    )


def is_thumbs_up(landmarks, handedness_label="Right"):
    fingers = get_extended_fingers(landmarks, handedness_label)
    thumb_above_wrist = landmarks[THUMB_TIP].y < landmarks[WRIST].y
    return (
        fingers["thumb"]
        and thumb_above_wrist
        and not fingers["index"]
        and not fingers["middle"]
        and not fingers["ring"]
        and not fingers["pinky"]
    )


def classify_gesture(landmarks, handedness_label="Right"):
    """Returns the first matching gesture label, checked in priority
    order, or 'unknown' if nothing matches."""
    if is_pinch(landmarks):
        return "pinch"
    if is_fist(landmarks, handedness_label):
        return "fist"
    if is_thumbs_up(landmarks, handedness_label):
        return "thumbs_up"
    if is_peace_sign(landmarks, handedness_label):
        return "peace"
    if is_open_palm(landmarks, handedness_label):
        return "open_palm"
    return "unknown"
