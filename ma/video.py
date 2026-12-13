"""Video IO and shot-cut detection."""
import cv2
import numpy as np


def info(path):
    cap = cv2.VideoCapture(str(path))
    d = dict(fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
             width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
             height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
             n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return d


def frames(path, max_side=None):
    """Yield (index, BGR frame), optionally downscaled so the long side <= max_side."""
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if max_side and max(f.shape[:2]) > max_side:
            s = max_side / max(f.shape[:2])
            f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        yield i, f
        i += 1
    cap.release()


def detect_shots(path, threshold=0.55, min_len=10):
    """Hard cuts via HSV-histogram correlation between consecutive frames.
    Returns list of (start_frame, end_frame_inclusive)."""
    prev, cuts, n = None, [0], 0
    for i, f in frames(path, max_side=320):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(h, h)
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_CORREL) < threshold:
            if i - cuts[-1] >= min_len:
                cuts.append(i)
        prev, n = h, i + 1
    bounds = cuts + [n]
    return [(bounds[k], bounds[k + 1] - 1) for k in range(len(bounds) - 1)]
