"""Foot contact from IMAGE evidence (more precise than monocular 3D depth).

A planted foot does not move in the picture relative to its surroundings:
  static camera  -> the 2D ankle stays put in pixels
  moving camera  -> compare the ankle's pixel motion with the background motion at that spot (per-frame similarity
                    transform of the background, people masked out) -> motion relative to the floor
Speeds are normalised by the person's height in pixels (body heights per second), so zoom/distance don't matter.
Hysteresis (enter < 0.12, leave > 0.20 bh/s) + minimum duration + gap bridging. Optional 3D check: foot near the floor.
"""
import cv2
import numpy as np
from scipy.signal import savgol_filter

ENTER, LEAVE = 0.15, 0.25          # body heights per second
JUMP = 0.60                        # both feet faster than this = airborne (jump / skip)
COCO_ANKLE = {"l": 15, "r": 16}


def background_transforms(path, frames, boxes_by_frame, max_side=640):
    """Per video frame: 2x3 similarity transform mapping background points of frame f-1 to frame f (pixels)."""
    cap = cv2.VideoCapture(str(path))
    W, H = cap.get(3), cap.get(4)
    s = min(1.0, max_side / max(W, H))
    want = set(int(f) for f in frames)
    out, prev, fi = {}, None, 0
    lo, hi = min(want), max(want)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, lo - 1))
    fi = max(0, lo - 1)
    while fi <= hi:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY)
        if prev is not None and fi in want:
            mask = np.full(prev.shape, 255, np.uint8)
            for bx in boxes_by_frame.get(fi, []):
                x1, y1, x2, y2 = (np.array(bx) * s).astype(int)
                mask[max(0, y1):y2, max(0, x1):x2] = 0
            p0 = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8, mask=mask)
            M = None
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None)
                good = st.ravel() == 1
                if good.sum() >= 12:
                    M, _ = cv2.estimateAffinePartial2D(p0[good], p1[good], ransacReprojThreshold=2.0)
            if M is not None:
                M = M.copy()
                M[:, 2] /= s                                  # back to full-resolution pixels
            out[fi] = M
        prev = g
        fi += 1
    cap.release()
    return out


def detect(kp2d, frames, boxes, fps, transforms=None, foot_height=None):
    """kp2d (N,17,3) COCO, frames (N), boxes (N,4). Returns {'l','r': bool (N)}, plus speeds for diagnostics."""
    n = len(frames)
    bh = float(np.median(boxes[:, 3] - boxes[:, 1]))
    w = min(max(5, int(0.12 * fps) | 1), n - (1 - n % 2)) if n >= 5 else 0
    res, speeds = {}, {}
    for s, i in COCO_ANKLE.items():
        p = kp2d[:, i, :2].astype(float)
        if w:
            p = savgol_filter(p, w, 2, axis=0)
        v = np.zeros(n)
        for k in range(1, n):
            prev = p[k - 1]
            M = transforms.get(int(frames[k])) if transforms else None
            if M is not None:                                  # where the floor under the ankle moved to
                prev = M[:, :2] @ prev + M[:, 2]
            v[k] = np.linalg.norm(p[k] - prev)
        v = v * fps / bh
        v[0] = v[1] if n > 1 else 0
        # hysteresis
        planted, state = np.zeros(n, bool), False
        for k in range(n):
            state = v[k] < (LEAVE if state else ENTER)
            planted[k] = state
        if foot_height is not None:
            planted &= foot_height[s] < 0.06
        planted &= kp2d[:, i, 2] > 0.3                        # ankle actually seen
        res[s] = _clean(planted, min_len=max(3, int(0.05 * fps)), bridge=max(1, int(0.03 * fps)))
        speeds[s] = v
    # boxing prior: practically always one foot on the floor (on the ball of the foot the ankle moves although the
    # foot is planted). If neither qualifies, the slower foot is the stance foot unless both move fast (a jump).
    neither = ~res["l"] & ~res["r"]
    slower_l = speeds["l"] <= speeds["r"]
    airborne = (speeds["l"] > JUMP) & (speeds["r"] > JUMP)
    res["l"] = res["l"] | (neither & slower_l & ~airborne)
    res["r"] = res["r"] | (neither & ~slower_l & ~airborne)
    res["l"] = _clean(res["l"], min_len=max(3, int(0.05 * fps)), bridge=max(1, int(0.03 * fps)))
    res["r"] = _clean(res["r"], min_len=max(3, int(0.05 * fps)), bridge=max(1, int(0.03 * fps)))
    return res, speeds


def _clean(m, min_len=3, bridge=2):
    m = m.copy()
    idx = np.where(m)[0]
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= bridge + 1:
            m[a:b] = True
    out, start = m.copy(), None
    for i, v in enumerate(list(m) + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start < min_len:
                out[start:i] = False
            start = None
    return out
