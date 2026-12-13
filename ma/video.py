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


_MOTION_MEMO = {}


def camera_motion(path, shots, person_boxes=None, step=2, max_side=640):
    """Memoised: the pipeline asks several times with the same inputs (each call is a full pass over the video)."""
    import hashlib
    import pickle
    key = (str(path), tuple(map(tuple, shots)), step, max_side,
           hashlib.md5(pickle.dumps(sorted((k, np.asarray(v).round(1).tobytes()) for k, v in (person_boxes or {}).items()))).hexdigest())
    if key not in _MOTION_MEMO:
        _MOTION_MEMO[key] = _camera_motion(path, shots, person_boxes, step, max_side)
    return _MOTION_MEMO[key]


def _camera_motion(path, shots, person_boxes=None, step=2, max_side=640):
    """Classify each shot's camera as static / pan-zoom / handheld from the BACKGROUND motion.

    Background features (corners) are tracked with optical flow between frames, people are masked out (boxes),
    and a similarity transform is fitted per frame pair. Static camera -> ~0 px translation, scale ~1, rotation ~0.
    person_boxes: {frame: [xyxy, ...]} in original pixels (optional).
    Returns list of dicts per shot: kind, median/max motion in px per second, zoom change, etc.
    """
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    s = min(1.0, max_side / max(W, cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    results = []
    for a, b in shots:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        prev, trans, zoom, rot, cum = None, [], [], [], np.zeros(2)
        pairs, featureless = 0, 0
        for fi in range(a, b + 1):
            ok, f = cap.read()
            if not ok:
                break
            if (fi - a) % step:
                continue
            g = cv2.cvtColor(cv2.resize(f, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY)
            if prev is not None:
                mask = np.full(prev.shape, 255, np.uint8)
                for bx in (person_boxes or {}).get(fi, []):
                    x1, y1, x2, y2 = (np.array(bx) * s).astype(int)
                    mask[max(0, y1):y2, max(0, x1):x2] = 0
                p0 = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8, mask=mask)
                pairs += 1
                if p0 is None or len(p0) < 12:
                    featureless += 1
                if p0 is not None and len(p0) >= 12:
                    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None)
                    good = st.ravel() == 1
                    if good.sum() >= 12:
                        M, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], ransacReprojThreshold=2.0)
                        if M is not None:
                            sc = float(np.hypot(M[0, 0], M[1, 0]))
                            t = M[:, 2] / s                       # original pixels per sampled step
                            trans.append(np.hypot(*t) * fps / step)
                            zoom.append(sc)
                            rot.append(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                            cum += t
            prev = g
        if pairs and featureless / pairs > 0.8:
            # plain background (green screen, studio, render): camera motion is invisible and irrelevant
            results.append(dict(shot=(a, b), kind="static-assumed", reason="no background texture"))
            continue
        if not trans:
            results.append(dict(shot=(a, b), kind="unknown"))
            continue
        tr = np.array(trans)
        zoom_total = float(np.prod(zoom))
        med, p90 = float(np.median(tr)), float(np.percentile(tr, 90))
        drift = float(np.hypot(*cum))
        if p90 < 4 and abs(zoom_total - 1) < 0.02 and drift < 15:
            kind = "static"            # tripod: usable for calibration + foot locking
        elif med < 6 and drift < 60 and abs(zoom_total - 1) < 0.05:
            kind = "near-static"       # small sway: usable with per-frame stabilisation
        elif np.std(rot) > 0.3 or np.percentile(tr, 90) > 3 * max(med, 1):
            kind = "handheld"
        else:
            kind = "pan-zoom"
        results.append(dict(shot=(a, b), kind=kind, motion_px_s_median=round(med, 1), motion_px_s_p90=round(p90, 1),
                            drift_px=round(drift, 1), zoom_total=round(zoom_total, 3)))
    cap.release()
    return results
