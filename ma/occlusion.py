"""Frames where a fighter is (partly) hidden: referee or the other fighter in front, or the gap where his track
was lost and re-joined (track.stitch). There SAM sees the wrong person or half a body, so its pose is not used:
the body is interpolated from the frames before and after (rotations unwrapped, then linear; positions linear),
and the 2D keypoints of those frames are ignored by the optimiser. The optimiser's smoothness then turns the
interpolation into a plausible in-between motion, so the fighter keeps moving instead of freezing.
"""
import numpy as np

ANGLE_KEYS = ("global_rot", "body_pose", "hand_pose", "mhr")
LINEAR_KEYS = ("cam_t", "kp3d", "joints", "markers", "focal")


def detect(tracks, tid, frames, cover_thr=0.4, conf_thr=0.5, pad=2):
    """Bool per frame (frames = the person's frames): hidden by another person's box with weak keypoints,
    or inside a re-joined gap."""
    tr = tracks[tid]
    idx = {int(f): i for i, f in enumerate(tr["frames"])}
    occ_gap = tr.get("occluded")
    others = {}
    for k, t in tracks.items():
        if k == tid:
            continue
        for f, b in zip(t["frames"], t["boxes"]):
            others.setdefault(int(f), []).append(b)
    out = np.zeros(len(frames), bool)
    for j, f in enumerate(np.asarray(frames).astype(int)):
        i = idx.get(f)
        if i is None:
            out[j] = True
            continue
        if occ_gap is not None and occ_gap[i]:
            out[j] = True
            continue
        x1, y1, x2, y2 = tr["boxes"][i][:4]
        area = max((x2 - x1) * (y2 - y1), 1.0)
        cover = 0.0
        for b in others.get(f, []):
            iw = max(0.0, min(x2, b[2]) - max(x1, b[0]))
            ih = max(0.0, min(y2, b[3]) - max(y1, b[1]))
            cover = max(cover, iw * ih / area)
        conf = float(np.mean(tr["kp"][i][:, 2]))
        out[j] = cover > cover_thr and conf < conf_thr
    if pad and out.any():                                   # a frame or two around a hidden stretch is unreliable too
        o = out.copy()
        for j in np.flatnonzero(out):
            o[max(0, j - pad):j + pad + 1] = True
        out = o
    return out


def runs(mask):
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i))
            start = None
    return out


def fill(r, mask, max_gap_s=2.0, fps=60.0):
    """Interpolate the raw SAM arrays of one person over hidden frames (in place). Returns frames filled."""
    n = len(r["frames"])
    filled = 0
    for a, b in runs(mask):
        if b - a > max_gap_s * fps:
            continue                                        # too long to guess: leave it, QA will flag it
        lo, hi = a - 1, b                                   # last visible before, first visible after
        if lo < 0 and hi >= n:
            continue
        idx = np.arange(a, b)
        for key in ANGLE_KEYS + LINEAR_KEYS:
            if key not in r or r[key] is None or len(r[key]) != n:
                continue
            arr = np.asarray(r[key], float)
            if lo < 0:
                arr[idx] = arr[hi]
            elif hi >= n:
                arr[idx] = arr[lo]
            else:
                va, vb = arr[lo], arr[hi]
                if key in ANGLE_KEYS:                           # take the short way round (Euler angles wrap)
                    vb = va + (vb - va + np.pi) % (2 * np.pi) - np.pi
                w = ((idx - lo) / (hi - lo)).reshape((-1,) + (1,) * (arr.ndim - 1))
                arr[idx] = va + w * (vb - va)
            r[key] = arr
        filled += b - a
    return filled
