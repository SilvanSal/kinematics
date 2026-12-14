"""Is the clip slow motion, and by how much? From the speed of the fastest movements.

Averages do not work (a calm real-time drill moves as slowly as a slow-motion fight on average). The fast moments
do: in a fight the top 5 % of wrist speeds are the punches. Measured in the IMAGE in body heights per second
(independent of zoom, distance and the 3D), real-time fights reach about REF_P95 (Tyson vs McNeeley broadcast:
7.0-7.3); a 2.5x slow motion reaches ~2.9. The video title ("slow motion", "slo-mo", "super slow") is strong extra
evidence. The result is a factor: real time = video time / factor. All physical values of the analysis (speeds,
durations, timing rules) use the real-time frame rate fps x factor; the video and the 3D still play at video speed.
"""
import re

import json
from pathlib import Path

import numpy as np

REF_P95 = 7.0            # body heights per second, wrist, top 5 %, real-time fight footage
SLOW_WORDS = re.compile(r"slow[\s-]*mo(tion)?|slo[\s-]*mo|super[\s-]*slow|zeitlupe|ralenti|camera lenta|câmera lenta", re.I)


def wrist_p95(tracks, tids, fps, min_conf=0.5):
    """Top-5 % 2D wrist speed of the given people, in body heights per second (consecutive frames only)."""
    speeds = []
    for tid in tids:
        t = tracks[tid]
        kp, boxes, fr = np.asarray(t["kp"]), np.asarray(t["boxes"]), np.asarray(t["frames"])
        if len(fr) < 10:
            continue
        bh = float(np.median(boxes[:, 3] - boxes[:, 1]))
        ok = (kp[1:, [9, 10], 2] > min_conf) & (kp[:-1, [9, 10], 2] > min_conf) & (np.diff(fr) == 1)[:, None]
        sp = np.linalg.norm(np.diff(kp[:, [9, 10], :2], axis=0), axis=-1) / max(bh, 1.0) * fps
        speeds.append(sp[ok])
    sp = np.concatenate(speeds) if speeds else np.zeros(0)
    return (float(np.percentile(sp, 95)), int(len(sp))) if len(sp) >= 30 else (None, int(len(sp)))


OVERRIDES = Path(__file__).resolve().parent.parent / "data" / "timebase_overrides.json"


def override_for(clip):
    """Slow-motion factor the user set for this clip (viewer: 'real time x' field), or None."""
    try:
        return float(json.loads(OVERRIDES.read_text(encoding="utf-8"))[clip])
    except (OSError, KeyError, ValueError, TypeError):
        return None


def set_override(clip, factor):
    d = {}
    if OVERRIDES.exists():
        d = json.loads(OVERRIDES.read_text(encoding="utf-8"))
    d[clip] = round(float(factor), 3)
    OVERRIDES.write_text(json.dumps(d, indent=1), encoding="utf-8")


def estimate(tracks, tids, fps, title=None, user_choice="auto", user_factor=None):
    """-> dict(factor, slow_motion, method, evidence). user_choice: 'realtime' | 'slowmo' | 'auto' | 'unknown'.
    user_factor: slow-motion factor the user set (wins over everything)."""
    p95, n = wrist_p95(tracks, tids, fps)
    titled = bool(title and SLOW_WORDS.search(title))
    speed_factor = (REF_P95 / p95) if p95 else None
    ev = dict(wrist_p95_bh_per_s=p95, samples=n, reference=REF_P95, title_says_slow=titled)
    if user_factor:
        f = float(np.clip(user_factor, 1.0, 20.0))
        return dict(factor=f, slow_motion=f > 1.0, method=f"user: x{f:.2f}", evidence=ev)
    if user_choice == "realtime":
        return dict(factor=1.0, slow_motion=False, method="user: real time", evidence=ev)
    if speed_factor and (speed_factor >= 1.8 or (titled and speed_factor >= 1.3)):
        f = float(np.clip(speed_factor, 1.0, 10.0))
        return dict(factor=f, slow_motion=True, method="measured (fast wrist movements)" + (" + title" if titled else ""),
                    evidence=ev)
    if titled or user_choice == "slowmo":
        # slow motion for sure, but the speeds give no clear factor: use the measured one if any, else a typical 2x
        f = float(np.clip(speed_factor or 2.0, 1.5, 10.0))
        return dict(factor=f, slow_motion=True, method="title / user + measured", evidence=ev)
    return dict(factor=1.0, slow_motion=False, method="measured: real time", evidence=ev)


# ---------------------------------------------------------------- speed that changes within a clip
def _wrist_speeds(tracks, tids, fps, min_conf=0.5):
    """(video frame, 2D wrist speed in body heights / s) samples of the given people."""
    F, V = [], []
    for tid in tids:
        t = tracks[tid]
        kp, boxes, fr = np.asarray(t["kp"]), np.asarray(t["boxes"]), np.asarray(t["frames"])
        if len(fr) < 10:
            continue
        bh = float(np.median(boxes[:, 3] - boxes[:, 1]))
        ok = (kp[1:, [9, 10], 2] > min_conf) & (kp[:-1, [9, 10], 2] > min_conf) & (np.diff(fr) == 1)[:, None]
        sp = np.linalg.norm(np.diff(kp[:, [9, 10], :2], axis=0), axis=-1) / max(bh, 1.0) * fps
        for j in range(2):
            F.append(fr[1:][ok[:, j]])
            V.append(sp[ok[:, j], j])
    return (np.concatenate(F), np.concatenate(V)) if F else (np.zeros(0), np.zeros(0))


def curve(tracks, tids, fps, n_frames, base, win_s=4.0, step_s=0.5, min_samples=60):
    """Slow-motion factor per video frame (edited clips speed up / slow down, e.g. a replay that slows towards the
    knockdown). Same measure as estimate() in sliding windows of win_s video seconds; smoothed; clipped to 1..10.
    base: the clip's estimate() result. Real-time clips -> all 1. A user factor scales the curve (median = it)."""
    f = np.full(n_frames, float(base["factor"]))
    if not base.get("slow_motion"):
        return np.ones(n_frames)
    F, V = _wrist_speeds(tracks, tids, fps)
    if len(F) < min_samples:
        return f
    half, step = int(win_s * fps / 2), max(1, int(step_s * fps))
    cs, fs = [], []
    for c in range(0, n_frames, step):
        m = (F >= c - half) & (F < c + half)
        if m.sum() >= min_samples:
            cs.append(c)
            fs.append(REF_P95 / max(np.percentile(V[m], 95), 1e-3))
    if len(cs) < 2:
        return f
    from scipy.ndimage import gaussian_filter1d
    g = np.interp(np.arange(n_frames), cs, np.clip(fs, 1.0, 10.0))
    g = np.clip(gaussian_filter1d(g, sigma=win_s * fps / 4, mode="nearest"), 1.0, 10.0)
    if str(base.get("method", "")).startswith("user"):
        g = g * base["factor"] / np.median(g)
    return np.clip(g, 1.0, 20.0)


def real_times(fac, fps):
    """Real time (s) of each video frame: the clock of the fight, not of the video."""
    dt = 1.0 / (fps * np.asarray(fac, float))
    return np.concatenate([[0.0], np.cumsum(dt[:-1])])


def warp(s, tr, fps):
    """One fighter's per-frame arrays resampled on a uniform REAL-time grid (fps samples per real second), so every
    speed / duration measured on it is physical. 'frames' stay video frame numbers (nearest), so results point to the
    right moment in the video. tr: real time of every video frame."""
    fr = np.asarray(s["frames"]).astype(int)
    n = len(fr)
    tt = tr[np.clip(fr, 0, len(tr) - 1)]
    if n < 2:
        return dict(s)
    grid = np.arange(tt[0], tt[-1] + 1e-9, 1.0 / fps)
    x = np.interp(grid, tt, np.arange(n))                     # fractional index into the track
    i0 = np.clip(np.floor(x).astype(int), 0, n - 1)
    i1 = np.clip(i0 + 1, 0, n - 1)
    w = (x - i0)
    near = np.clip(np.round(x).astype(int), 0, n - 1)
    out = {}
    for k, v in s.items():
        if k == "frames":
            out[k] = fr[near]
            continue
        a = v if isinstance(v, np.ndarray) else None
        if a is None and isinstance(v, list) and len(v) == n and len(v) and isinstance(v[0], (list, np.ndarray, float, int, bool)):
            try:
                a = np.asarray(v)
            except ValueError:
                a = None
        if a is None or a.ndim == 0 or len(a) != n or a.dtype == object:
            out[k] = v
            continue
        if np.issubdtype(a.dtype, np.floating):
            ww = w.reshape((-1,) + (1,) * (a.ndim - 1))
            out[k] = a[i0] * (1 - ww) + a[i1] * ww
        else:
            out[k] = a[near]
    out["warped"] = True
    return out
