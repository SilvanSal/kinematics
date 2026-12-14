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
