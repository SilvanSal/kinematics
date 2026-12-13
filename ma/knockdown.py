"""Knockdowns: any body part other than the feet touching the canvas (the official rule: knee, hip, glove/hand,
elbow, shoulder, head). Measured relative to the fighter's own lowest foot, so a body that hovers a little in the
3D does not hide it. A part counts as touching when its lowest surface is within 5 cm of foot level for at least
0.1 s. Also reported: "going down" (pelvis < 40 cm above the feet), because the person detector often loses a
fighter lying on the canvas, so the touch itself may be out of sight. (Hanging helpless on the ropes also counts
in the rules; not detected yet.)"""
import numpy as np

PARTS = {  # name: (MHR70 keypoints, surface radius m)
    "knee": (["l_knee", "r_knee"], 0.06),
    "hip": (["l_hip", "r_hip"], 0.12),
    "glove": (["l_hand_9", "r_hand_9"], 0.065),
    "elbow": (["l_elbow", "r_elbow"], 0.05),
    "shoulder": (["l_shoulder", "r_shoulder"], 0.07),
    "head": (["l_ear", "r_ear", "nose"], 0.11),
}
SOLES = ["l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe"]


def detect(kp, names, fps, frames=None, tol=0.05, min_s=0.1):
    """kp (N, J, 3) world (y up). Returns list of dicts: start/end frame, parts that touched."""
    K = {n: i for i, n in enumerate(names)}
    n = len(kp)
    foot = kp[:, [K[s] for s in SOLES if s in K], 1].min(1)
    touch = {}
    for part, (pts, r) in PARTS.items():
        idx = [K[p] for p in pts if p in K]
        if not idx:
            continue
        low = kp[:, idx, 1].min(1) - r
        touch[part] = low - foot < tol
    anyt = np.zeros(n, bool)
    for m in touch.values():
        anyt |= m
    out, start = [], None
    fr = np.arange(n) if frames is None else np.asarray(frames)
    for i in range(n + 1):
        v = anyt[i] if i < n else False
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= max(2, int(min_s * fps)):
                parts = sorted(p for p, m in touch.items() if m[start:i].any())
                out.append(dict(kind="knockdown", frame_start=int(fr[start]), frame_end=int(fr[i - 1]),
                                t_start=round(float(fr[start]) / fps, 2), parts=parts))
            start = None
    # going down: pelvis close to the canvas (standing / crouching 0.7-1.0 m), even if the touch itself is not seen
    pel = kp[:, [K["l_hip"], K["r_hip"]], 1].mean(1) - foot
    low = pel < 0.40
    start = None
    for i in range(n + 1):
        v = low[i] if i < n else False
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= max(2, int(min_s * fps)) and not any(o["frame_start"] <= fr[start] <= o["frame_end"] for o in out):
                # counted as a knockdown whose touch is hidden (referee in front, fighter lost on the canvas)
                out.append(dict(kind="knockdown (touch hidden)", frame_start=int(fr[start]), frame_end=int(fr[i - 1]),
                                t_start=round(float(fr[start]) / fps, 2),
                                parts=["going down (pelvis %.0f cm above the feet)" % (pel[start:i].min() * 100)]))
            start = None
    return out
