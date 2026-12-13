"""Skeleton -> atomic events (punches) -> tokens (1..6) -> combinations. Fully deterministic.

All geometry is body-relative so a punch is recognised the same way wherever the boxer stands.
"""
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import find_peaks, savgol_filter

from .pose3d import J as J_MEDIAPIPE

CFG = yaml.safe_load((Path(__file__).resolve().parent.parent / "sport_packs" / "boxing" / "actions.yaml")
                     .read_text(encoding="utf-8"))
UP = np.array([0.0, 1.0, 0.0])


def _odd(x):
    return max(5, int(round(x)) | 1)


def _h(v):
    """Horizontal unit vector(s)."""
    v = np.array(v, dtype=float)
    v[..., 1] = 0
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def facing(xyz, J):
    """Per-frame horizontal facing direction: nose relative to ear midpoint, smoothed."""
    ears = (xyz[:, J["l_ear"]] + xyz[:, J["r_ear"]]) / 2
    f = _h(xyz[:, J["nose"]] - ears)
    med = _h(np.median(f, axis=0))
    return f, med


def stance(xyz, fwd, J):
    """Lead side = ankle further forward along facing direction (median over clip)."""
    d = (xyz[:, J["l_ankle"]] - xyz[:, J["r_ankle"]]) @ fwd
    return "orthodox" if np.median(d) > 0 else "southpaw"


def arm_length(xyz, side, J):
    s, e, w = (xyz[:, J[f"{side}_{p}"]] for p in ("shoulder", "elbow", "wrist"))
    return float(np.median(np.linalg.norm(e - s, axis=1) + np.linalg.norm(w - e, axis=1)))


def _angle(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _yaw(vec):
    return np.unwrap(np.arctan2(vec[:, 2], vec[:, 0]))


def _minjerk_fit(t, x):
    """Fit x(t) = D*minjerk((t-t0)/T) + c, return (peak_speed, peak_accel). See research/accel_sim.py."""
    def mj(tt, T, t0):
        s = np.clip((tt - t0) / T, 0, 1)
        return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    span = t[-1] - t[0]
    Tg = np.linspace(max(0.04, span * 0.3), max(0.08, span * 1.2), 40)
    t0g = np.linspace(t[0] - 0.3 * span, t[0] + 0.5 * span, 30)
    G = mj(t[None, None, :], Tg[:, None, None], t0g[None, :, None])
    Gc = G - G.mean(-1, keepdims=True)
    xc = x - x.mean()
    Dg = (Gc * xc).sum(-1) / np.maximum((Gc * Gc).sum(-1), 1e-12)
    r = ((Gc * Dg[..., None] - xc) ** 2).sum(-1)
    i, j = np.unravel_index(r.argmin(), r.shape)
    D, T = Dg[i, j], Tg[i]
    return abs(D) / T * 1.875, abs(D) / T ** 2 * 5.774


def _reach2d(kp, idx, n):
    """Wrist distance from shoulder in 2D, in (2D) arm lengths. Robust timing signal."""
    si, ei, wi = idx
    S2, E2, W2 = kp[:, si, :2], kp[:, ei, :2], kp[:, wi, :2]
    arm2d = np.linalg.norm(E2 - S2, axis=1) + np.linalg.norm(W2 - E2, axis=1)
    ok = kp[:, wi, 2] > 0.5
    arm_px = np.percentile(arm2d[ok], 90) if ok.any() else np.median(arm2d)
    reach = np.linalg.norm(W2 - S2, axis=1) / max(arm_px, 1e-6)
    good = kp[:, wi, 2] > 0.3
    if good.sum() >= 2:
        reach = np.interp(np.arange(n), np.where(good)[0], reach[good])
    if n >= 5:
        reach = savgol_filter(reach, min(5, n - (1 - n % 2)), 2)
    return reach, arm_px, good


def detect_punches(sk, fps, stance_override=None, realtime=True):
    """sk: dict from pose3d (xyz in metres, body-local). Returns list of event dicts."""
    xyz, frames = sk["xyz"], sk["frames"]
    J = sk.get("J", J_MEDIAPIPE)   # keypoint name -> index (MediaPipe set or MHR70 from SAM 3D Body)
    n = len(xyz)
    if n < 10:
        return [], {}
    seg = CFG["segmentation"]
    events, rejected = [], []
    kp = sk["kp2d"]
    COCO = {"l": (5, 7, 9), "r": (6, 8, 10)}
    xyz_pre = savgol_filter(xyz, min(_odd(0.2 * fps), n - (1 - n % 2)), 2, axis=0) if n >= 7 else xyz
    # Forward = where the punches go (median direction shoulder->fist at extension peaks, both arms).
    # Robust where face direction is ambiguous (silhouettes, back views); falls back to nose direction.
    dirs = []
    for sd in ("l", "r"):
        r, _, _ = _reach2d(kp, COCO[sd], n)
        pk, _ = find_peaks(r, prominence=seg["min_extension_gain"])
        dirs += [_h(xyz_pre[q, J[f"{sd}_wrist"]] - xyz_pre[q, J[f"{sd}_shoulder"]]) for q in pk]
    f_t, fwd_face = facing(xyz, J)
    if len(dirs) >= 3:
        fwd = _h(np.median(np.array(dirs), axis=0))
        f_t = np.repeat(fwd[None], n, axis=0)
    else:
        fwd = fwd_face
    st = stance_override or stance(xyz, fwd, J)
    lead, rear = ("l", "r") if st == "orthodox" else ("r", "l")
    # quality: are the legs visible? (COCO knees/ankles)
    from .quality import full_body_mask
    fb = full_body_mask(kp)
    flags = [] if fb.mean() > 0.6 else ["partial_body_legs_not_visible"]
    xyz_s = savgol_filter(xyz, min(_odd(0.2 * fps), n - (1 - n % 2)), 2, axis=0) if n >= 7 else xyz
    for side, hand in ((lead, "lead"), (rear, "rear")):
        other = rear if side == lead else lead
        # --- timing from robust 2D keypoints ---
        si, ei, wi = COCO[side]
        reach, _, _ = _reach2d(kp, COCO[side], n)
        speed = np.abs(np.gradient(reach)) * fps
        # --- 3D (smoothed) for body-relative descriptors ---
        S, E, W = (xyz_s[:, J[f"{side}_{p}"]] for p in ("shoulder", "elbow", "wrist"))
        F = xyz_s[:, J[f"{side}_fist"]]
        arm = arm_length(xyz_s, side, J)
        peaks, props = find_peaks(reach, prominence=seg["min_extension_gain"],
                                  distance=max(1, int(seg["min_gap_ms"] / 1000 * fps)))
        for p, lb, rb in zip(peaks, props["left_bases"], props["right_bases"]):
            # onset: last frame before the peak where reach is near its pre-punch minimum
            lb = max(lb, p - int(0.4 * fps))          # a punch extends in < 0.4 s: don't reach back into idle guard time
            rb = min(rb, p + int(0.5 * fps))
            a = lb + int(np.argmin(reach[lb:p + 1])) if p > lb else lb
            seg_speed = speed[a:p + 1]
            if not len(seg_speed) or seg_speed.max() < seg["min_peak_speed"]:
                continue
            # end: reach falls back by 70 % of the extension gain
            gain = reach[p] - reach[a]
            after = np.where(reach[p:rb + 1] <= reach[p] - 0.7 * gain)[0]
            e = p + int(after[0]) if len(after) else rb
            # ---- boxing-context gates: is this a punch at all? (otherwise "unclassified motion")
            nose = xyz_s[:, J["nose"]]
            reasons = []
            ext_s, ret_s = (p - a) / fps, (e - p) / fps
            if not (0.06 <= ext_s <= 0.40):
                reasons.append(f"extension {ext_s * 1000:.0f} ms outside 60-400 ms")
            if not len(after) or ret_s > 0.6:
                reasons.append("fist does not come back within 0.6 s")
            if np.linalg.norm(W[a] - nose[a]) > 0.42:
                reasons.append("does not start from the guard (fist far from the head)")
            g0 = max(0, a - int(1.0 * fps))
            guard = (np.linalg.norm(xyz_s[g0:a + 1, J["l_wrist"]] - nose[g0:a + 1], axis=1) < 0.45) & \
                    (np.linalg.norm(xyz_s[g0:a + 1, J["r_wrist"]] - nose[g0:a + 1], axis=1) < 0.45)
            if guard.mean() < 0.3:
                reasons.append("no guard held in the second before")
            if W[p, 1] > nose[p, 1] + 0.08:
                reasons.append("hand above eye level at extension (raise / stretch)")
            pel_p = (xyz_s[p, J["l_hip"]] + xyz_s[p, J["r_hip"]]) / 2
            sh_p = (xyz_s[p, J["l_shoulder"]] + xyz_s[p, J["r_shoulder"]]) / 2
            sp = sh_p - pel_p
            lean = np.degrees(np.arccos(np.clip(sp[1] / max(np.linalg.norm(sp), 1e-9), -1, 1)))
            if lean > 40:
                reasons.append(f"trunk bent {lean:.0f} deg (> 40)")
            fwd_a = _h(f_t[a] + fwd)
            if (W[p] - W[a]) @ fwd_a < 0.05:
                reasons.append("fist does not travel forward")
            Wr, Sr = xyz[:, J[f"{side}_wrist"]], xyz[:, J[f"{side}_shoulder"]]     # unsmoothed: keep the speed peak
            v3 = np.linalg.norm(np.gradient(Wr - Sr, axis=0), axis=1) * fps
            if realtime and v3[a:p + 1].max() < 1.2:          # draft threshold: calibrate with labelled data
                reasons.append(f"too slow ({v3[a:p + 1].max():.1f} m/s < 1.2)")
            if reasons:
                rejected.append(dict(kind="unclassified", hand=hand, side=side, frame_start=int(frames[a]),
                                     frame_peak=int(frames[p]), frame_end=int(frames[e]), t_start=frames[a] / fps,
                                     reasons=reasons))
                continue
            # body-relative frame at onset
            fw = _h(f_t[a] + fwd)
            lat = np.cross(UP, fw)
            path = np.diff(W[a:p + 1], axis=0)
            L = np.linalg.norm(path, axis=1).sum() + 1e-9
            d_fwd = np.clip(path @ fw, 0, None).sum() / L
            d_lat = np.abs(path @ lat).sum() / L
            d_up = np.clip(path @ UP, 0, None).sum() / L
            elbow3d = float(_angle(S[p], E[p], W[p]))
            k = kp[p]
            # 2D angle is reliable when the arm moves roughly in the image plane (side views);
            # 3D when it points at the camera. Foreshortening rarely makes a bent arm look straight in 2D.
            elbow2d = float(_angle(k[si, :2], k[ei, :2], k[wi, :2])) if k[[si, ei, wi], 2].min() > 0.8 else 0.0
            elbow = max(elbow3d, elbow2d)
            if kp[p, wi, 2] < 0.5:
                continue
            # target height: fist vs own shoulder (head) / below (body)
            sh_y, hip_y = S[p, 1], ((xyz[p, J["l_hip"]] + xyz[p, J["r_hip"]]) / 2)[1]
            target = "head" if W[p, 1] > sh_y - 0.25 * (sh_y - hip_y) else "body"
            desc = dict(elbow3d=round(elbow3d, 1), elbow2d=round(elbow2d, 1), fwd=round(float(d_fwd), 3), lat=round(float(d_lat), 3), up=round(float(d_up), 3),
                        elbow_peak_deg=round(elbow, 1), reach=round(float(reach[p]), 3),
                        peak_rel_speed=round(float(seg_speed.max()), 2))
            label, family, conf = classify(hand, desc)
            # metrics
            tt = np.arange(a, p + 1) / fps
            dist = np.linalg.norm(F[a:p + 1] - F[a], axis=1)
            v_fit, a_fit = _minjerk_fit(tt, dist) if len(tt) >= 4 else (np.nan, np.nan)
            pelvis = _yaw(xyz_s[:, J["r_hip"]] - xyz_s[:, J["l_hip"]])
            shoulders = _yaw(xyz_s[:, J["r_shoulder"]] - xyz_s[:, J["l_shoulder"]])
            w0, w1 = max(0, a - int(0.15 * fps)), min(n, p + 2)
            pv = np.abs(np.gradient(pelvis[w0:w1])) * fps
            sv = np.abs(np.gradient(shoulders[w0:w1])) * fps
            t_pelvis, t_shoulder, t_fist = (w0 + int(np.argmax(pv))) / fps, (w0 + int(np.argmax(sv))) / fps, \
                (a + int(np.argmax(seg_speed))) / fps
            guard_hand = xyz[p, J[f"{other}_wrist"]]
            guard_dist = float(np.linalg.norm(guard_hand - xyz[p, J["nose"]]))
            params = {
                "peak_fist_speed_fit": (float(v_fit), "m/s"),
                "peak_fist_accel_fit": (float(a_fit), "m/s2"),
                "elbow_at_extension": (elbow, "deg"),
                "extension_reach": (float(reach[p]), "arm_len"),
                "time_to_extension": ((p - a) / fps * 1000, "ms"),
                "return_time": ((e - p) / fps * 1000, "ms"),
                "pelvis_rotation": (float(np.degrees(abs(pelvis[p] - pelvis[a]))), "deg"),
                "shoulder_rotation": (float(np.degrees(abs(shoulders[p] - shoulders[a]))), "deg"),
                "hip_shoulder_sep_at_onset": (float(np.degrees(abs(shoulders[a] - pelvis[a]))), "deg"),
                "chain_pelvis_to_fist_ms": ((t_fist - t_pelvis) * 1000, "ms"),
                "chain_shoulder_to_fist_ms": ((t_fist - t_shoulder) * 1000, "ms"),
                "guard_hand_to_chin": (guard_dist, "m"),
            }
            events.append(dict(
                kind="punch", label=label, family=family, hand=hand, side=side, target=target,
                token=CFG["actions"][label]["token"] + ("b" if target == "body" else "") if label else "?",
                frame_start=int(frames[a]), frame_peak=int(frames[p]), frame_end=int(frames[e]),
                t_start=frames[a] / fps, t_peak=frames[p] / fps, t_end=frames[e] / fps,
                descriptor=desc, confidence=conf, params=params,
                quality_flags=[] if fb[a:e + 1].mean() > 0.8 else ["partial_body"]))
    events.sort(key=lambda ev: ev["t_start"])
    rejected.sort(key=lambda r: r["t_start"])
    return events, dict(forward=[float(x) for x in fwd], stance=st, arm_length_m=arm_length(xyz, lead, J),
                        quality_flags=flags, rejected=rejected)


def classify(hand, d):
    """Deterministic rule classifier from actions.yaml. Returns (label, family, confidence)."""
    scores = {}
    for fam, spec in CFG["families"].items():
        ok = eval(spec["rule"], {}, dict(d))  # rules are our own config, not user input
        # soft score: how far inside the rule thresholds the descriptor is
        if fam == "straight":
            s = (d["elbow_peak_deg"] - 150) / 30
        elif fam == "hook":
            s = min(d["lat"] - 0.40, (150 - d["elbow_peak_deg"]) / 60)
        else:
            s = min(d["up"] - 0.45, (150 - d["elbow_peak_deg"]) / 60)
        scores[fam] = (ok, s)
    passing = [(s, f) for f, (ok, s) in scores.items() if ok]
    if passing:
        s, fam = max(passing)
        conf = float(np.clip(0.6 + s, 0.5, 0.99))
    else:  # nearest family, low confidence -> candidate for Claude / user review
        s, fam = max((s, f) for f, (ok, s) in scores.items())
        conf = float(np.clip(0.45 + s, 0.05, 0.49))
    label = next(k for k, v in CFG["actions"].items() if v["hand"] == hand and v["family"] == fam)
    return label, fam, round(conf, 2)


def combinations(events, max_gap_ms=None, min_len=None):
    """Group punches into combinations by time gaps. Returns list of dicts."""
    c = CFG["combinations"]
    max_gap = (max_gap_ms or c["max_gap_ms"]) / 1000
    min_len = min_len or c["min_length"]
    groups, cur = [], []
    for i, ev in enumerate(events):
        if cur and ev["t_start"] - events[cur[-1]]["t_end"] > max_gap:
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        if len(g) < min_len:
            continue
        evs = [events[i] for i in g]
        gaps = [round((b["t_peak"] - a["t_peak"]) * 1000) for a, b in zip(evs, evs[1:])]
        out.append(dict(tokens="-".join(e["token"] for e in evs), idx=g, gaps_ms=gaps,
                        t_start=evs[0]["t_start"], t_end=evs[-1]["t_end"]))
    return out
