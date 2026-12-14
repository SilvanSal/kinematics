"""Measure the geometry chain after every step, so no step silently breaks what an earlier one got right.

Per fighter: (1) video match = median pixel distance between the 3D joints projected into the frame and the 2D
detections; (2) standing-foot slide (m/s, foot that stays lowest); (3) body overlap between the two fighters.
Works on the camera-frame arrays (kp3d_cam) that every step keeps in sync with the world arrays.
"""
import numpy as np

from . import collide

COCO_MHR = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]   # MHR70 index of each COCO keypoint


def reproj(s, cam, tracks, tid, k=1.0):
    tr = tracks[tid]
    tf = {int(f): i for i, f in enumerate(tr["frames"])}
    e = []
    for i, f in enumerate(np.asarray(s["frames"]).astype(int)):
        if f not in tf or i % 3:
            continue
        X = s["kp3d_cam"][i][COCO_MHR] @ cam["R"][f]           # reference camera -> frame camera
        F = cam["focal"] * k * cam["zoom"][f]
        uv = np.stack([cam["w"] / 2 + F * X[:, 0] / X[:, 2], cam["h"] / 2 + F * X[:, 1] / X[:, 2]], 1)
        det = tr["kp"][tf[f]]
        m = det[:, 2] > 0.5
        if m.any():
            e.append(np.median(np.linalg.norm(uv[m] - det[m, :2], axis=1)))
    return float(np.median(e)) if e else float("nan")


def slide(s, fps, K):
    k = s["kp3d"]
    fl = k[:, [K["l_heel"], K["l_big_toe"]]].mean(1)
    fr = k[:, [K["r_heel"], K["r_big_toe"]]].mean(1)
    low = np.where(fl[:, 1] <= fr[:, 1], 0, 1)
    v = []
    for i in range(1, len(k)):
        if low[i] == low[i - 1]:
            f = fl if low[i] == 0 else fr
            v.append(np.linalg.norm((f[i] - f[i - 1])[[0, 2]]) * fps)
    return float(np.median(v)) if v else float("nan")


def flying(s, K, thr=0.03):
    """Share of planted-foot frames (footprint shown) where that foot hangs more than thr above the canvas."""
    c = s.get("contacts")
    if c is None or not s.get("in_ring"):
        return float("nan")
    c = np.asarray(c, bool).reshape(len(s["kp3d"]), -1)
    k = s["kp3d"]
    out = []
    for j, q in enumerate("lr"):
        h = np.minimum(k[:, K[f"{q}_heel"], 1], k[:, K[f"{q}_big_toe"], 1])
        out.append(h[c[:, j]])
    h = np.concatenate(out)
    return float(np.mean(h > thr)) if len(h) else float("nan")


def outside(s, K, ropes=3.05):
    """Share of frames with a foot outside the ropes."""
    if not s.get("in_ring"):
        return float("nan")
    soles = [K[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe")]
    xz = np.abs(s["kp3d"][:, soles][..., [0, 2]])
    return float(np.mean((xz > ropes * s.get("ring_scale", 1.0)).any(axis=(1, 2))))


def overlap(sk, tids, K):
    if len(tids) != 2:
        return None
    a, b = tids
    fa = {int(f): i for i, f in enumerate(sk[a]["frames"])}
    fb = {int(f): i for i, f in enumerate(sk[b]["frames"])}
    com = sorted(set(fa) & set(fb))
    if not com:
        return None
    pen, _ = collide.penetration(collide.points(sk[a]["kp3d"][[fa[f] for f in com]], K),
                                 collide.points(sk[b]["kp3d"][[fb[f] for f in com]], K))
    return int((pen > 0.02).sum()), len(com)


def report(stage, sk, tids, cam, tracks, fps, log=True):
    from .pose3d_sam import K
    out = {}
    for t in tids:
        s = sk[t]
        out[t] = dict(video_px=reproj(s, cam, tracks, t, s.get("lens_k", 1.0)), slide=slide(s, fps, K),
                      flying=flying(s, K), outside=outside(s, K))
    ov = overlap(sk, tids, K)
    for t in tids:                    # below the floor (any body point) and head jitter, for the benchmark
        k = np.asarray(sk[t]["kp3d"])[:, :70]
        low = k[:, :, 1].min(1)
        out[t]["below_floor_share"] = float(np.mean(low < -0.01))
        out[t]["below_floor_max_cm"] = float(max(0.0, -low.min()) * 100)
        h = (k[:, K["l_ear"]] + k[:, K["r_ear"]]) / 2
        out[t]["head_jitter"] = float(np.median(np.linalg.norm(h[2:] - 2 * h[1:-1] + h[:-2], axis=1)) * fps * fps) \
            if len(h) > 2 else float("nan")
    if ov:
        out["_overlap"] = list(ov)
    if log:
        print(f"      chain check after {stage:<22}: " + " | ".join(
            f"{t}: video {v['video_px']:.0f} px, slide {v['slide']:.2f} m/s"
            + ("" if np.isnan(v["flying"]) else f", planted foot in the air {v['flying']:.0%}, outside ropes {v['outside']:.0%}")
            for t, v in out.items() if t != "_overlap")
              + (f" | overlap {ov[0]}/{ov[1]} frames" if ov else ""))
    return out


def project_all(s, cam, every=1):
    """Final 3D points projected into every frame of the video (pixels / image size), for the overlay on the video."""
    if "kp3d_cam" not in s:
        return None
    fr = np.asarray(s["frames"]).astype(int)
    k = s.get("lens_k", 1.0)
    out = []
    for i, f in enumerate(fr):
        X = s["kp3d_cam"][i][:70] @ cam["R"][f]
        F = cam["focal"] * k * cam["zoom"][f]
        z = np.clip(X[:, 2], 0.1, None)
        uv = np.stack([(cam["w"] / 2 + F * X[:, 0] / z) / cam["w"], (cam["h"] / 2 + F * X[:, 1] / z) / cam["h"]], 1)
        out.append(np.round(uv, 4).tolist())
    return out
