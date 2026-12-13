"""Kinematic feature store: every named point, in relation to the others, with derivatives over time.

Per person and frame (one table per clip, columns named, saved as compressed npz + JSON column index):
  pos.<point>.{x,y,z}            position in the BODY frame: origin = pelvis centre, axes = body heading
                                 (x = right, y = up, z = forward). Camera and travel through the room removed.
  world.<point>.{x,y,z}          position in the room (for footwork, distance covered)
  rel.<a>><b>.{x,y,z,d}          vector a->b in the body frame + distance, for anatomically meaningful pairs:
                                 kinematic chains (fist->elbow->shoulder->sternum->pelvis, toe->heel->ankle->knee->hip),
                                 cross-body (fist->chin, fist->opposite shoulder, elbow->ribs, chin->sternum ...),
                                 left/right counterparts (fist L<->R, foot L<->R, shoulder L<->R)
  ang.<a>-<b>-<c>                angle at b (deg)
  seg.<a>><b>.{yaw,pitch}        segment orientation in the body frame (deg)
  rot.{pelvis,chest,head}.yaw    rotation of body parts in the ROOM (deg) - chest-pelvis separation etc.
  vel.* / acc.* / jerk.*         time derivatives (per second) of pos.*, rel.*.d and ang.* (Savitzky-Golay)
Any other pair is computable on demand from pos.* (all points are stored), so pattern mining can use everything.

  python -m ma.features <clip>      -> out/<clip>/features_<role>.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent

CHAINS = [["{s}_fist", "{s}_wrist", "{s}_elbow", "{s}_shoulder", "m_{s}_acromion", "m_sternum_notch"],
          ["m_sternum_notch", "neck", "m_chin"], ["m_sternum_notch", "m_navel", "pelvis"],
          ["{s}_big_toe", "{s}_heel", "{s}_ankle", "{s}_knee", "{s}_hip", "pelvis"],
          ["m_{s}_scapula", "m_{s}_acromion"], ["m_{s}_hip_lat", "m_{s}_iliac_crest"]]
CROSS = [("{s}_fist", "m_chin"), ("{s}_fist", "m_{o}_acromion"), ("{s}_fist", "m_sternum_notch"), ("{s}_fist", "pelvis"),
         ("{s}_elbow", "m_{s}_hip_lat"), ("m_chin", "m_sternum_notch"), ("m_chin", "m_{s}_acromion"),
         ("{s}_fist", "{o}_fist"), ("{s}_heel", "{o}_heel"), ("m_{s}_acromion", "m_{o}_acromion"),
         ("m_{s}_hip_lat", "m_{o}_hip_lat"), ("nose", "pelvis"), ("{s}_knee", "{s}_big_toe")]
ANGLES = [("{s}_shoulder", "{s}_elbow", "{s}_wrist"), ("{s}_elbow", "{s}_shoulder", "{s}_hip"),
          ("{s}_hip", "{s}_knee", "{s}_ankle"), ("{s}_shoulder", "{s}_hip", "{s}_knee"),
          ("{s}_knee", "{s}_ankle", "{s}_big_toe"), ("m_sternum_notch", "m_{s}_acromion", "{s}_elbow")]


def _expand(tmpl):
    out = []
    for s, o in (("l", "r"), ("r", "l")):
        out.append(tmpl.format(s=s, o=o) if isinstance(tmpl, str) else tuple(x.format(s=s, o=o) for x in tmpl))
    return list(dict.fromkeys(out))


def body_frame(X, J):
    """Rotation (N,3,3) world->body and pelvis origin (N,3). Heading from hips + chest (robust to twisting)."""
    pel = (X[:, J["l_hip"]] + X[:, J["r_hip"]]) / 2
    right = (X[:, J["r_hip"]] - X[:, J["l_hip"]]) + (X[:, J["r_shoulder"]] - X[:, J["l_shoulder"]])
    right[:, 1] = 0
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-9)
    up = np.tile([0.0, 1.0, 0.0], (len(X), 1))
    fwd = np.cross(right, up)
    R = np.stack([right, up, fwd], 1)            # rows = body axes in world coords
    return R, pel


def build(X, names, fps):
    """X (N,K,3) world positions (Y up), names (K). Returns (matrix (N,C) float32, columns list)."""
    J = {n: i for i, n in enumerate(names)}
    for s, alias in (("l", "l_hand_9"), ("r", "r_hand_9")):      # MHR70: fist = middle-finger knuckle
        if f"{s}_fist" not in J and alias in J:
            J[f"{s}_fist"] = J[alias]
    X = np.concatenate([X, ((X[:, J["l_hip"]] + X[:, J["r_hip"]]) / 2)[:, None]], 1)
    J["pelvis"] = X.shape[1] - 1
    names = list(names) + ["pelvis"]
    R, pel = body_frame(X, J)
    B = np.einsum("nij,nkj->nki", R, X - pel[:, None])          # body-frame positions
    cols, data = [], []

    def add(name, v):
        cols.append(name)
        data.append(v.astype(np.float32))
    for n, k in J.items():
        for a, c in enumerate("xyz"):
            add(f"pos.{n}.{c}", B[:, k, a])
            add(f"world.{n}.{c}", X[:, k, a])
    pairs = []
    for ch in CHAINS:
        for tmpl in ([ch] if "{s}" not in "".join(ch) else [[c for c in ch]]):
            for s in ("l", "r"):
                seq = [c.format(s=s) for c in tmpl]
                pairs += [(a, b) for a, b in zip(seq, seq[1:])]
    for tm in CROSS:
        pairs += _expand(tm)
    pairs = [p for p in dict.fromkeys(pairs) if p[0] in J and p[1] in J]
    for a, b in pairs:
        v = B[:, J[b]] - B[:, J[a]]
        for i, c in enumerate("xyz"):
            add(f"rel.{a}>{b}.{c}", v[:, i])
        d = np.linalg.norm(v, axis=1)
        add(f"rel.{a}>{b}.d", d)
        add(f"seg.{a}>{b}.yaw", np.degrees(np.arctan2(v[:, 0], v[:, 2])))
        add(f"seg.{a}>{b}.pitch", np.degrees(np.arctan2(v[:, 1], np.hypot(v[:, 0], v[:, 2]))))
    tri = [t for tm in ANGLES for t in _expand(tm) if all(x in J for x in t)]
    for a, b, c in tri:
        u, w = X[:, J[a]] - X[:, J[b]], X[:, J[c]] - X[:, J[b]]
        cos = (u * w).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-9)
        add(f"ang.{a}-{b}-{c}", np.degrees(np.arccos(np.clip(cos, -1, 1))))
    for part, (l, r) in {"pelvis": ("l_hip", "r_hip"), "chest": ("l_shoulder", "r_shoulder"),
                         "head": ("m_l_temple", "m_r_temple")}.items():
        if l in J and r in J:
            v = X[:, J[r]] - X[:, J[l]]
            add(f"rot.{part}.yaw", np.degrees(np.unwrap(np.arctan2(-v[:, 2], v[:, 0]))))
    M = np.stack(data, 1)
    # derivatives of body-frame positions, distances, angles, rotations
    n = len(M)
    w = min(max(5, int(0.1 * fps) | 1), n - (1 - n % 2)) if n >= 5 else 0
    der_idx = [i for i, c in enumerate(cols) if c.startswith(("pos.", "ang.", "rot.")) or c.endswith(".d")]
    if w:
        D = M[:, der_idx]
        for order, tag in ((1, "vel"), (2, "acc"), (3, "jerk")):
            if order < min(4, w):
                Dd = savgol_filter(D, w, min(3, w - 1), deriv=order, delta=1 / fps, axis=0)
                M = np.concatenate([M, Dd.astype(np.float32)], 1)
                cols += [f"{tag}.{cols[i]}" for i in der_idx]
    return M, cols


def save(clip, role="athlete"):
    d = json.loads((ROOT / "viewer" / "data" / f"{clip}.json").read_text(encoding="utf-8"))
    p = next(q for q in d["people"] if q["role"] == role)
    M, cols = build(np.array(p["kp3d"]), d["kp_names"], d["fps"])
    out = ROOT / "out" / clip / f"features_{role}.npz"
    np.savez_compressed(out, data=M, frames=np.array(p["frames"]), fps=d["fps"])
    out.with_suffix(".columns.json").write_text(json.dumps(cols), encoding="utf-8")
    return out, M.shape


def load(clip, role="athlete"):
    """-> (pandas DataFrame indexed by frame)"""
    import pandas as pd
    z = np.load(ROOT / "out" / clip / f"features_{role}.npz")
    cols = json.loads((ROOT / "out" / clip / f"features_{role}.columns.json").read_text(encoding="utf-8"))
    return pd.DataFrame(z["data"], index=z["frames"], columns=cols)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(save(c))
