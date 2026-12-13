"""Peak-preserving smoothing of the final geometry (One-Euro filter, Casiez et al. CHI 2012).

Strong smoothing while a point moves slowly or only jitters, almost none while it moves fast (the end of a jab,
a sudden change of direction), so peaks survive. Run forward AND backward (zero phase: no delay). Applied once,
after the joint fit, to everything that is analysed and shown (same motion in numbers and in the viewer).
"""
import numpy as np


def _alpha(cutoff, fps):
    tau = 1.0 / (2 * np.pi * cutoff)
    return 1.0 / (1.0 + tau * fps)


def one_euro(x, fps, min_cutoff=1.5, beta=0.5, d_cutoff=1.0):
    """x (N, D): one point's track. Cutoff adapts to this point's own speed."""
    out = np.empty_like(x)
    out[0] = x[0]
    dx = np.zeros(x.shape[1])
    ad = _alpha(d_cutoff, fps)
    for i in range(1, len(x)):
        dx = ad * (x[i] - out[i - 1]) * fps + (1 - ad) * dx
        a = _alpha(min_cutoff + beta * np.linalg.norm(dx), fps)
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def zero_phase(x, fps, **kw):
    f = one_euro(x, fps, **kw)
    return one_euro(f[::-1], fps, **kw)[::-1]


def body(X, fps, min_cutoff=1.0, beta=3.0, d_cutoff=1.0):
    """X (N, J, 3): ONE adaptive cutoff per frame for the whole body, driven by its fastest point: during a punch
    the whole body is barely smoothed (peaks survive), in calm phases strongly (no jitter). Same filter for all
    points of a frame, so limbs stay consistent. Forward + backward (zero phase)."""
    if len(X) < 5:
        return X

    def run(X):
        out = X.copy()
        dx = np.zeros_like(X[0])
        ad = _alpha(d_cutoff, fps)
        for i in range(1, len(X)):
            dx = ad * (X[i] - out[i - 1]) * fps + (1 - ad) * dx
            a = _alpha(min_cutoff + beta * np.linalg.norm(dx, axis=-1).max(), fps)
            out[i] = a * X[i] + (1 - a) * out[i - 1]
        return out
    return run(run(X)[::-1])[::-1]


# limb chains (MHR70): child keeps its fixed distance to its parent after smoothing
CHAINS = [("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
          ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle")]


def restore_bones(X, ref, K):
    """Put each chain child back at its original segment length (median of ref), keeping the smoothed direction.
    Points below the child (hand, foot points) move with it."""
    X = X.copy()
    below = {"l_wrist": [n for n in K if n.startswith("l_hand_")], "r_wrist": [n for n in K if n.startswith("r_hand_")],
             "l_ankle": ["l_heel", "l_big_toe", "l_small_toe"], "r_ankle": ["r_heel", "r_big_toe", "r_small_toe"]}
    below["l_elbow"] = ["l_wrist"] + below["l_wrist"]
    below["r_elbow"] = ["r_wrist"] + below["r_wrist"]
    below["l_knee"] = ["l_ankle"] + below["l_ankle"]
    below["r_knee"] = ["r_ankle"] + below["r_ankle"]
    for a, b in CHAINS:
        ia, ib = K[a], K[b]
        L = np.median(np.linalg.norm(ref[:, ib] - ref[:, ia], axis=1))
        v = X[:, ib] - X[:, ia]
        new = X[:, ia] + v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9) * L
        d = new - X[:, ib]
        X[:, ib] = new
        for n in below.get(b, []):
            if n in K and n != b:
                X[:, K[n]] += d
    return X


def points(X, fps, **kw):
    """X (N, J, 3): every point filtered on its own (a fist's speed must not change the knee's filter)."""
    if len(X) < 5:
        return X
    return np.stack([zero_phase(X[:, j], fps, **kw) for j in range(X.shape[1])], 1)


def apply(s, fps, log=True, **kw):
    """Smooth world and camera-frame point sets of one fighter consistently."""
    from .pose3d_sam import K
    before = s["kp3d"].copy()
    # keypoints + landmarks + joints in ONE array so every point gets the same per-frame filter
    keys = [k for k in ("kp3d", "markers", "joints") if k in s and s[k] is not None and np.ndim(s[k]) == 3]
    sizes = [s[k].shape[1] for k in keys]
    Y = body(np.concatenate([np.asarray(s[k], float) for k in keys], 1), fps, **kw)
    parts = np.split(Y, np.cumsum(sizes)[:-1], axis=1)
    for k, v in zip(keys, parts):
        s[k] = v
    s["kp3d"] = restore_bones(s["kp3d"], before, K)
    s["xyz"] = s["kp3d"]
    if "ring_M" in s:                                   # camera-frame copies derived from the world arrays
        from .camcomp import TO_UP
        M, o = np.asarray(s["ring_M"]), np.asarray(s["ring_o"])
        for wk, ck in (("kp3d", "kp3d_cam"), ("joints", "joints_cam"), ("markers", "markers_cam")):
            if wk in s and ck in s:
                s[ck] = ((s[wk] - o) @ M) * TO_UP
    s["smoothed"] = "one-euro"
    if log:
        sp = lambda X, j: np.linalg.norm(np.diff(X[:, j], axis=0), axis=1) * fps
        acc = lambda X: np.median(np.linalg.norm(X[2:] - 2 * X[1:-1] + X[:-2], axis=-1)) * fps * fps
        pk_b = max(np.percentile(sp(before, K[f"{q}_fist"]), 99) for q in "lr")
        pk_a = max(np.percentile(sp(s["kp3d"], K[f"{q}_fist"]), 99) for q in "lr")
        print(f"      peak-preserving smoothing: jitter (median joint accel.) {acc(before):.0f} -> {acc(s['kp3d']):.0f} m/s^2, "
              f"fist peak speed (p99) {pk_b:.1f} -> {pk_a:.1f} m/s")
