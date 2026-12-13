"""Body volumes must not pass through each other (two fighters).

Each body is a set of capsules (segment + radius) from its keypoints: torso, head, upper arms, forearms, gloves,
thighs, shins. Penetration = (sum of radii) - (distance between the two segments).
"""
import numpy as np

# (name, joint a, joint b, radius m); a == b -> sphere
CAPSULES = [
    ("torso", "pelvis", "neck", 0.15), ("head", "head", "head", 0.11),
    ("l_uparm", "l_shoulder", "l_elbow", 0.055), ("r_uparm", "r_shoulder", "r_elbow", 0.055),
    ("l_forearm", "l_elbow", "l_wrist", 0.045), ("r_forearm", "r_elbow", "r_wrist", 0.045),
    ("l_glove", "l_fist", "l_fist", 0.065), ("r_glove", "r_fist", "r_fist", 0.065),
    ("l_thigh", "l_hip", "l_knee", 0.08), ("r_thigh", "r_hip", "r_knee", 0.08),
    ("l_shin", "l_knee", "l_ankle", 0.055), ("r_shin", "r_knee", "r_ankle", 0.055),
]


def points(k, J):
    """Named points (N, 3) from keypoints k (N, J, 3)."""
    g = lambda n: k[:, J[n]]
    P = {n: g(n) for n in ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
                           "l_knee", "r_knee", "l_ankle", "r_ankle")}
    P["pelvis"] = (g("l_hip") + g("r_hip")) / 2
    P["neck"] = (g("l_shoulder") + g("r_shoulder")) / 2
    P["head"] = (g("l_ear") + g("r_ear")) / 2
    for s in "lr":
        P[f"{s}_fist"] = g(f"{s}_fist") if f"{s}_fist" in J else g(f"{s}_wrist")
    return P


def seg_dist(a0, a1, b0, b1):
    """Closest distance between segments; any leading shape (broadcast), last axis = xyz."""
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = (d1 * d1).sum(-1); e = (d2 * d2).sum(-1); f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1); b = (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(den > 1e-9, np.clip((b * f - c * e) / np.maximum(den, 1e-9), 0, 1), 0.0)
    t = np.where(e > 1e-9, (b * s + f) / np.maximum(e, 1e-9), 0.0)
    s = np.where(t < 0, np.where(a > 1e-9, np.clip(-c / np.maximum(a, 1e-9), 0, 1), 0), s)
    s = np.where(t > 1, np.where(a > 1e-9, np.clip((b - c) / np.maximum(a, 1e-9), 0, 1), 0), s)
    t = np.clip(t, 0, 1)
    return np.linalg.norm((a0 + d1 * s[..., None]) - (b0 + d2 * t[..., None]), axis=-1)


def penetration(PA, PB):
    """Per frame: deepest penetration (m, >0 = overlap) and the capsule pair."""
    n = len(next(iter(PA.values())))
    best, pair = np.full(n, -np.inf), np.empty(n, object)
    for na, a0, a1, ra in CAPSULES:
        for nb, b0, b1, rb in CAPSULES:
            pen = ra + rb - seg_dist(PA[a0], PA[a1], PB[b0], PB[b1])
            m = pen > best
            best[m] = pen[m]
            pair[m] = f"{na}-{nb}"
    return best, pair


def _frame_arrays(P, i):
    a0 = np.stack([P[c[1]][i] for c in CAPSULES])
    a1 = np.stack([P[c[2]][i] for c in CAPSULES])
    return a0, a1


_R = np.array([c[3] for c in CAPSULES])
_RR = _R[:, None] + _R[None, :]


def _pen_frame(FA, FB, dA, dB, tol):
    (a0, a1), (b0, b1) = FA, FB
    d = seg_dist((a0 + dA)[:, None], (a1 + dA)[:, None], (b0 + dB)[None], (b1 + dB)[None])
    return (_RR - d - tol).ravel()


def _resolve_once(kA, kB, J, camA, camB, fps, tol=0.01, w_lat=10.0, log=False):
    """Per frame: smallest horizontal shift of both fighters so their volumes do not overlap.
    Moving a fighter along the camera's line of sight barely changes the image (cheap); sideways is visible
    (w_lat times more expensive). Returns shifts (N, 3) for A and B; frames must already be matched (same N).
    camA/camB: camera position seen from each fighter's pelvis (ring coords)."""
    from scipy.optimize import minimize
    from scipy.ndimage import gaussian_filter1d
    PA, PB = points(kA, J), points(kB, J)
    n = len(kA)
    pen0, _ = penetration(PA, PB)
    dA, dB = np.zeros((n, 3)), np.zeros((n, 3))

    def basis(P, cam):
        u = (cam - P)[[0, 2]]
        u /= np.linalg.norm(u) + 1e-9
        return u, np.array([-u[1], u[0]])

    for i in np.flatnonzero(pen0 > tol):
        FA, FB = _frame_arrays(PA, i), _frame_arrays(PB, i)
        uA, vA = basis(PA["pelvis"][i], camA)
        uB, vB = basis(PB["pelvis"][i], camB)

        def shifts(x):
            a = x[0] * uA + x[1] * vA
            b = x[2] * uB + x[3] * vB
            return np.array([a[0], 0, a[1]]), np.array([b[0], 0, b[1]])

        def f(x):
            a, b = shifts(x)
            p = np.maximum(_pen_frame(FA, FB, a, b, tol), 0)
            return 1e4 * (p ** 2).sum() + x[0] ** 2 + x[2] ** 2 + w_lat * (x[1] ** 2 + x[3] ** 2)

        r = minimize(f, np.zeros(4), method="Powell", options={"xtol": 1e-3, "ftol": 1e-6, "maxfev": 2000})
        dA[i], dB[i] = shifts(r.x)
    # smooth in time (a shift must not pop in for one frame), then make sure the overlap stays resolved
    sA = gaussian_filter1d(dA, sigma=max(1.0, 0.05 * fps), axis=0)
    sB = gaussian_filter1d(dB, sigma=max(1.0, 0.05 * fps), axis=0)
    big = lambda d, s: np.where(np.linalg.norm(d, axis=1, keepdims=True) > np.linalg.norm(s, axis=1, keepdims=True), d, s)
    dA, dB = big(dA, sA), big(dB, sB)
    PA2 = {k: v + dA for k, v in PA.items()}
    PB2 = {k: v + dB for k, v in PB.items()}
    pen1, _ = penetration(PA2, PB2)
    if log:
        print(f"      body volumes: overlap > {tol * 100:.0f} cm in {(pen0 > tol).sum()} frames (max {pen0.max() * 100:.0f} cm)"
              f" -> {(pen1 > tol + 0.01).sum()} frames (max {pen1.max() * 100:.0f} cm); shifts median "
              f"{np.median(np.linalg.norm(np.r_[dA, dB], axis=1)[np.linalg.norm(np.r_[dA, dB], axis=1) > 0]) * 100 if (pen0 > tol).any() else 0:.0f} cm")
    return dA, dB


def resolve(kA, kB, J, camA, camB, fps, tol=0.01, w_lat=10.0, passes=3, log=True):
    """Repeat the per-frame correction until no overlap is left (blending in time can leave a few)."""
    dA, dB = np.zeros((len(kA), 3)), np.zeros((len(kB), 3))
    pen0, _ = penetration(points(kA, J), points(kB, J))
    for _ in range(passes):
        a, b = _resolve_once(kA + dA[:, None], kB + dB[:, None], J, camA, camB, fps, tol, w_lat)
        dA, dB = dA + a, dB + b
        pen, _ = penetration(points(kA + dA[:, None], J), points(kB + dB[:, None], J))
        if (pen > tol + 0.005).sum() == 0:
            break
    if log:
        m = np.linalg.norm(np.r_[dA, dB], axis=1)
        print(f"      body volumes: overlap > {tol * 100:.0f} cm in {(pen0 > tol).sum()} frames (max {pen0.max() * 100:.0f} cm)"
              f" -> {(pen > tol + 0.005).sum()} frames (max {max(pen.max(), 0) * 100:.0f} cm); shift median "
              f"{np.median(m[m > 1e-4]) * 100 if (m > 1e-4).any() else 0:.0f} cm, max {m.max() * 100:.0f} cm")
    return dA, dB
