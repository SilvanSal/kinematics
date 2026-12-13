"""Map slow-motion close-ups / replays onto the live footage (same action, different camera + speed).

Each frame is described by VIEW-INVARIANT body features (from the 3D skeleton): joint angles and the positions of
fists, elbows, knees and feet relative to the pelvis, rotated into the body's own heading frame. Camera angle,
zoom and position therefore don't matter. For every candidate slow-motion factor s, the replay features are
resampled to the live frame rate and slid along the live sequence; the best (offset, factor) minimises a robust
feature distance. Result: each replay frame gets a time on the live timeline, so a punch seen in a 4x replay
contributes 4x more samples to the analysis of that exact moment (e.g. a knockout).
"""
import numpy as np

ANG = [("l_shoulder", "l_elbow", "l_wrist"), ("r_shoulder", "r_elbow", "r_wrist"), ("l_hip", "l_knee", "l_ankle"),
       ("r_hip", "r_knee", "r_ankle"), ("l_elbow", "l_shoulder", "l_hip"), ("r_elbow", "r_shoulder", "r_hip"),
       ("l_shoulder", "l_hip", "l_knee"), ("r_shoulder", "r_hip", "r_knee")]
PTS = ["l_wrist", "r_wrist", "l_elbow", "r_elbow", "l_knee", "r_knee", "l_ankle", "r_ankle", "nose"]


def features(X, J):
    """X (N, K, 3) metres, Y up. Returns (N, F) view-invariant features."""
    pel = (X[:, J["l_hip"]] + X[:, J["r_hip"]]) / 2
    hipv = X[:, J["r_hip"]] - X[:, J["l_hip"]]
    yaw = np.arctan2(hipv[:, 2], hipv[:, 0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    scale = np.median(np.linalg.norm((X[:, J["l_shoulder"]] + X[:, J["r_shoulder"]]) / 2 - pel, axis=1))
    rel = []
    for n in PTS:
        d = (X[:, J[n]] - pel) / scale
        rel.append(np.stack([c * d[:, 0] - s * d[:, 2], d[:, 1], s * d[:, 0] + c * d[:, 2]], 1))
    ang = []
    for a, b, cc in ANG:
        u, v = X[:, J[a]] - X[:, J[b]], X[:, J[cc]] - X[:, J[b]]
        cosv = (u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-9)
        ang.append(np.arccos(np.clip(cosv, -1, 1))[:, None])
    # torso units and radians are already comparable across clips/cameras: no per-clip normalisation
    # (a short replay would otherwise be scaled differently from the full live clip)
    return np.concatenate(rel + ang, axis=1)


def _resample(F, factor):
    """Replay at `factor` x slow motion -> features at the live frame rate (every `factor`-th replay frame)."""
    t_src = np.arange(len(F))
    t_new = np.arange(0, len(F) - 1, factor)
    return np.stack([np.interp(t_new, t_src, F[:, k]) for k in range(F.shape[1])], 1)


def match(F_live, F_replay, fps_live, fps_replay, factors=None):
    """Returns dict(offset_frame, factor, cost, ranking) - offset in live frames where the replay starts."""
    rate = fps_replay / fps_live                    # replay frames per live frame at real time
    factors = factors if factors is not None else np.arange(1.0, 8.01, 0.25)
    results = []
    for s in factors:
        R = _resample(F_replay, s * rate)
        m = len(R)
        if m < 4 or m > len(F_live):
            continue
        best = (np.inf, 0)
        for off in range(0, len(F_live) - m + 1):
            d = np.abs(F_live[off:off + m] - R)                 # robust (L1 + trimmed)
            cost = np.mean(np.sort(d.mean(1))[: max(3, int(0.8 * m))])
            if cost < best[0]:
                best = (cost, off)
        results.append(dict(factor=float(s), offset_frame=int(best[1]), cost=float(best[0]), n=m))
    results.sort(key=lambda r: r["cost"])
    top = results[0] if results else None
    if top:
        second = next((r for r in results if abs(r["offset_frame"] - top["offset_frame"]) > 5), None)
        top["confidence"] = round(1 - top["cost"] / second["cost"], 2) if second else None
    return dict(best=top, ranking=results[:5])


def map_times(best, n_replay, fps_live, fps_replay):
    """Live time (s) for every replay frame."""
    rate = fps_replay / fps_live
    return best["offset_frame"] / fps_live + np.arange(n_replay) / (best["factor"] * rate) / fps_live
