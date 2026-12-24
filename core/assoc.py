"""Which fighter does a body in the picture belong to?

When one fighter hides the other or one leaves the picture, the network draws the same person twice, once under each name.
One body belongs to one fighter: the one who was there just before and just after. The other one is "not seen" then.
"""
import numpy as np

SAME = .10              # the points of both fighters lie closer than this (part of the body height): one person drawn twice
SHORT = 5               # frames; shorter stretches are a passing overlap, no reason to doubt the names around them
JOIN = 10               # frames; shorter breaks inside such a stretch count as part of it


def pixels(raw, centre):
    """The network's points in the picture, {frame: (70,2)}."""
    X = raw["kp3d"].astype(float) + raw["cam_t"][:, None]
    uv = centre + np.ravel(raw["focal"])[:, None, None] * X[..., :2] / X[..., 2:]
    return {int(f): u for f, u in zip(raw["frames"], uv)}


def apart(p, q):
    """Median distance of the same points, as a part of the body height."""
    return np.median(np.linalg.norm(p - q, axis=-1)) / max(np.ptp(p[:, 1]), np.ptp(q[:, 1]), 1)


def stretches(P):
    """Runs of frames in which both names lie on one person: [(first, last)]."""
    same = np.array([f for f in sorted(P[0].keys() & P[1].keys()) if apart(P[0][f], P[1][f]) < SAME])
    return [(int(r[0]), int(r[-1])) for r in np.split(same, np.nonzero(np.diff(same) > JOIN)[0] + 1)] if len(same) else []


def owner(P, edge, step):
    """Whose body it is, seen from one end of a stretch: the name that lies nearest just outside. None if that is not clear."""
    near = [f for f in range(edge + step, edge + step * (JOIN + 1), step) if f in P[0] and f in P[1]]
    if not near:
        return None
    body = (P[0][edge] + P[1][edge]) / 2
    d = [apart(body, p[near[0]]) for p in P]
    return int(d[1] < d[0]) if min(d) < .4 * max(d) else None


def swap(tables, a, b):
    """Exchanges the entries of two {frame: value} tables for frames a..b."""
    for f in range(a, b + 1):
        x, y = tables[0].pop(f, None), tables[1].pop(f, None)
        if x is not None:
            tables[1][f] = x
        if y is not None:
            tables[0][f] = y


def one_body_each(raws, keypoints, centre):
    """raws: network output of both fighters; keypoints: per fighter {frame: (17,3)} of the 2D detector.
    Every body goes to one fighter only. If the names are exchanged after such a stretch (the tracker went on with the wrong
    one), the shorter side is named again like the longer one.
    -> raws, keypoints, notes [(first frame, last frame, text)]."""
    keypoints, notes = [dict(k) for k in keypoints], []
    row = [{int(f): (i, n) for n, f in enumerate(r["frames"])} for i, r in enumerate(raws)]      # where the data lies
    P = [pixels(r, centre) for r in raws]
    runs = stretches(P)
    first, last = min(min(p) for p in P), max(max(p) for p in P)
    for n, (a, b) in enumerate(runs):
        before = (runs[n - 1][1] + 1 if n else first, a - 1)
        after = (b + 1, runs[n + 1][0] - 1 if n + 1 < len(runs) else last)
        left, right = owner(P, a, -1), owner(P, b, 1)
        if left is not None and right is not None and left != right and b - a >= SHORT:
            start, stop = (first, a - 1) if before[1] - before[0] < after[1] - after[0] else (b + 1, last)
            for t in (row, P, keypoints):
                swap(t, start, stop)
            notes.append((start, stop, "names of the fighters exchanged"))
            left = right = left if start == b + 1 else right
        who = left if left is not None else right if right is not None else 0
        other = 1 - who
        for f in range(a, b + 1):
            body = P[who].get(f)
            row[other].pop(f, None), P[other].pop(f, None)
            k = keypoints[other].get(f)
            if k is not None and body is not None:
                sure = k[k[:, 2] > .3, :2]
                if not len(sure) or ((sure > body.min(0)) & (sure < body.max(0))).all(-1).mean() > .7:
                    del keypoints[other][f]                                        # inside the other fighter's body
        notes.append((a, b, f"one person under both names; fighter {other} is not seen"))
    out = []
    for t in row:
        f = sorted(t)
        out.append({k: np.stack([np.asarray(raws[t[g][0]][k])[t[g][1]] for g in f]) if k != "frames" else np.array(f)
                    for k, v in raws[0].items() if np.ndim(v) and len(v) == len(raws[0]["frames"])})
    return out, keypoints, notes
