"""Footwork & stance v1 (boxing): stance per frame, stance switches, steps (F/B/L/R), rear-heel pivots.

Works WITHOUT camera calibration: everything is measured relative to the body/feet, so it also runs on moving
broadcast cameras. With calibration (static camera) footprints give absolute step lengths in addition.
Signals: heels + big toes (MHR70 from SAM 3D Body, or MediaPipe heel/toe), forward = punch direction.
Taxonomy + signatures: sport_packs/boxing/actions.yaml -> footwork (draft, to be refined by the research step).
"""
import numpy as np
from scipy.signal import savgol_filter


def _odd(n):
    return max(5, int(n) | 1)


def _h(v):
    v = np.array(v, float)
    v[..., 1] = 0
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _runs(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if (not v or i == len(mask) - 1) and start is not None:
            out.append((start, i if v else i - 1))
            start = None
    return out


def analyse(sk, fps, forward, leg_len=None):
    """sk: person skeleton dict (xyz (N,J,3) metres Y-up, J name->index, frames). forward: (3,) punch direction."""
    X, J, frames = sk["xyz"], sk["J"], np.asarray(sk["frames"])
    n = len(X)
    if n < 10:
        return dict(events=[], stance=[], summary={})
    toe = "big_toe" if "l_big_toe" in J else "toe"
    w = min(_odd(0.15 * fps), n - (1 - n % 2))
    sm = lambda a: savgol_filter(a, w, 2, axis=0)
    heel = {s: sm(X[:, J[f"{s}_heel"]]) for s in "lr"}
    tip = {s: sm(X[:, J[f"{s}_{toe}"]]) for s in "lr"}
    foot = {s: (heel[s] + tip[s]) / 2 for s in "lr"}
    fwd = _h(forward)
    side = np.cross([0, 1.0, 0], fwd)
    if leg_len is None:
        leg_len = float(np.median(np.linalg.norm(X[:, J["l_hip"]] - X[:, J["l_knee"]], axis=1) +
                                  np.linalg.norm(X[:, J["l_knee"]] - X[:, J["l_ankle"]], axis=1)))

    # ---- stance per frame: which foot leads along the forward axis
    d = (foot["l"] - foot["r"]) @ fwd
    st = np.where(d > 0.05 * leg_len, "orthodox", np.where(d < -0.05 * leg_len, "southpaw", "square"))
    events = []
    # switches: stable change of stance (>= 0.3 s on both sides)
    lab = np.array([{"orthodox": 1, "southpaw": -1}.get(s, 0) for s in st])
    stable = []
    for a, b in _runs(lab != 0):
        if b - a + 1 >= 0.3 * fps:
            stable.append((a, b, lab[a]))
    for (a1, b1, s1), (a2, b2, s2) in zip(stable, stable[1:]):
        if s1 != s2:
            events.append(dict(kind="footwork", label="stance_switch", token="SW", frame_start=int(frames[b1]),
                               frame_end=int(frames[a2]), detail=f"{'orthodox' if s1 > 0 else 'southpaw'} -> "
                                                                  f"{'orthodox' if s2 > 0 else 'southpaw'}"))

    # ---- steps: a foot lifts (height above its local floor) and moves relative to the other foot
    floor = np.percentile(np.minimum(heel["l"][:, 1], heel["r"][:, 1]), 5)
    moves = []
    for s, o in (("l", "r"), ("r", "l")):
        rel = foot[s] - foot[o]                                  # relative to the other foot: camera-independent
        lift = np.minimum(heel[s][:, 1], tip[s][:, 1]) - floor
        vel = np.linalg.norm(np.gradient(rel[:, [0, 2]], axis=0), axis=1) * fps
        moving = (vel > 0.35) & (lift > 0.015)
        for a, b in _runs(moving):
            if (b - a + 1) < 0.08 * fps:
                continue
            a0, b0 = max(0, a - 1), min(n - 1, b + 1)
            disp = rel[b0] - rel[a0]
            dist = float(np.linalg.norm(disp[[0, 2]]))
            if dist < 0.08 or dist > 1.2 * leg_len:      # too small = sway; too large = left/right foot mix-up
                continue
            f_, l_ = float(disp @ fwd), float(disp @ side)
            lead = (st[a0] == "orthodox" and s == "l") or (st[a0] == "southpaw" and s == "r")
            moves.append(dict(foot=s, lead=lead, a=a0, b=b0, fwd=f_, lat=l_, dist=dist))
    moves.sort(key=lambda m: m["a"])
    # pair lead+rear moves in the same direction within 0.5 s into one step
    used = set()
    for i, m in enumerate(moves):
        if i in used:
            continue
        dirn = ("F" if m["fwd"] > 0 else "B") if abs(m["fwd"]) >= abs(m["lat"]) else ("L" if m["lat"] > 0 else "R")
        partner = None
        for k in range(i + 1, len(moves)):
            q = moves[k]
            if q["a"] - m["b"] > 0.5 * fps:
                break
            if q["foot"] != m["foot"] and k not in used:
                partner = k
                break
        b = moves[partner]["b"] if partner is not None else m["b"]
        if partner is not None:
            used.add(partner)
        label = {"F": "step_forward", "B": "step_back", "L": "step_lateral", "R": "step_lateral"}[dirn]
        events.append(dict(kind="footwork", label=label, token=dirn, frame_start=int(frames[m["a"]]),
                           frame_end=int(frames[b]), detail=f"{'lead' if m['lead'] else 'rear'} foot first, "
                                                            f"{m['dist'] * 100:.0f} cm (relative)"))

    # ---- pivots: rear heel swings sideways around a (nearly) still ball of the foot
    for s in "lr":
        rel_heel = heel[s] - tip[s]
        ang = np.degrees(np.unwrap(np.arctan2(rel_heel[:, 2], rel_heel[:, 0])))
        tip_v = np.linalg.norm(np.gradient(tip[s][:, [0, 2]], axis=0), axis=1) * fps
        dang = np.abs(np.gradient(ang)) * fps
        piv = (dang > 120) & (tip_v < 0.6)
        for a, b in _runs(piv):
            turn = float(abs(ang[min(n - 1, b + 1)] - ang[max(0, a - 1)]))
            if turn >= 20 and (b - a + 1) >= 0.06 * fps:
                events.append(dict(kind="footwork", label="pivot", token="P", frame_start=int(frames[a]),
                                   frame_end=int(frames[b]), detail=f"{s} foot, {turn:.0f} deg"))
    events.sort(key=lambda e: e["frame_start"])
    width = np.linalg.norm((heel["l"] - heel["r"])[:, [0, 2]], axis=1) / leg_len
    length = np.abs(d) / leg_len
    summary = dict(stance_share={k: round(float(np.mean(st == k)), 2) for k in ("orthodox", "southpaw", "square")},
                   stance_width_leg=round(float(np.median(width)), 2), stance_length_leg=round(float(np.median(length)), 2),
                   n_steps=sum(e["label"].startswith("step") for e in events),
                   n_pivots=sum(e["label"] == "pivot" for e in events),
                   n_switches=sum(e["label"] == "stance_switch" for e in events))
    return dict(events=events, stance=st.tolist(), summary=summary)
