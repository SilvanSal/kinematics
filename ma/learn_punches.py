"""Learn punch patterns from YOUR labels (data/labels/<clip>.json) instead of guessed thresholds.

For every candidate movement (an extension peak of either fist) the logged features are measured, with the focus the
user asked for: the PATH of the fist (straightness, curvature, direction) and the ELBOW (angle, height relative to
the shoulder, flare away from the body, forearm orientation), plus speed/acceleration and body rotation.
Labelled peaks -> classes; unlabelled candidate peaks in labelled stretches -> "not a punch".
Output: per-class feature medians and an interpretable decision tree (readable rules) -> data/models/punch_rules.json.

  python -m ma.learn_punches <clip> [<clip> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, savgol_filter

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["path_straightness", "path_forward_share", "path_lateral_share", "path_up_share", "curvature_deg",
            "elbow_angle_peak", "elbow_height_vs_shoulder", "elbow_flare", "forearm_pitch_peak", "fist_height_vs_shoulder",
            "peak_speed", "peak_accel", "extension_ms", "pelvis_turn", "chest_turn"]


def _load(clip, role="athlete"):
    d = json.loads((ROOT / "viewer" / "data" / f"{clip}.json").read_text(encoding="utf-8"))
    p = next((q for q in d["people"] if q["role"] == role), None)
    if p is None:
        return None
    names = list(d["kp_names"])
    J = {n: i for i, n in enumerate(names)}
    for s, a in (("l", "l_hand_9"), ("r", "r_hand_9")):
        J.setdefault(f"{s}_fist", J.get(a))
    return np.array(p["kp3d"]), J, d["fps"], p["frames"], p.get("forward") or [0, 0, 1]


def candidates(X, J, fps):
    """All fist extension peaks (both hands): (side, onset, peak) frame indices."""
    out = []
    n = len(X)
    for s in "lr":
        S, W = X[:, J[f"{s}_shoulder"]], X[:, J[f"{s}_fist"]]
        arm = np.median(np.linalg.norm(X[:, J[f"{s}_elbow"]] - S, axis=1) + np.linalg.norm(W - X[:, J[f"{s}_elbow"]], axis=1))
        reach = np.linalg.norm(W - S, axis=1) / arm
        if n >= 7:
            reach = savgol_filter(reach, min(7, n - (1 - n % 2)), 2)
        pk, pr = find_peaks(reach, prominence=0.12, distance=max(1, int(0.12 * fps)))
        for p, lb in zip(pk, pr["left_bases"]):
            lb = max(lb, p - int(0.45 * fps))
            a = lb + int(np.argmin(reach[lb:p + 1]))
            out.append((s, a, p))
    return out


def measure(X, J, fps, side, a, p, fwd):
    o = "r" if side == "l" else "l"
    S, E, W = (X[:, J[f"{side}_{k}"]] for k in ("shoulder", "elbow", "fist"))
    up = np.array([0, 1.0, 0])
    f = np.array(fwd, float)
    f[1] = 0
    f /= np.linalg.norm(f) + 1e-9
    lat = np.cross(up, f)
    path = W[a:p + 1]
    seg = np.diff(path, axis=0)
    L = np.linalg.norm(seg, axis=1).sum() + 1e-9
    disp = path[-1] - path[0]
    straight = float(np.linalg.norm(disp) / L)              # 1 = perfectly straight
    # curvature: angle between first-half and second-half direction of travel
    h = max(1, len(seg) // 2)
    d1, d2 = seg[:h].sum(0), seg[h:].sum(0)
    curv = float(np.degrees(np.arccos(np.clip(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-9), -1, 1))))
    arm = np.linalg.norm(E[p] - S[p]) + np.linalg.norm(W[p] - E[p])
    u, v = S[p] - E[p], W[p] - E[p]
    elbow = float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))
    torso_c = (X[p, J["l_shoulder"]] + X[p, J["r_shoulder"]] + X[p, J["l_hip"]] + X[p, J["r_hip"]]) / 4
    flare = float(abs((E[p] - torso_c) @ lat) / arm)
    fa = W[p] - E[p]
    pitch = float(np.degrees(np.arcsin(np.clip(fa[1] / (np.linalg.norm(fa) + 1e-9), -1, 1))))
    vel = np.linalg.norm(np.gradient(W - S, axis=0), axis=1) * fps
    acc = np.abs(np.gradient(vel)) * fps
    yaw = lambda A, B: np.degrees(np.unwrap(np.arctan2((X[:, J[B]] - X[:, J[A]])[:, 2], (X[:, J[B]] - X[:, J[A]])[:, 0])))
    pel, ch = yaw("l_hip", "r_hip"), yaw("l_shoulder", "r_shoulder")
    return dict(path_straightness=straight,
                path_forward_share=float(np.clip(seg @ f, 0, None).sum() / L),
                path_lateral_share=float(np.abs(seg @ lat).sum() / L),
                path_up_share=float(np.clip(seg @ up, 0, None).sum() / L),
                curvature_deg=curv, elbow_angle_peak=elbow,
                elbow_height_vs_shoulder=float((E[p, 1] - S[p, 1]) / arm), elbow_flare=flare,
                forearm_pitch_peak=pitch, fist_height_vs_shoulder=float((W[p, 1] - S[p, 1]) / arm),
                peak_speed=float(vel[a:p + 1].max()), peak_accel=float(acc[a:p + 1].max()),
                extension_ms=(p - a) / fps * 1000, pelvis_turn=float(abs(pel[p] - pel[a])),
                chest_turn=float(abs(ch[p] - ch[a])))


def dataset(clips, window_s=0.25):
    rows = []
    for clip in clips:
        lab_p = ROOT / "data" / "labels" / f"{clip}.json"
        if not lab_p.exists():
            print(f"{clip}: no labels yet (label in the viewer -> Labels tab)")
            continue
        all_labels = json.loads(lab_p.read_text(encoding="utf-8"))["labels"]
        for role in sorted({lb.get("role", "athlete") for lb in all_labels}):
            labels = [lb for lb in all_labels if lb.get("role", "athlete") == role]
            loaded = _load(clip, role)
            if loaded is None:
                continue
            rows += _rows_for(clip, role, labels, *loaded, window_s)
    return rows


def _rows_for(clip, role, labels, X, J, fps, frames, fwd, window_s):
        rows = []
        fidx = {int(f): i for i, f in enumerate(frames)}
        cands = candidates(X, J, fps)
        used = set()
        for lb in labels:
            i = fidx.get(int(lb["frame"]))
            if i is None:
                continue
            best = min(((abs(p - i), k) for k, (s, a, p) in enumerate(cands)), default=(1e9, None))
            if best[1] is None or best[0] > window_s * fps:
                print(f"  {clip}: label {lb['label']} at {lb['t']}s has no extension peak nearby")
                continue
            used.add(best[1])
            s, a, p = cands[best[1]]
            rows.append(dict(clip=clip, role=role, side=s, frame=int(frames[p]), label=lb["label"], target=lb.get("target"),
                             outcome=lb.get("outcome"), **outcome_features(clip, role, int(frames[p]), s, fps),
                             **measure(X, J, fps, s, a, p, fwd)))
        # the labelled stretch: from the first to the last label of this fighter (+-1 s)
        lo, hi = min(l["frame"] for l in labels) - fps, max(l["frame"] for l in labels) + fps
        for k, (s, a, p) in enumerate(cands):          # unlabelled peaks inside the labelled stretch = not a punch
            if k not in used and lo <= frames[p] <= hi:
                rows.append(dict(clip=clip, role=role, side=s, frame=int(frames[p]), label="not_a_punch", target=None,
                                 **measure(X, J, fps, s, a, p, fwd)))
        return rows


def learn(clips):
    import pandas as pd
    from sklearn.tree import DecisionTreeClassifier, export_text
    rows = dataset(clips)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    print(f"\n{len(df)} movements: " + ", ".join(f"{k} {v}" for k, v in df.label.value_counts().items()))
    print("\nmedians per class (path + elbow focus):")
    print(df.groupby("label")[FEATURES].median().round(2).T.to_string())
    res = dict(clips=clips, n=len(df), counts=df.label.value_counts().to_dict(),
               medians=df.groupby("label")[FEATURES].median().round(3).to_dict())
    if df.label.nunique() >= 2 and len(df) >= 8:
        tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=2, class_weight="balanced", random_state=0)
        tree.fit(df[FEATURES], df.label)
        rules = export_text(tree, feature_names=FEATURES, decimals=2)
        print("\nlearned rules (depth 3):\n" + rules)
        from sklearn.model_selection import cross_val_score
        k = min(5, df.label.value_counts().min())
        if k >= 2:
            sc = cross_val_score(tree, df[FEATURES], df.label, cv=k)
            print(f"cross-validated accuracy: {sc.mean():.0%} (+-{sc.std():.0%}, {k} folds)")
            res["cv_accuracy"] = float(sc.mean())
        res["rules"] = rules
        res["importance"] = dict(sorted(zip(FEATURES, tree.feature_importances_.round(3).tolist()), key=lambda x: -x[1]))
    out = ROOT / "data" / "models" / "punch_rules.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    df.to_csv(out.with_name("punch_dataset.csv"), index=False)
    print(f"\nsaved -> {out}")
    return res


if __name__ == "__main__":
    learn(sys.argv[1:])


# ---------------------------------------------------------------------------------------------- outcome evidence
def outcome_features(clip, role, frame, side, fps=None):
    """Evidence whether a punch landed, was blocked or missed (3D, both fighters):
    glove_target_cm  closest gap between the punching glove and the opponent's head or torso (+/- 0.1 s)
    glove_guard_cm   closest gap between the glove and the opponent's gloves / forearms (his guard)
    head_jolt        opponent's peak head turn speed in the 0.3 s after, relative to the 0.5 s before
    head_shift_cm    how far his head moves relative to his own torso in the 0.3 s after
    Gaps are surface to surface (capsules); negative = touching / overlapping."""
    from . import collide as C
    d = json.loads((ROOT / "viewer" / "data" / f"{clip}.json").read_text(encoding="utf-8"))
    me = next((q for q in d["people"] if q["role"] == role), None)
    op = next((q for q in d["people"] if q["role"] != role), None)
    if me is None or op is None:
        return {}
    fps = fps or d["fps"]
    J = {n: i for i, n in enumerate(d["kp_names"])}
    J.setdefault("l_fist", J.get("l_hand_9")); J.setdefault("r_fist", J.get("r_hand_9"))
    fa = {int(f): i for i, f in enumerate(me["frames"])}
    fb = {int(f): i for i, f in enumerate(op["frames"])}
    w = int(round(0.1 * fps))
    com = [f for f in range(frame - w, frame + w + 1) if f in fa and f in fb]
    if not com:
        return {}
    A, B = np.array(me["kp3d"]), np.array(op["kp3d"])
    PA = C.points(A[[fa[f] for f in com]], J)
    PB = C.points(B[[fb[f] for f in com]], J)
    g = PA[f"{side}_fist"]
    caps = {c[0]: c for c in C.CAPSULES}

    def gap(names):
        best = np.inf
        for n in names:
            _, a0, a1, r = caps[n]
            dd = C.seg_dist(g, g, PB[a0], PB[a1]) - r - caps[f"{side}_glove"][3]
            best = min(best, float(dd.min()))
        return best * 100
    out = dict(glove_target_cm=gap(["head", "torso"]), glove_guard_cm=gap(["l_glove", "r_glove", "l_forearm", "r_forearm"]))
    # target reaction
    after = [f for f in range(frame, frame + int(0.3 * fps)) if f in fb]
    before = [f for f in range(frame - int(0.5 * fps), frame) if f in fb]
    if len(after) > 2 and len(before) > 2:
        def head_dir(fs):
            K = B[[fb[f] for f in fs]]
            em = (K[:, J["l_ear"]] + K[:, J["r_ear"]]) / 2
            v = K[:, J["nose"]] - em
            return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9), em, (K[:, J["l_shoulder"]] + K[:, J["r_shoulder"]]) / 2
        spd = lambda v: np.degrees(np.arccos(np.clip((v[1:] * v[:-1]).sum(1), -1, 1))) * fps
        va, ea, na = head_dir(after)
        vb, _, _ = head_dir(before)
        out["head_jolt"] = float(spd(va).max() / max(np.median(spd(vb)), 30.0))
        rel = ea - na
        out["head_shift_cm"] = float(np.linalg.norm(rel - rel[0], axis=1).max() * 100)
    return out
