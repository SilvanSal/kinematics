"""Hits: a glove touching the opponent's head or torso, and what it did to him.

Per fighter, every moment a glove comes within 3 cm (surface to surface) of the opponent's head or torso is a
contact. Its effect is read from the opponent in the 0.3 s after: how far his head moved relative to his own torso
and how much faster it turned than before. A contact with a clear effect counts as LANDED.
Thresholds are provisional (a first guess, until the user's landed/blocked/missed labels exist to learn them).
"""
import numpy as np

from . import collide as C

CONTACT_CM = 3.0
LANDED_SHIFT_CM = 8.0
LANDED_JOLT = 2.0
PUNCH_SPEED = 3.0          # m/s: the glove must ARRIVE fast (a punch), not lean on the opponent (clinch)
PUNCH_SPEED_2D = 2.0       # m/s when the contact is visible in the picture (SAM often under-estimates the arm)


def contact_2d(kpA, kpB, fA, fB, side):
    """Per common frame: does the attacker's GLOVE touch the opponent's head in the IMAGE?
    kpA/kpB: (N, 17, 3) COCO keypoints in pixels. Glove centre = wrist extended by half a forearm (the glove sits
    in front of the wrist), glove radius = 1/3 forearm. Head centre = mean of nose/eyes/ears, radius from his torso
    length (works side-on too). Returns {frame: gap in head radii} (<= 0: touching in the picture)."""
    wi, ei = (9, 7) if side == "l" else (10, 8)
    ib = {int(f): i for i, f in enumerate(fB)}
    out = {}
    for i, f in enumerate(fA):
        j = ib.get(int(f))
        if j is None:
            continue
        w, e, hd = kpA[i][wi], kpA[i][ei], kpB[j][:5]
        ok = hd[:, 2] > 0.25
        if w[2] < 0.25 or e[2] < 0.25 or ok.sum() < 2:
            continue
        fore = w[:2] - e[:2]
        glove = w[:2] + 0.5 * fore
        g_r = np.linalg.norm(fore) / 3
        c = hd[ok, :2].mean(0)
        sh, hp = kpB[j][[5, 6]], kpB[j][[11, 12]]
        torso = np.linalg.norm(sh[:, :2].mean(0) - hp[:, :2].mean(0)) if min(sh[:, 2].min(), hp[:, 2].min()) > 0.25 else 0
        width = np.linalg.norm(sh[0, :2] - sh[1, :2]) if sh[:, 2].min() > 0.25 else 0
        h_r = max(0.3 * width, 0.22 * torso, 1.2 * np.ptp(hd[ok, 0]) + 8)   # side-on: width small, torso still fine
        h_r = max(h_r, 10.0)
        out[int(f)] = (np.linalg.norm(glove - c) - h_r - g_r) / h_r
    return out


def detect(A, B, names, fps, fa_frames, fb_frames, kp2dA=None, kp2dB=None):
    """A attacks B. A, B: (N, J, 3) world arrays with their own frame lists. Returns list of hit dicts.
    kp2dA/kp2dB: the 2D detections (same frames) - a glove on the head IN THE PICTURE also counts as contact,
    because SAM can put the glove a few cm in front of the head in depth."""
    J = {n: i for i, n in enumerate(names)}
    J.setdefault("l_fist", J.get("l_hand_9")); J.setdefault("r_fist", J.get("r_hand_9"))
    fa = {int(f): i for i, f in enumerate(fa_frames)}
    fb = {int(f): i for i, f in enumerate(fb_frames)}
    com = sorted(set(fa) & set(fb))
    if not com:
        return []
    PA = C.points(A[[fa[f] for f in com]], J)
    PB = C.points(B[[fb[f] for f in com]], J)
    caps = {c[0]: c for c in C.CAPSULES}
    gap = {}
    for side in "lr":
        g = PA[f"{side}_fist"]
        best = np.full(len(com), np.inf)
        tgt = np.empty(len(com), object)
        for t in ("head", "torso"):
            _, a0, a1, r = caps[t]
            d = (C.seg_dist(g, g, PB[a0], PB[a1]) - r - caps[f"{side}_glove"][3]) * 100
            m = d < best
            best[m], tgt[m] = d[m], t
        gap[side] = (best, tgt)
    # head of B relative to its torso, and head turn speed
    hb = (PB["head"] - PB["neck"])
    em = B[[fb[f] for f in com]][:, [J["l_ear"], J["r_ear"]]].mean(1)
    face = B[[fb[f] for f in com]][:, J["nose"]] - em
    face /= np.linalg.norm(face, axis=1, keepdims=True) + 1e-9
    turn = np.r_[0, np.degrees(np.arccos(np.clip((face[1:] * face[:-1]).sum(1), -1, 1))) * fps]
    hits = []
    w_after, w_before = int(0.3 * fps), int(0.5 * fps)
    for side in "lr":
        best, tgt = gap[side]
        touch = best <= CONTACT_CM
        c2 = contact_2d(kp2dA, kp2dB, fa_frames, fb_frames, side) if kp2dA is not None else {}
        on_head_2d = np.array([c2.get(int(f), 9.0) <= 0.0 for f in com])
        # deep overlap (> 6 cm inside the other body) is a reconstruction error, not a contact - unless the
        # picture itself shows the glove on the head
        touch = touch & (best >= -6.0)
        tgt = np.where(on_head_2d & ~touch, "head", tgt)
        best = np.where(on_head_2d & ~touch, 0.0, best)
        touch = touch | on_head_2d
        i = 0
        while i < len(com):
            if not touch[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(com) and touch[j + 1]:
                j += 1
            k = i + int(np.argmin(best[i:j + 1]))
            # approach speed of the glove toward the target in the 0.15 s before the contact
            w = max(2, int(0.15 * fps))
            g = PA[f"{side}_fist"]
            tg = PB["head"] if tgt[k] == "head" else (PB["neck"] + PB["pelvis"]) / 2
            seg = slice(max(0, i - w), i + 1)
            dist = np.linalg.norm(g[seg] - tg[seg], axis=1)
            approach = float((-np.diff(dist)).max() * fps) if len(dist) > 1 else 0.0     # fastest closing speed
            seen_2d = bool(on_head_2d[i:j + 1].any())
            if approach < (PUNCH_SPEED_2D if seen_2d else PUNCH_SPEED):
                i = j + 1
                continue
            a, b = k, min(len(com), k + w_after)
            shift = float(np.linalg.norm(hb[a:b] - hb[k], axis=1).max() * 100) if b > a else 0.0
            before = turn[max(0, k - w_before):k]
            jolt = float(turn[a:b].max() / max(np.median(before) if len(before) else 30.0, 30.0)) if b > a else 0.0
            # the target's reaction anywhere in the 0.3 s after (a knockout reaction can lag the contact)
            # either signal clearly, or both moderately (a knockout punch often gives 9 cm + 2.5x)
            if PUNCH_SPEED <= 0:          # slow motion / unknown time base: speeds and turn ratios are unreliable
                landed = shift >= 7.0 and jolt >= 3.0
            else:
                landed = (shift >= 10.0 or jolt >= 3.0 or shift / 10.0 + jolt / 3.0 >= 1.5
                          or (tgt[k] == "torso" and -4.0 <= best[k] <= 0.0))
            hits.append(dict(frame=int(com[k]), t=round(com[k] / fps, 2), hand=side, target=str(tgt[k]),
                             gap_cm=round(float(best[k]), 1), glove_speed=round(approach, 1),
                             head_shift_cm=round(shift, 1), head_jolt=round(jolt, 1),
                             outcome="landed" if landed else "contact"))
            i = j + 1
    # both hands / several touches within 0.15 s are ONE hit: keep the strongest evidence
    hits = sorted(hits, key=lambda h: h["frame"])
    merged = []
    for h in hits:
        if merged and h["frame"] - merged[-1]["frame"] <= 0.15 * fps:
            m = merged[-1]
            better = (h["outcome"] == "landed", h["head_shift_cm"] + 3 * h["head_jolt"]) > \
                     (m["outcome"] == "landed", m["head_shift_cm"] + 3 * m["head_jolt"])
            head = "head" in (h["target"], m["target"])
            if better:
                h = dict(h, frame=m["frame"], t=m["t"])     # time of the first touch, evidence of the strongest
                merged[-1] = h
            if head:
                merged[-1]["target"] = "head"
            continue
        merged.append(h)
    return merged
