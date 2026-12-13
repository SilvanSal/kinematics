"""Per-punch parameters from MHR virtual markers (SAM 3D Body backend).

Adds to each punch event: kinetic-chain segment peak speeds (thorax -> upper arm -> forearm -> hand, cf. Lahkar 2022),
their order and spread, chest/pelvis rotation, shoulder elevation (punching + guard side), chin tuck, clavicle angle.
Trust levels and units: sport_packs/boxing/parameters.yaml.
"""
import numpy as np

from .body_metrics import shoulder_metrics


# segment mass model (Dempster/Winter fractions): [proximal, distal, mass fraction, COM position from proximal]
SEG = [("neck", "nose", .081, .5), ("l_shoulder", "l_elbow", .028, .436), ("r_shoulder", "r_elbow", .028, .436),
       ("l_elbow", "l_wrist", .016, .43), ("r_elbow", "r_wrist", .016, .43), ("l_wrist", "l_fist", .006, .506),
       ("r_wrist", "r_fist", .006, .506), ("l_hip", "l_knee", .1, .433), ("r_hip", "r_knee", .1, .433),
       ("l_knee", "l_ankle", .0465, .433), ("r_knee", "r_ankle", .0465, .433), ("l_heel", "l_big_toe", .0145, .5),
       ("r_heel", "r_big_toe", .0145, .5)]
SOLES = ("l_heel", "l_big_toe", "l_small_toe", "r_heel", "r_big_toe", "r_small_toe")


def centre_of_mass(X, J):
    """(N, 3) whole-body centre of mass from the keypoints (trunk 49.7 % between shoulder and hip centres)."""
    sh = (X[:, J["l_shoulder"]] + X[:, J["r_shoulder"]]) / 2
    hp = (X[:, J["l_hip"]] + X[:, J["r_hip"]]) / 2
    com, m = (sh + hp) / 2 * .497, .497
    for a, b, w, r in SEG:
        if a in J and b in J:
            com = com + (X[:, J[a]] + (X[:, J[b]] - X[:, J[a]]) * r) * w
            m += w
    return com / m


def com_margin(X, J, i):
    """Signed distance (m) of the COM floor projection to the edge of the base of support at frame i
    (positive = inside). Base = convex hull of sole points within 6 cm of the lowest sole point."""
    from scipy.spatial import ConvexHull
    pts = np.array([X[i, J[n]] for n in SOLES if n in J])
    if len(pts) < 3:
        return np.nan
    low = pts[pts[:, 1] < pts[:, 1].min() + 0.06][:, [0, 2]]
    c = centre_of_mass(X[i:i + 1], J)[0][[0, 2]]
    if len(low) < 3:
        return float(-np.linalg.norm(c - low.mean(0)))
    try:
        hull = ConvexHull(low)
    except Exception:
        return np.nan
    # hull.equations: n.x + d <= 0 inside; margin = -max(n.x + d)
    return float(-np.max(hull.equations[:, :2] @ c + hull.equations[:, 2]))


def augment(events, sk, fps):
    if "markers" not in sk:
        return events
    M = {n: sk["markers"][:, i] for i, n in enumerate(sk["marker_names"])}
    J, X = sk["J"], sk["xyz"]
    idx = {int(f): i for i, f in enumerate(sk["frames"])}
    bm = shoulder_metrics(sk["markers"], sk["marker_names"], sk.get("mhr_params"))
    n = len(X)
    for ev in events:
        a, p = idx.get(ev["frame_start"]), idx.get(ev["frame_peak"])
        if a is None or p is None:
            continue
        s = ev["side"]
        o = "r" if s == "l" else "l"
        segs = {
            "thorax": M["sternum_notch"],
            "upperarm": (M[f"{s}_acromion"] + M[f"{s}_olecranon"]) / 2,
            "forearm": (M[f"{s}_olecranon"] + X[:, J[f"{s}_wrist"]]) / 2,
            "hand": X[:, J[f"{s}_fist"]],
        }
        w0, w1 = max(0, a - int(0.15 * fps)), min(n, p + 3)
        peaks, times = {}, {}
        for k, P in segs.items():
            v = np.linalg.norm(np.gradient(P[w0:w1], axis=0), axis=1) * fps
            peaks[k], times[k] = float(v.max()), (w0 + int(v.argmax())) / fps
            ev["params"][f"seg_peak_speed_{k}"] = (peaks[k], "m/s")
        order = [times[k] for k in ("thorax", "upperarm", "forearm", "hand")]
        ev["params"]["chain_order_ok"] = (float(all(x <= y + 1e-9 for x, y in zip(order, order[1:]))), "bool")
        ev["params"]["chain_spread_ms"] = ((times["hand"] - times["thorax"]) * 1000, "ms")
        ev["params"]["chest_rotation"] = (float(abs(bm["chest_yaw_deg"][p] - bm["chest_yaw_deg"][a])), "deg")
        ev["params"]["pelvis_rotation_markers"] = (float(abs(bm["pelvis_yaw_deg"][p] - bm["pelvis_yaw_deg"][a])), "deg")
        ev["params"]["chest_pelvis_sep_onset"] = (float(abs(bm["chest_pelvis_separation_deg"][a])), "deg")
        ev["params"]["punch_shoulder_elevation"] = (float(bm[f"{s}_shoulder_elevation"][p]), "torso")
        ev["params"]["guard_shoulder_elevation"] = (float(bm[f"{o}_shoulder_elevation"][p]), "torso")
        ev["params"]["chin_above_shoulders"] = (float(bm["chin_above_shoulders"][p]), "torso")
        # shoulder lead: how long before the fist the punching shoulder starts moving forward (protraction).
        # > 0: shoulder first (drives the punch, or telegraphs it if large); < 0: arm first.
        prot = bm[f"{s}_shoulder_protraction"]
        q0, q1 = max(0, a - int(0.35 * fps)), min(n, p + 1)
        dprot = np.gradient(prot[q0:q1]) * fps
        fist_rel = np.linalg.norm(np.gradient(X[q0:q1, J[f"{s}_fist"]] - M["sternum_notch"][q0:q1], axis=0), axis=1) * fps
        if len(dprot) > 2 and dprot.max() > 0 and fist_rel.max() > 0:
            sh_on = q0 + int(np.argmax(dprot > 0.3 * dprot.max()))
            fi_on = q0 + int(np.argmax(fist_rel > 0.3 * fist_rel.max()))
            ev["params"]["shoulder_lead_ms"] = ((fi_on - sh_on) / fps * 1000, "ms")
        ev["params"]["shoulder_protraction_gain"] = (float(prot[p] - prot[a]), "torso")
        # balance at full extension
        ev["params"]["com_margin_at_extension"] = (com_margin(X, J, p), "m")
        if f"{s}_clavicle_rz_deg" in bm:
            ev["params"]["punch_clavicle_elevation"] = (
                float(bm[f"{s}_clavicle_rz_deg"][p] - bm[f"{s}_clavicle_rz_deg"][a]), "deg")
    return events
