"""Per-punch parameters from MHR virtual markers (SAM 3D Body backend).

Adds to each punch event: kinetic-chain segment peak speeds (thorax -> upper arm -> forearm -> hand, cf. Lahkar 2022),
their order and spread, chest/pelvis rotation, shoulder elevation (punching + guard side), chin tuck, clavicle angle.
Trust levels and units: sport_packs/boxing/parameters.yaml.
"""
import numpy as np

from .body_metrics import shoulder_metrics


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
        if f"{s}_clavicle_rz_deg" in bm:
            ev["params"]["punch_clavicle_elevation"] = (
                float(bm[f"{s}_clavicle_rz_deg"][p] - bm[f"{s}_clavicle_rz_deg"][a]), "deg")
    return events
