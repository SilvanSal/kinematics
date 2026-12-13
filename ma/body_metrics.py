"""Per-frame body metrics from virtual markers (+ MHR joint parameters). Shoulders, chin, torso, pelvis.

Inputs per tracked person (from ma/pose3d_sam): markers (N, M, 3) metres, Y up; marker_names; mhr_params (N, 204).
All values are body-relative, so they don't depend on where the camera stands.
"""
import json
from pathlib import Path

import numpy as np

PARAM_NAMES = json.loads((Path(__file__).resolve().parent.parent / "models" / "mhr" / "param_names.json")
                         .read_text(encoding="utf-8"))


def _h(v):
    v = np.array(v, float)
    v[..., 1] = 0
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def shoulder_metrics(markers, names, mhr_params=None):
    M = {n: markers[:, i] for i, n in enumerate(names)}
    c7, st = M["c7"], M["sternum_notch"]
    pelvis = (M["l_asis"] + M["r_asis"]) / 2
    torso = np.median(np.linalg.norm(st - pelvis, axis=1))           # scale: sternum notch -> mid-ASIS
    fwd = _h(st - c7)                                                  # chest forward direction per frame
    out = {}
    for s in ("l", "r"):
        ac = M[f"{s}_acromion"]
        # elevation: acromion height above the sternum notch, in torso lengths (shrug = shoulder up to the chin)
        out[f"{s}_shoulder_elevation"] = (ac[:, 1] - st[:, 1]) / torso
        # protraction: acromion forward of the C7 position along the chest direction (rounded = forward)
        out[f"{s}_shoulder_protraction"] = ((ac - c7) * fwd).sum(1) / torso
    out["scapular_spread"] = np.linalg.norm(M["l_scapula"] - M["r_scapula"], axis=1) / torso
    acro_y = (M["l_acromion"][:, 1] + M["r_acromion"][:, 1]) / 2
    out["chin_above_shoulders"] = (M["chin"][:, 1] - acro_y) / torso   # chin tuck: smaller = more protected
    out["chin_to_sternum"] = np.linalg.norm(M["chin"] - st, axis=1) / torso
    # rotations (yaw) of chest and pelvis lines, and their separation (X-factor)
    chest = np.unwrap(np.arctan2(*(M["r_nipple"] - M["l_nipple"])[:, [2, 0]].T))
    pel = np.unwrap(np.arctan2(*(M["r_asis"] - M["l_asis"])[:, [2, 0]].T))
    out["chest_yaw_deg"] = np.degrees(chest)
    out["pelvis_yaw_deg"] = np.degrees(pel)
    out["chest_pelvis_separation_deg"] = np.degrees(chest - pel)
    if mhr_params is not None and len(mhr_params):
        for s in ("l", "r"):
            for ax in ("rx", "ry", "rz"):
                out[f"{s}_clavicle_{ax}_deg"] = np.degrees(mhr_params[:, PARAM_NAMES.index(f"{s}_clavicle_{ax}")])
    return out
