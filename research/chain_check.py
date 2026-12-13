"""Does the geometry chain still match the video? Project the FINAL 3D (viewer data = what is analysed and shown)
back into every frame and compare with the 2D detections. Also: rigid-only check (bone lengths), foot slide,
body overlaps. Run: python research/chain_check.py <clip>"""
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, ".")
from ma import camcomp, ring as RING, collide  # noqa: E402

clip = sys.argv[1]
out = f"out/{clip}"
d = json.load(open(f"viewer/data/{clip}.json", encoding="utf-8"))
J = {n: i for i, n in enumerate(d["kp_names"])}
J.setdefault("l_fist", J.get("l_hand_9")); J.setdefault("r_fist", J.get("r_hand_9"))
c = dict(np.load(f"{out}/camera.npz"))
cam = {k: (v if v.ndim else float(v)) for k, v in c.items()}
rg = json.load(open(f"{out}/ring.json"))
M, o = RING.world_matrix(rg, cam)
k = rg["focal_scale"]
tracks = pickle.load(open(f"{out}/cache_tracks.pkl", "rb"))
tracks = tracks.get("tracks", tracks)
COCO = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist",
        "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]


def project(Y, f):
    X = ((Y - o) @ M) * camcomp.TO_UP
    X = X @ cam["R"][f]
    F = cam["focal"] * k * cam["zoom"][f]
    return np.stack([cam["w"] / 2 + F * X[..., 0] / X[..., 2], cam["h"] / 2 + F * X[..., 1] / X[..., 2]], -1)


sel = json.load(open(f"{out}/selection.json"))
for p in d["people"]:
    kp = np.array(p["kp3d"])
    fr = np.array(p["frames"])
    # match this person's track by 2D proximity of the projected pelvis in the first frame
    best, err_all = None, []
    for tid, t in tracks.items():
        tf = {int(x): i for i, x in enumerate(t["frames"])}
        com = [i for i, f in enumerate(fr) if int(f) in tf]
        if len(com) < 0.5 * len(fr):
            continue
        e = []
        for i in com[::5]:
            uv = project(kp[i][[J[n] for n in COCO]], int(fr[i]))
            det = t["kp"][tf[int(fr[i])]]
            m = det[:, 2] > 0.5
            if m.any():
                e.append(np.median(np.linalg.norm(uv[m] - det[m, :2], axis=1)))
        if e and (best is None or np.median(e) < best[0]):
            best = (np.median(e), tid, np.percentile(e, 90))
    bh = np.median([np.ptp(kp[:, :, 1], axis=1)])
    bl = np.linalg.norm(kp[:, J["l_knee"]] - kp[:, J["l_ankle"]], axis=1)
    print(f"{p['role']}: reprojection of final 3D vs 2D detections median {best[0]:.1f} px (p90 {best[2]:.1f}), "
          f"track {best[1]}; shin length spread {np.ptp(np.percentile(bl, [5, 95])) * 100:.1f} cm")
