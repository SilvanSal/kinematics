"""Foot sliding metric: while a foot is planted (low + slow relative to the body), how far does it slide on the floor?"""
import json
import sys

import numpy as np


def slide_report(kp3d, names, fps):
    K = {n: i for i, n in enumerate(names)}
    X = np.asarray(kp3d)
    out = {}
    for s in "lr":
        pts = [K[n] for n in (f"{s}_heel", f"{s}_big_toe") if n in K]
        foot = X[:, pts].mean(1)
        low = X[:, pts, 1].min(1)
        pel = X[:, [K["l_hip"], K["r_hip"]]].mean(1)
        # planted: sole within 3 cm of the floor and the foot not moving relative to the pelvis much
        rel_v = np.linalg.norm(np.gradient((foot - pel)[:, [0, 2]], axis=0), axis=1) * fps
        planted = (low < 0.03) & (rel_v < 0.6)
        v = np.linalg.norm(np.gradient(foot[:, [0, 2]], axis=0), axis=1) * fps    # foot speed on the floor
        out[s] = dict(planted_share=round(float(planted.mean()), 2),
                      slide_speed_median_cm_s=round(float(np.median(v[planted]) * 100), 1) if planted.any() else None,
                      slide_speed_p90_cm_s=round(float(np.percentile(v[planted], 90) * 100), 1) if planted.any() else None)
    return out


if __name__ == "__main__":
    d = json.load(open(sys.argv[1]))
    p = d["people"][0]
    print(slide_report(p["kp3d"], d["kp_names"], d["fps"]))
