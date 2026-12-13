"""Synthetic test of the replay mapper: cut a stretch of the live 3D motion, make it a 'slow-motion replay'
(interpolated to N x, different camera = rotated + rescaled + noise), and check that the mapper finds it."""
import json
import sys

import numpy as np

from ma import replay as RP

d = json.load(open("viewer/data/pexels_7187515.json"))
X = np.array(d["people"][0]["kp3d"])
J = {n: i for i, n in enumerate(d["kp_names"])}
fps = d["fps"]
rng = np.random.default_rng(0)
F_live = RP.features(X, J)
ok = 0
cases = [(70, 40, 4.0), (200, 30, 2.5), (330, 48, 6.0), (450, 36, 3.0)]
for start, length, factor in cases:
    seg = X[start:start + length]
    t_src = np.arange(length)
    t_new = np.arange(0, length - 1, 1 / factor)                       # slow motion
    rep = np.stack([np.stack([np.interp(t_new, t_src, seg[:, j, k]) for k in range(3)], 1) for j in range(seg.shape[1])], 1)
    ang = rng.uniform(0, 2 * np.pi)                                    # different camera: rotate, scale, offset, noise
    Rm = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    rep = (rep @ Rm.T) * 1.07 + np.array([2.0, 0.1, -1.0]) + rng.normal(0, 0.015, rep.shape)
    res = RP.match(F_live, RP.features(rep, J), fps, fps)["best"]
    good = abs(res["offset_frame"] - start) <= 2 and abs(res["factor"] - factor) <= 0.5
    ok += good
    print(f"truth start {start} x{factor}  ->  found start {res['offset_frame']} x{res['factor']}  "
          f"cost {res['cost']:.3f} conf {res['confidence']}  {'OK' if good else 'MISS'}")
print(f"{ok}/{len(cases)} recovered")
