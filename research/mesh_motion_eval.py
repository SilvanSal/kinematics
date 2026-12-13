"""What the viewer SHOWS: jitter and foot sliding measured on the animated body (glb) itself, at keyframe rate.

  python research/mesh_motion_eval.py <clip>
jitter  = median |second difference| of joint positions converted to m/s^2 (lower = calmer)
slide   = speed of the ankle joint while that foot is on the floor (sole joint < 4 cm above the canvas)
"""
import base64
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from glb_fk import joint_positions_all  # noqa: E402

clip = sys.argv[1]
d = json.load(open(f"viewer/data/{clip}.json"))
p = d["people"][0]
f = tempfile.NamedTemporaryFile(suffix=".glb", delete=False)
f.write(base64.b64decode(p["glb_b64"]))
f.close()
names, G = joint_positions_all(f.name)
os.unlink(f.name)
n_video = len(p["kp3d"])
rate = (len(G) - 1) / max(1, n_video - 1)          # keys per video frame
hz = d["fps"] * rate
J = {n: i for i, n in enumerate(names)}
acc = lambda a: np.linalg.norm(a[2:] - 2 * a[1:-1] + a[:-2], axis=-1) * hz * hz
rep = {}
for part in ("root", "c_head", "l_wrist", "r_wrist", "l_talocrural", "r_talocrural"):
    rep[f"jitter_{part}"] = round(float(np.median(acc(G[:, J[part]]))), 1)
for s in "lr":
    ank, ball = G[:, J[f"{s}_talocrural"]], G[:, J[f"{s}_ball"]]
    planted = ball[:, 1] < 0.04
    v = np.linalg.norm(np.diff(ank[:, [0, 2]], axis=0), axis=1) * hz
    pl = planted[1:] & planted[:-1]
    rep[f"slide_{s}_median_cm_s"] = round(float(np.median(v[pl]) * 100), 1) if pl.any() else None
    rep[f"slide_{s}_p90_cm_s"] = round(float(np.percentile(v[pl], 90) * 100), 1) if pl.any() else None
    rep[f"planted_{s}"] = round(float(planted.mean()), 2)
print(json.dumps(rep))
