"""Bake a per-frame rigid transform into the glb's 'root' joint so there is ONE interpolated root motion.

world_root(f) = A(f) * M_body_world * M_root(f)   ->   body_world := identity, root := that composite (rotation +
translation keyframes; uniform scale = median). Without this the viewer interpolated two rotations separately, which
is exact at whole frames but spins/jumps in between (SAM's exported root rotation jumps up to 180 deg per frame).
"""
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from glb_strip import read_glb, write_glb


def _acc(j, binc, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    nc = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(binc, np.float32, a["count"] * nc, off).reshape(a["count"], nc)


def bake(src, dst, q, t, s):
    j, binc = read_glb(src)
    binc = bytearray(binc)
    names = [n.get("name") for n in j["nodes"]]
    root, bw = names.index("root"), names.index("body_world")
    an = j["animations"][0]
    chans = {(c["target"]["node"], c["target"]["path"]): c for c in an["channels"]}
    n = len(q)
    node = j["nodes"][root]

    def series(path, default):
        c = chans.get((root, path))
        if c is None:
            return np.tile(np.array(node.get(path, default), float), (n, 1))
        out = _acc(j, bytes(binc), an["samplers"][c["sampler"]]["output"]).astype(float)
        return out if len(out) == n else np.tile(out[0], (n, 1))
    r_root = Rotation.from_quat(series("rotation", [0, 0, 0, 1]))
    t_root = series("translation", [0, 0, 0])
    bwn = j["nodes"][bw]
    r_bw = Rotation.from_quat(bwn.get("rotation", [0, 0, 0, 1]))
    t_bw = np.array(bwn.get("translation", [0, 0, 0]), float)
    rA = Rotation.from_quat(np.asarray(q, float))
    sA = np.asarray(s, float)
    # composite rotation and translation of the root joint in world space
    r_new = rA * r_bw * r_root
    t_new = sA[:, None] * rA.apply(r_bw.apply(t_root) + t_bw) + np.asarray(t, float)
    qn = r_new.as_quat()
    for i in range(1, n):                         # sign continuity for slerp
        if np.dot(qn[i], qn[i - 1]) < 0:
            qn[i] = -qn[i]
    # body_world -> identity
    for k in ("rotation", "translation", "scale"):
        bwn.pop(k, None)
    an["channels"] = [c for c in an["channels"] if c["target"]["node"] != bw]
    node["scale"] = [float(np.median(sA))] * 3
    # time input accessor: reuse the one of any existing channel
    time_acc = an["samplers"][an["channels"][0]["sampler"]]["input"]

    def add_accessor(arr, typ):
        nonlocal binc
        binc += b"\0" * (-len(binc) % 4)
        off = len(binc)
        binc += arr.astype(np.float32).tobytes()
        j["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": arr.astype(np.float32).nbytes})
        j["accessors"].append({"bufferView": len(j["bufferViews"]) - 1, "componentType": 5126, "count": len(arr),
                               "type": typ, "min": arr.min(0).tolist(), "max": arr.max(0).tolist()})
        return len(j["accessors"]) - 1
    an["channels"] = [c for c in an["channels"] if not (c["target"]["node"] == root and
                                                         c["target"]["path"] in ("rotation", "translation", "scale"))]
    for path, arr, typ in (("rotation", qn, "VEC4"), ("translation", t_new, "VEC3")):
        an["samplers"].append({"input": time_acc, "output": add_accessor(arr, typ), "interpolation": "LINEAR"})
        an["channels"].append({"sampler": len(an["samplers"]) - 1, "target": {"node": root, "path": path}})
    # drop samplers no longer used
    used = sorted({c["sampler"] for c in an["channels"]})
    remap = {o: i for i, o in enumerate(used)}
    an["samplers"] = [an["samplers"][i] for i in used]
    for c in an["channels"]:
        c["sampler"] = remap[c["sampler"]]
    j["buffers"] = [{"byteLength": len(binc)}]
    write_glb(dst, j, bytes(binc))
    # report: largest rotation step between frames now
    steps = np.degrees((Rotation.from_quat(qn[:-1]).inv() * Rotation.from_quat(qn[1:])).magnitude())
    return float(np.percentile(steps, 95)), float(steps.max())
