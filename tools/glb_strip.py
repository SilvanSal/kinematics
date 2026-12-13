"""Remove morph targets (and optional attributes) from a .glb and repack the binary buffer.
  python tools/glb_strip.py in.glb out.glb [--drop COLOR_0]
Identity shape is already baked into POSITION by tools/mhr_glb.py, so the 117 MHR blendshapes are dead weight.
"""
import json
import struct
import sys
from pathlib import Path


def read_glb(p):
    b = Path(p).read_bytes()
    off, chunks = 12, []
    while off < len(b):
        n, typ = struct.unpack("<II", b[off:off + 8])
        chunks.append((typ, b[off + 8:off + 8 + n]))
        off += 8 + n
    j = json.loads(next(c for t, c in chunks if t == 0x4E4F534A))
    binc = next((c for t, c in chunks if t == 0x004E4942), b"")
    return j, binc


def write_glb(p, j, binc):
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    binc += b"\0" * (-len(binc) % 4)
    total = 12 + 8 + len(js) + 8 + len(binc)
    Path(p).write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                        + struct.pack("<II", len(binc), 0x004E4942) + binc)


def strip(src, dst, drop=("COLOR_0",)):
    j, binc = read_glb(src)
    for m in j.get("meshes", []):
        m.pop("weights", None)
        for pr in m["primitives"]:
            pr.pop("targets", None)
            for a in drop:
                pr["attributes"].pop(a, None)
            pr.get("extras", {}).pop("targetNames", None)
        m.get("extras", {}).pop("targetNames", None)
    import numpy as np
    ACC = {5126: np.float32}
    NC = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}

    def acc_data(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(binc, ACC[a["componentType"]], a["count"] * NC[a["type"]], off).reshape(a["count"], -1)
    for an in j.get("animations", []):
        keep = []
        for c in an["channels"]:
            path = c["target"].get("path")
            if path == "weights":
                continue
            out = acc_data(an["samplers"][c["sampler"]]["output"])
            tol = {"translation": 5e-4, "scale": 1e-4}.get(path, 1e-6)        # 0.5 mm / 0.01 %
            if len(out) > 1 and np.abs(out - out[0]).max() < tol:      # ~constant -> node default, drop channel
                j["nodes"][c["target"]["node"]][path] = [float(x) for x in out[0]]
                continue
            keep.append(c)
        used = {c["sampler"] for c in keep}
        remap = {old: new for new, old in enumerate(sorted(used))}
        an["samplers"] = [an["samplers"][i] for i in sorted(used)]
        for c in keep:
            c["sampler"] = remap[c["sampler"]]
        an["channels"] = keep
    # collect referenced accessors
    used_acc = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0", "TEXCOORD_0", "COLOR_0", "indices",
                         "inverseBindMatrices", "input", "output") and isinstance(v, int):
                    used_acc.add(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk({k: j[k] for k in ("meshes", "skins", "animations") if k in j})
    acc_map, new_acc, new_bv, out = {}, [], [], bytearray()
    for i in sorted(used_acc):
        a = dict(j["accessors"][i])
        bv = j["bufferViews"][a["bufferView"]]
        data = binc[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
        out += b"\0" * (-len(out) % 4)
        nbv = {k: v for k, v in bv.items() if k not in ("byteOffset", "buffer")}
        nbv.update(buffer=0, byteOffset=len(out))
        out += data
        a["bufferView"] = len(new_bv)
        new_bv.append(nbv)
        acc_map[i] = len(new_acc)
        new_acc.append(a)

    def remap_acc(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0", "TEXCOORD_0", "COLOR_0", "indices",
                         "inverseBindMatrices", "input", "output") and isinstance(v, int):
                    o[k] = acc_map[v]
                else:
                    remap_acc(v)
        elif isinstance(o, list):
            for v in o:
                remap_acc(v)
    remap_acc({k: j[k] for k in ("meshes", "skins", "animations") if k in j})
    j["accessors"], j["bufferViews"] = new_acc, new_bv
    j["buffers"] = [{"byteLength": len(out)}]
    j.get("extensions", {}).pop("FB_momentum", None)
    if "extensionsUsed" in j:
        j["extensionsUsed"] = [e for e in j["extensionsUsed"] if e != "FB_momentum"] or j.pop("extensionsUsed")
    write_glb(dst, j, bytes(out))
    return Path(dst).stat().st_size


if __name__ == "__main__":
    print(f"{strip(sys.argv[1], sys.argv[2]) / 1e6:.2f} MB")
