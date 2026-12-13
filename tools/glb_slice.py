"""Cut a time range out of an animated glb (keys in [t0, t1], times shifted to start at 0). Used for viewer excerpts,
so an excerpt shows exactly the same animation as the full clip (no recomputation)."""
import numpy as np

from glb_strip import read_glb, strip, write_glb


def slice_glb(src, dst, t0, t1):
    j, binc = read_glb(src)
    binc = bytearray(binc)
    nc = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(bytes(binc), np.float32, a["count"] * nc[a["type"]], off).reshape(a["count"], -1)

    def add(arr, typ):
        nonlocal binc
        arr = np.ascontiguousarray(arr, np.float32)
        binc += b"\0" * (-len(binc) % 4)
        off = len(binc)
        binc += arr.tobytes()
        j["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes})
        j["accessors"].append({"bufferView": len(j["bufferViews"]) - 1, "componentType": 5126, "count": len(arr),
                               "type": typ, "min": arr.min(0).tolist(), "max": arr.max(0).tolist()})
        return len(j["accessors"]) - 1
    cache = {}
    for smp in j["animations"][0]["samplers"]:
        t = acc(smp["input"])[:, 0]
        keep = (t >= t0 - 1e-6) & (t <= t1 + 1e-6)
        if keep.sum() < 2:
            keep[:2] = True
        if smp["input"] not in cache:
            cache[smp["input"]] = add((t[keep] - t[keep][0])[:, None], "SCALAR")
        out = acc(smp["output"])
        smp["output"] = add(out[keep], j["accessors"][smp["output"]]["type"])
        smp["input"] = cache[smp["input"]]
    j["buffers"] = [{"byteLength": len(binc)}]
    write_glb(dst, j, bytes(binc))
    return strip(dst, dst)
