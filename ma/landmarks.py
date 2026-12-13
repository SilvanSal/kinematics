"""Virtual markers: the same anatomical landmarks as the viewer's black dots, as MHR mesh vertex indices.

SAM 3D Body fits the whole MHR body (LOD1, 18,439 vertices) to every frame, so each landmark is available in
every frame as `pred_vertices[idx]`, also on body parts facing away from the camera (then inferred, less certain).
Specs: sport_packs/_body/landmarks.json (shared with viewer/skin.js).

  python -m ma.landmarks            # computes models/mhr/landmarks_lod1.json from out/mhr_rest_lod1_s.glb
"""
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "sport_packs" / "_body" / "landmarks.json"
OUT = ROOT / "models" / "mhr" / "landmarks_lod1.json"
ACC_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_glb(path):
    b = Path(path).read_bytes()
    jl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jl])
    binc = b[20 + jl + 8:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        n = a["count"] * NCOMP[a["type"]]
        return np.frombuffer(binc, ACC_DTYPE[a["componentType"]], n, off).reshape(a["count"], -1)
    return j, acc


def rest_mesh(glb):
    """Rest-pose vertices, triangles and joint bind positions (by name) from an exported MHR glb."""
    j, acc = _read_glb(glb)
    prim = j["meshes"][0]["primitives"][0]
    V = acc(prim["attributes"]["POSITION"]).astype(np.float64)
    F = acc(prim["indices"]).reshape(-1, 3).astype(np.int64)
    skin = j["skins"][0]
    ibm = acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)   # column-major -> row-major
    B = {j["nodes"][n]["name"]: np.linalg.inv(m)[:3, 3] for n, m in zip(skin["joints"], ibm)}
    return V, F, B


def specs(B, spec=None):
    spec = spec or json.loads(SPEC.read_text(encoding="utf-8"))
    out = []
    for L in spec["landmarks"]:
        for s in (("l", "r") if L["side"] == "lr" else ("c",)):
            mir = s == "r"
            p = np.zeros(3)
            for term in L["terms"]:
                name = term["bone"].replace("l_", "r_", 1) if (mir and L.get("mirror_bone", True)
                                                            and term["bone"].startswith("l_")) else term["bone"]
                p += B[name] * np.array(term["mul"], float)
            add = np.array(L.get("add", [0, 0, 0]), float)
            if mir:
                add[0] *= -1
            p += add
            d = np.array(L["dir"], float)
            if mir:
                d[0] *= -1
            d /= np.linalg.norm(d)
            depth = L.get("depth", 0.5)
            if "depth_from_bone_x" in L:
                bn = L["terms"][0]["bone"].replace("l_", "r_", 1) if mir else L["terms"][0]["bone"]
                depth = abs(B[bn][0]) + L["depth_from_bone_x"]
            out.append(dict(name=L["name"] if s == "c" else f"{s}_{L['name']}", p=p, dir=d, depth=depth,
                            side=None if s == "c" else s))
    return out


def _raycast(V, F, origin, direction):
    """Möller-Trumbore against all triangles; returns sorted hit distances and points."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    h = np.cross(direction, e2)
    a = (e1 * h).sum(1)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, a, 1), 0)
    s = origin - v0
    u = f * (s * h).sum(1)
    q = np.cross(s, e1)
    v = f * (q @ direction)
    t = f * (q * e2).sum(1)
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    t = t[hit]
    order = np.argsort(t)
    return t[order], origin + np.outer(t[order], direction)


def compute(glb=ROOT / "out" / "mhr_rest_lod1_s.glb"):
    V, F, B = rest_mesh(glb)
    res = {}
    for sp in specs(B):
        start = sp["p"] + sp["dir"] * sp["depth"]
        ts, pts = _raycast(V, F, start, -sp["dir"])
        for t, pt in zip(ts, pts):
            if t > sp["depth"] + 0.25:
                break
            if sp["side"] == "l" and pt[0] <= 0.005 or sp["side"] == "r" and pt[0] >= -0.005:
                continue
            idx = int(np.argmin(((V - pt) ** 2).sum(1)))   # nearest vertex = stable index across identities
            res[sp["name"]] = dict(vertex=idx, rest=[round(float(x), 4) for x in V[idx]])
            break
    return res


def positions(vertices, table):
    """vertices (..., n_verts, 3) -> {landmark: (..., 3)}"""
    return {k: vertices[..., v["vertex"], :] for k, v in table.items()}


def load():
    return json.loads(OUT.read_text(encoding="utf-8"))


def for_lod(lod, table1, glb=None):
    """Same landmarks on another LOD's topology: nearest vertex to the LOD1 landmark on the MEAN body.
    Vertex indices are shape-independent (all MHR bodies share the topology), so this is computed once."""
    glb = glb or ROOT / "out" / f"mhr_rest_lod{lod}_s.glb"
    V, _, _ = rest_mesh(glb)
    return {k: dict(vertex=int(np.argmin(((V - np.array(v["rest"])) ** 2).sum(1))), rest=v["rest"]) for k, v in table1.items()}


if __name__ == "__main__":
    res = compute()
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for lod in (2, 3):
        p = ROOT / "out" / f"mhr_rest_lod{lod}_s.glb"
        if p.exists():
            (OUT.parent / f"landmarks_lod{lod}.json").write_text(json.dumps(for_lod(lod, res), indent=1), encoding="utf-8")
    print(f"{len(res)} landmarks -> {OUT}")
    for k, v in res.items():
        print(f"  {k:18s} vertex {v['vertex']:6d}  rest {v['rest']}")
