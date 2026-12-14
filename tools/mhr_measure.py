"""Run in .venv-mhr: body measurements of MHR identity shapes (rest pose), and the per-component effect.

  .venv-mhr\\Scripts\\python tools\\mhr_measure.py [npz_with_identity_coeffs ...]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "models" / "mhr" / "assets"


def load(lod=3):
    import pymomentum.geometry as pym
    from mhr.io import get_mhr_fbx_path, get_mhr_model_path
    full = pym.Character.load_fbx(str(get_mhr_fbx_path(ASSETS, lod)), str(get_mhr_model_path(ASSETS)),
                                  load_blendshapes=True)
    base = np.asarray(full.blend_shape.base_shape, np.float64)
    vec = np.asarray(full.blend_shape.shape_vectors, np.float64)[:45]
    faces = np.asarray(full.mesh.faces, np.int64)
    return full, base, vec, faces


def volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


if __name__ == "__main__":
    full, base, vec, faces = load()
    print("base", base.shape, "vec", vec.shape, "faces", faces.shape, "units: extent", base.max(0) - base.min(0))
    for p in sys.argv[1:]:
        c = np.load(p)["identity_coeffs"].astype(np.float64)
        v = base + np.tensordot(c, vec, 1)
        print(p, "coeffs", np.round(c[:8], 2), "extent", np.round(v.max(0) - v.min(0), 1), "vol", round(volume(v, faces), 1))
    v0 = base
    print("mean shape vol", volume(v0, faces))
