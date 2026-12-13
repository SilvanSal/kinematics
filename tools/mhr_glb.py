"""Run in .venv-mhr (Python 3.12 + pymomentum):  MHR parameters -> animated, skinned .glb  (+ rig info json)

  .venv-mhr\\Scripts\\python tools\\mhr_glb.py motion.npz out.glb --fps 24 --lod 3
  .venv-mhr\\Scripts\\python tools\\mhr_glb.py --rest out_rest.glb --lod 3          # mean shape, rest pose

motion.npz: model_parameters [N,204], identity_coeffs [45]
Writes <out>.rig.json: joint names, parents, rest (bind) positions in glTF space; used by the viewer
for marker placement and by the pipeline for aligning the glb with the keypoints.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "MHR" / "tools" / "mhr_export"))
from export_gltf import save_gltf  # noqa: E402

ASSETS = ROOT / "models" / "mhr" / "assets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?")
    ap.add_argument("output")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--lod", type=int, default=3)
    ap.add_argument("--rest", action="store_true")
    a = ap.parse_args()

    import pymomentum.geometry as pym
    from mhr.io import get_mhr_fbx_path, get_mhr_model_path
    full = pym.Character.load_fbx(str(get_mhr_fbx_path(ASSETS, a.lod)), str(get_mhr_model_path(ASSETS)),
                                  load_blendshapes=True)
    nb = full.blend_shape.shape_vectors.shape[0]        # 45 identity + 72 face expression
    if a.rest or not a.input:
        mp, ident = np.zeros((1, 204), np.float32), np.zeros(45, np.float32)
    else:
        d = np.load(a.input)
        mp, ident = d["model_parameters"].astype(np.float32), d["identity_coeffs"].astype(np.float32)
    # bake this person's identity shape into the mesh -> no morph targets in the glb (much smaller file)
    weights = np.zeros(nb, np.float32)
    weights[:45] = ident
    ch = full.bake_blend_shape(weights)
    assert ch.parameter_transform.size == mp.shape[1], (ch.parameter_transform.size, mp.shape)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_gltf(ch, out, mp, fps=a.fps)

    sk = ch.skeleton
    rig = {"joint_names": list(sk.joint_names), "parents": [int(p) for p in sk.joint_parents],
           "n_vertices": int(ch.mesh.vertices.shape[0]), "lod": a.lod, "frames": int(mp.shape[0])}
    out.with_suffix(".rig.json").write_text(json.dumps(rig, indent=1), encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB), {mp.shape[0]} frames, {len(rig['joint_names'])} joints, "
          f"{rig['n_vertices']} vertices")


if __name__ == "__main__":
    main()
