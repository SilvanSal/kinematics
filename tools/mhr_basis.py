"""Run in .venv-mhr: linear shape basis of one person's MHR body in a neutral standing pose.

  .venv-mhr\\Scripts\\python tools\\mhr_basis.py person.npz basis.npz

person.npz: model_parameters [N,204] (only the bone-scale parameters 136: are used, median over frames).
basis.npz:  base [V,3] cm, vecs [45,V,3] (posed mesh = base + sum c_i vecs_i; linear because skinning is linear
            in the rest vertices), faces, dominant skinning joint per vertex, joint names + positions.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from mhr_measure import load  # noqa: E402

N_ID = 45
SCALES = slice(136, 204)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    import pymomentum.geometry as pym
    full, _, _, faces = load()
    nb = full.blend_shape.shape_vectors.shape[0]
    mp = np.zeros(204, np.float32)
    d = np.load(src)
    if "model_parameters" in d:
        mp[SCALES] = np.median(d["model_parameters"][:, SCALES], axis=0)

    def posed(ident):
        w = np.zeros(nb, np.float32)
        w[:N_ID] = ident
        ch = full.bake_blend_shape(w)
        jp = ch.parameter_transform.apply(mp)
        return ch, np.asarray(ch.pose_mesh(jp).vertices, np.float64)

    ch0, base = posed(np.zeros(N_ID, np.float32))
    vecs = np.zeros((N_ID,) + base.shape)
    for i in range(N_ID):
        e = np.zeros(N_ID, np.float32)
        e[i] = 1.0
        vecs[i] = posed(e)[1] - base
    sw = ch0.skin_weights
    idx, wt = np.asarray(sw.index), np.asarray(sw.weight)
    dom = idx[np.arange(len(idx)), wt.argmax(1)]
    pos = np.asarray(pym.model_parameters_to_positions(ch0, mp, np.arange(len(ch0.skeleton.joint_names)),
                                                       np.zeros((len(ch0.skeleton.joint_names), 3), np.float32)))
    np.savez(dst, base=base, vecs=vecs, faces=faces, dominant=dom, joint_names=np.array(ch0.skeleton.joint_names),
             joints=pos)
    print(f"basis: {base.shape[0]} vertices, height {np.ptp(base[:, 1]):.1f} cm")


if __name__ == "__main__":
    main()
