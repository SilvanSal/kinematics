"""GVHMR (world-grounded human motion, zju3dv, SIGGRAPH Asia 2024) as the trajectory + foot-contact backbone.

Why: SAM 3D Body works frame by frame, so its body position jitters (depth +-10 %) and feet slide. GVHMR is a
video model trained to predict where a person moves in the world, with contact-aware post-processing that keeps
standing feet still. We keep SAM for the detailed body (MHR mesh, landmarks) and take from GVHMR:
  - the pelvis path over the floor (how the fighter actually travels)
  - which joints are static (its foot-contact signal)
The GVHMR path lives in its own world frame (per person); it is fitted onto the ring-placed path (rotation about
up + translation, robust least squares), so it keeps the image/ring anchoring but loses the jitter and sliding.

Runs in its own environment (.venv-gvhmr, tools/gvhmr_run.py). Licence: research / non-commercial (zju3dv);
body models SMPL / SMPL-X: registration on the MPI sites (done by the user, 2026-12-13).
"""
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GV = ROOT / "third_party" / "GVHMR"
PY = ROOT / ".venv-gvhmr" / "Scripts" / "python.exe"
CKPTS = ["gvhmr/gvhmr_siga24_release.ckpt", "hmr2/epoch=10-step=25000.ckpt", "vitpose/vitpose-h-multi-coco.pth",
         "body_models/smplx/SMPLX_NEUTRAL.npz"]


def available():
    missing = [c for c in CKPTS if not (GV / "inputs" / "checkpoints" / c).exists()]
    return (PY.exists() and not missing), missing


def run(video, tracks, roles, cam, fps, out_dir, log=True):
    """-> {tid: dict of arrays} or {} if GVHMR is not installed."""
    ok, missing = available()
    if not ok:
        if log:
            print(f"      GVHMR not available (missing {missing}) -> trajectory from the ring placement only")
        return {}
    out_dir = Path(out_dir)
    res = {}
    todo = {}
    for tid, role in roles.items():
        f = out_dir / f"gvhmr_{role}.npz"
        if f.exists():
            res[tid] = dict(np.load(f))
        else:
            todo[role] = tid
    if todo:
        step = max(1, int(round(fps / 30)))                    # GVHMR is trained at 30 fps
        job = dict(video=str(Path(video).resolve()), step=step, focal=float(cam["focal"]),
                   zoom=np.asarray(cam["zoom"]).tolist(), cam_R=np.asarray(cam["R"]).tolist(),
                   people={role: dict(frames=np.asarray(tracks[tid]["frames"]).astype(int).tolist(),
                                      boxes=np.asarray(tracks[tid]["boxes"]).tolist()) for role, tid in todo.items()})
        jp = out_dir / "gvhmr_job.json"
        jp.write_text(json.dumps(job), encoding="utf-8")
        r = subprocess.run([str(PY), str(ROOT / "tools" / "gvhmr_run.py"), str(jp), str(out_dir)], cwd=GV,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print("      GVHMR failed:\n" + r.stderr[-3000:])
            return res
        for line in r.stdout.splitlines():
            if line.startswith("gvhmr "):
                print("      " + line)
        for role, tid in todo.items():
            res[tid] = dict(np.load(out_dir / f"gvhmr_{role}.npz"))
    return res


def apply(sk, tid, g, fps, log=True):
    """Replace the fighter's floor path (pelvis x/z) by GVHMR's, fitted onto the current (ring) path."""
    from .pose3d_sam import K
    s = sk[tid]
    fr = np.asarray(s["frames"]).astype(int)
    gf = np.asarray(g["frames"]).astype(int)
    gp = np.asarray(g["joints_global"])[:, 0]                   # SMPL pelvis, GVHMR world (y up)
    gx = np.interp(fr, gf, gp[:, 0])
    gz = np.interp(fr, gf, gp[:, 2])
    G = np.stack([gx, gz], 1)
    pel = s["kp3d"][:, [K["l_hip"], K["r_hip"]]].mean(1)[:, [0, 2]]
    # robust 2D rigid fit G -> pel (rotation about up + translation), iteratively reweighted
    w = np.ones(len(G))
    for _ in range(5):
        mg, mp = (w[:, None] * G).sum(0) / w.sum(), (w[:, None] * pel).sum(0) / w.sum()
        H = ((G - mg) * w[:, None]).T @ (pel - mp)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        fit = (G - mg) @ R.T + mp
        res = np.linalg.norm(fit - pel, axis=1)
        w = 1.0 / np.maximum(res, 0.1)
    d = np.zeros((len(fr), 3))
    d[:, 0], d[:, 2] = fit[:, 0] - pel[:, 0], fit[:, 1] - pel[:, 1]
    for key in ("kp3d", "joints", "markers"):
        if key in s and s[key] is not None:
            s[key] = s[key] + d[:, None, :]
    s["xyz"] = s["kp3d"]
    from .ring import shift_cam
    shift_cam(s, d)
    if "static_conf" in g:                                       # GVHMR foot contact -> our contacts (l, r)
        sc = np.asarray(g["static_conf"])
        n_sc = len(sc)
        idx = np.clip(np.searchsorted(gf[:n_sc], fr), 0, n_sc - 1)
        # GVHMR static joints: (l_ankle, l_foot, r_ankle, r_foot, l_wrist, r_wrist) per its config
        l = sc[idx][:, :2].max(1) > 0.5
        r = sc[idx][:, 2:4].max(1) > 0.5
        s["contacts"] = np.stack([l, r], 1)
    s["gvhmr"] = True
    if log:
        print(f"      GVHMR path ({tid}): fitted onto the ring placement, median deviation {np.median(res) * 100:.0f} cm"
              + (f", foot contacts l {s['contacts'][:, 0].mean():.0%} r {s['contacts'][:, 1].mean():.0%}" if "static_conf" in g else ""))
