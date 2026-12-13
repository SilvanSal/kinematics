"""Viewer JSON v2 + per-person rigged body (.glb) export."""
import base64
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# viewer names -> MHR rig joint names (for markers, gloves, head guides)
RIG_MAP = {"l_hip": "l_upleg", "r_hip": "r_upleg", "l_knee": "l_lowleg", "r_knee": "r_lowleg",
           "l_ankle": "l_talocrural", "r_ankle": "r_talocrural", "l_shoulder": "l_uparm", "r_shoulder": "r_uparm",
           "l_elbow": "l_lowarm", "r_elbow": "r_lowarm", "l_wrist": "l_wrist", "r_wrist": "r_wrist",
           "head": "c_head", "l_eye": "l_eye", "r_eye": "r_eye", "neck": "c_neck"}
MHR_PY = ROOT / ".venv-mhr" / "Scripts" / "python.exe"


def export_glb(person_sk, out_path, fps, lod=3):
    """MHR params of one tracked person -> animated skinned .glb (runs in the py3.12 MHR env)."""
    npz = out_path.with_suffix(".npz")
    np.savez(npz, model_parameters=person_sk["mhr_params"].astype(np.float32),
             identity_coeffs=np.asarray(person_sk["shape"], np.float32))
    r = subprocess.run([str(MHR_PY), str(ROOT / "tools" / "mhr_glb.py"), str(npz), str(out_path),
                        "--fps", str(fps), "--lod", str(lod)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    print("      " + r.stdout.strip())
    return out_path


def build(vp, fps, roles, sk, events_by_tid, combos_by_tid, meta, backend, kp_names, glbs=None, rig=None,
          calib=None, cam_motion=None):
    people = []
    for tid, role in roles.items():
        s = sk[tid]
        xyz = s["xyz"] + s.get("root", np.zeros((len(s["xyz"]), 3)))[:, None, :]
        p = dict(role=role, frames=[int(f) for f in s["frames"]], stance=meta[tid].get("stance"),
                 forward=meta[tid].get("forward"), kp3d=np.round(xyz, 3).tolist(),
                 events=[{k: ev[k] for k in ("label", "token", "side", "target", "frame_start", "frame_peak",
                                             "frame_end", "confidence")} for ev in events_by_tid[tid]],
                 combos=[{k: c[k] for k in ("tokens", "gaps_ms", "t_start", "t_end")} for c in combos_by_tid[tid]])
        if calib and tid in calib:
            c = calib[tid]
            p["footprints"] = c["footprints"]
            p["steps"] = c["steps"]
            p["calibrated"] = True
        if glbs and tid in glbs:
            g = glbs[tid]
            p["glb_b64"] = base64.b64encode(Path(g["path"]).read_bytes()).decode()
            if "align" in g:
                p["align"] = g["align"]
        people.append(p)
    data = {"version": 2, "fps": fps, "backend": backend, "kp_names": kp_names, "people": people,
            "rig": RIG_MAP if glbs else None, "camera_motion": cam_motion}
    if calib:
        c = next(iter(calib.values()))
        data["camera"] = {k: c[k] for k in ("camera_pos", "camera_dir", "camera_height_m", "camera_pitch_deg",
                                             "hfov_deg", "fov_source")}
    vdir = ROOT / "viewer" / "data"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / f"{vp.stem}.json").write_text(json.dumps(data), encoding="utf-8")
    names = sorted(p.stem for p in vdir.glob("*.json") if p.stem != "index")
    (vdir / "index.json").write_text(json.dumps(names), encoding="utf-8")
    return data
