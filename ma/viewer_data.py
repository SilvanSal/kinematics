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
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from glb_strip import strip
    size = strip(out_path, out_path)
    print(f"      stripped glb: {size / 1e6:.2f} MB")
    return out_path


def align_glb(glb_path, person_sk):
    """Per-frame similarity transform glb-space -> our world space, fitted on the main body joints
    (SAM keeps the global orientation outside the exported MHR parameters). Residual ~1 mm."""
    import sys
    from scipy.spatial.transform import Rotation
    sys.path.insert(0, str(ROOT / "tools"))
    from glb_fk import joint_positions_all
    names, G = joint_positions_all(glb_path)
    skip = ("pinky", "ring", "middle", "index", "thumb", "tongue", "teeth", "jaw", "eye", "_null", "proc", "body_world")
    body = [i for i, n in enumerate(names) if not any(k in n for k in skip)]
    W = person_sk["joints"]
    qs, ts, ss, errs = [], [], [], []
    for i in range(min(len(G), len(W))):
        A, B = G[i, body], W[i, body]
        ma, mb = A.mean(0), B.mean(0)
        U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma))
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        R = U @ D @ Vt
        s = (S * np.diag(D)).sum() / ((A - ma) ** 2).sum()
        tr = mb - s * R @ ma
        errs.append(np.median(np.linalg.norm((s * (R @ A.T)).T + tr - B, axis=1)))
        q = Rotation.from_matrix(R).as_quat()               # x y z w
        if qs and np.dot(q, qs[-1]) < 0:
            q = -q                                          # keep quaternion sign continuous for slerp
        qs.append(q)
        ts.append(tr)
        ss.append(s)
    print(f"      mesh-to-keypoints alignment: median residual {np.median(errs) * 1000:.1f} mm")
    return {"q": np.round(qs, 5).tolist(), "t": np.round(ts, 4).tolist(), "s": np.round(ss, 4).tolist()}


def build(vp, fps, roles, sk, events_by_tid, combos_by_tid, meta, backend, kp_names, glbs=None, rig=None,
          calib=None, cam_motion=None, qa=None, display_upsample=3):
    people = []
    for tid, role in roles.items():
        s = sk[tid]
        xyz = s["xyz"] + s.get("root", np.zeros((len(s["xyz"]), 3)))[:, None, :]
        p = dict(role=role, frames=[int(f) for f in s["frames"]], stance=meta[tid].get("stance"),
                 forward=meta[tid].get("forward"), kp3d=np.round(xyz, 3).tolist(),
                 events=[{k: ev[k] for k in ("label", "token", "side", "target", "frame_start", "frame_peak",
                                             "frame_end", "confidence")} for ev in events_by_tid[tid]],
                 combos=[{k: c[k] for k in ("tokens", "gaps_ms", "t_start", "t_end")} for c in combos_by_tid[tid]])
        if qa and tid in qa:
            p["qa"] = {k: qa[tid][k] for k in ("status", "quality_score", "repaired", "flagged")}
        fw = meta[tid].get("footwork")
        if fw:
            p["footwork"] = [{k: e[k] for k in ("label", "token", "frame_start", "frame_end", "detail")} for e in fw["events"]]
            p["footwork_summary"] = fw["summary"]
        if calib and tid in calib:
            c = calib[tid]
            p["footprints"] = c["footprints"]
            p["steps"] = c["steps"]
            p["calibrated"] = True
        if glbs and tid in glbs:
            g = glbs[tid]
            p["glb_b64"] = base64.b64encode(Path(g["path"]).read_bytes()).decode()
            p["align"] = g.get("align") or align_glb(g["path"], s)
        people.append(p)
    # ground contact for uncalibrated (moving-camera) clips: in boxing at least one foot is practically always on
    # the floor, so each frame is shifted vertically until the lowest sole point touches y = 0 (smoothed 0.2 s).
    # Calibrated static-camera clips are already foot-locked and keep real jumps.
    from scipy.signal import savgol_filter
    K0 = {n: i for i, n in enumerate(kp_names)}
    soles = [K0[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe", "l_toe", "r_toe")
             if n in K0]
    for p in people:
        if p.get("calibrated") or not soles:
            continue
        k = np.array(p["kp3d"])
        low = k[:, soles, 1].min(1)
        n_ = len(low)
        wdw = max(5, int(0.2 * fps) | 1)
        dy = -(savgol_filter(low, min(wdw, n_ - (1 - n_ % 2)), 2) if n_ >= 7 else low)
        k[..., 1] += dy[:, None]
        p["kp3d"] = np.round(k, 3).tolist()
        if p.get("align"):
            a = np.array(p["align"]["t"])
            a[:, 1] += dy[:len(a)]
            p["align"]["t"] = a.tolist()
        p["grounded"] = True
        p["ground_dy"] = np.round(dy, 4).tolist()
        print(f"      ground contact ({p['role']}): vertical correction median {np.median(np.abs(dy)) * 100:.0f} cm, "
              f"max {np.abs(dy).max() * 100:.0f} cm")

    # centre the scene on the athlete's average floor position (ring centre); shift everything consistently
    ath = next((p for p in people if p["role"] == "athlete"), people[0])
    K = {n: i for i, n in enumerate(kp_names)}
    hips = np.array(ath["kp3d"])[:, [K["l_hip"], K["r_hip"]]].mean(1)
    cx, cz = float(np.median(hips[:, 0])), float(np.median(hips[:, 2]))
    for p in people:
        k = np.array(p["kp3d"])
        k[..., 0] -= cx
        k[..., 2] -= cz
        p["kp3d"] = np.round(k, 3).tolist()
        if p.get("align"):
            a = np.array(p["align"]["t"])
            a[:, 0] -= cx
            a[:, 2] -= cz
            p["align"]["t"] = np.round(a, 4).tolist()
        for fp in p.get("footprints", []):
            fp["pos"] = [round(fp["pos"][0] - cx, 3), round(fp["pos"][1] - cz, 3)]
    # bake alignment (incl. centring) into the glb root: ONE interpolated root motion, no spinning between frames
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from glb_bake_root import bake
    for p in people:
        if p.get("align") and glbs:
            tid = next(t_ for t_, r_ in roles.items() if r_ == p["role"])
            src = Path(glbs[tid]["path"])
            baked = src.with_name(src.stem + "_baked.glb")
            p95, mx = bake(src, baked, p["align"]["q"], p["align"]["t"], p["align"]["s"])
            print(f"      baked root motion into glb: root rotation step p95 {p95:.1f} deg, max {mx:.1f} deg")
            from glb_smooth import smooth_resample
            size = smooth_resample(baked, baked, factor=display_upsample)
            print(f"      display smoothing: x{display_upsample} spline keyframes, glb {size / 1e6:.2f} MB")
            p["glb_b64"] = base64.b64encode(baked.read_bytes()).decode()
            p.pop("align")
    data = {"version": 2, "fps": fps, "scene_offset": [-cx, 0, -cz], "backend": backend, "kp_names": kp_names, "people": people,
            "rig": RIG_MAP if glbs else None, "camera_motion": cam_motion}
    if glbs:
        lm = ROOT / "models" / "mhr" / "landmarks_lod3.json"
        if lm.exists():
            data["landmark_vertices"] = {k: v["vertex"] for k, v in json.loads(lm.read_text(encoding="utf-8")).items()}
    if calib:
        c = next(iter(calib.values()))
        data["camera"] = {k: c[k] for k in ("camera_pos", "camera_dir", "camera_height_m", "camera_pitch_deg",
                                             "hfov_deg", "fov_source")}
        data["camera"]["camera_pos"] = [c["camera_pos"][0] - cx, c["camera_pos"][1], c["camera_pos"][2] - cz]
    vdir = ROOT / "viewer" / "data"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / f"{vp.stem}.json").write_text(json.dumps(data), encoding="utf-8")
    names = sorted(p.stem for p in vdir.glob("*.json") if p.stem != "index")
    (vdir / "index.json").write_text(json.dumps(names), encoding="utf-8")
    return data
