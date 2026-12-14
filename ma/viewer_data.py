"""Viewer JSON v2 + per-person rigged body (.glb) export."""
import base64
import json
import re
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


def smooth_pose_params(mp, fps):
    """Joint rotations of the 3D body (MHR pose parameters 6..135; root and bone scales untouched): the same
    peak-preserving One-Euro filter as the stick figure, per parameter, zero phase. SAM's per-frame head/neck
    rotations jitter 2-3x more where a fighter is half hidden (Frazier behind Ali). fps: frames per REAL second."""
    from .smoothing import zero_phase
    mp = np.asarray(mp, np.float64).copy()
    if len(mp) < 5:
        return mp
    rot = np.unwrap(mp[:, 6:136], axis=0)
    mp[:, 6:136] = zero_phase(rot, fps, min_cutoff=1.5, beta=0.5)
    return mp


def export_glb(person_sk, out_path, fps, lod=3, identity=None, smooth_fps=None):
    """MHR params of one tracked person -> animated skinned .glb (runs in the py3.12 MHR env)."""
    npz = out_path.with_suffix(".npz")
    # body shape: fitted to the fighter's published measurements (ma/bodyshape.py) when known, else SAM 3D Body's
    # own estimate (median over the clip). Size: the skeleton the mesh is aligned to is scaled to his real height.
    ident = np.asarray(person_sk["shape"] if identity is None else identity, np.float32).reshape(-1)
    mp = person_sk["mhr_params"]
    if smooth_fps:
        mp = smooth_pose_params(mp, smooth_fps)
    np.savez(npz, model_parameters=np.asarray(mp, np.float32), identity_coeffs=ident)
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


def footstep_odometry(k, K, fps, h_thr=0.04, v_rel_thr=0.6, contacts=None, return_locked=False):
    """Per-frame horizontal correction (N, 2) [dx, dz] that keeps planted feet fixed on the floor."""
    from scipy.signal import savgol_filter
    n = len(k)
    pel = k[:, [K["l_hip"], K["r_hip"]]].mean(1)
    feet, planted = {}, {}
    for s in "lr":
        idx = [K[x] for x in (f"{s}_heel", f"{s}_big_toe", f"{s}_toe") if x in K]
        f = k[:, idx].mean(1)
        low = k[:, idx, 1].min(1)
        rel_v = np.linalg.norm(np.gradient((f - pel)[:, [0, 2]], axis=0), axis=1) * fps
        m = (low < h_thr) & (rel_v < v_rel_thr)
        # remove flicker: runs shorter than 3 frames
        out, start = m.copy(), None
        for i in range(n + 1):
            v = m[i] if i < n else False
            if v and start is None:
                start = i
            if not v and start is not None:
                if i - start < 3:
                    out[start:i] = False
                start = None
        if contacts is not None and len(contacts) == n:      # image-based contacts (preferred)
            out = contacts[:, 0 if s == "l" else 1].astype(bool)
        feet[s], planted[s] = f[:, [0, 2]], out
        planted[s + "_v"] = rel_v
    corr = np.zeros((n, 2))
    locked = np.zeros(n, bool)
    for i in range(1, n):
        cand = [s for s in "lr" if planted[s][i] and planted[s][i - 1]]
        if cand:   # lock the stance foot: the planted foot moving least relative to the body
            s = min(cand, key=lambda q: planted[q + "_v"][i])
            corr[i] = corr[i - 1] + (feet[s][i - 1] - feet[s][i])
            locked[i] = True
        else:
            corr[i] = corr[i - 1]
    return (corr, locked) if return_locked else corr


def anchored_odometry(corr, locked, fps, tau_free=0.3, tau_planted=3.0):
    """Foot lock that does not drift away from where the camera saw the person (camera-compensated clips).
    While a foot is planted the correction follows the lock exactly (no sliding) and relaxes only very slowly;
    while no foot is planted (stepping, hopping) it relaxes quickly back to 0 = camera position, invisible."""
    F = np.zeros_like(corr)
    a_free, a_pl = np.exp(-1 / (tau_free * fps)), np.exp(-1 / (tau_planted * fps))
    for i in range(1, len(corr)):
        F[i] = (F[i - 1] + corr[i] - corr[i - 1]) * (a_pl if locked[i] else a_free)
    return F


def clip_title(clip, athlete=None, opponent=None):
    """'Mike Tyson vs. Peter McNeeley (0:05-0:13)' for the clip menu; the clip id stays the file name."""
    m = re.search(r"_(\d+)-(\d+)$", clip)
    rng = f" ({int(m.group(1)) // 60}:{int(m.group(1)) % 60:02d}-{int(m.group(2)) // 60}:{int(m.group(2)) % 60:02d})" if m else ""
    who = f"{athlete} vs. {opponent}" if athlete and opponent else (athlete or clip)
    return who + rng


def write_index(vdir):
    """Clip menu: [{id, title}] for every viewer data file."""
    items = []
    for f in sorted(vdir.glob("*.json")):
        if f.stem == "index":
            continue
        title = f.stem
        try:
            with open(f, encoding="utf-8") as fh:
                head = fh.read(4000)
            m = re.search(r'"title":\s*"([^"]+)"', head)
            title = m.group(1) if m else title
        except OSError:
            pass
        items.append({"id": f.stem, "title": title})
    (vdir / "index.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")


def build(vp, fps, roles, sk, events_by_tid, combos_by_tid, meta, backend, kp_names, glbs=None, rig=None,
          calib=None, cam_motion=None, qa=None, display_upsample=3, analytics=None, title=None, names=None,
          timebase=None):
    people = []
    # virtual markers (anatomical landmarks) travel with the keypoints, as extra points named "m_<landmark>"
    mnames = next((sk[t_]["marker_names"] for t_ in roles if "marker_names" in sk[t_]), None)
    if mnames and all("markers" in sk[t_] for t_ in roles):
        kp_names = list(kp_names) + [f"m_{n}" for n in mnames]
    else:
        mnames = None
    for tid, role in roles.items():
        s = sk[tid]
        xyz = s["xyz"] + s.get("root", np.zeros((len(s["xyz"]), 3)))[:, None, :]
        if mnames:
            xyz = np.concatenate([xyz, s["markers"]], axis=1)
        p = dict(_contacts=s.get("contacts"), _cc=bool(s.get("camera_compensated")), _ring=bool(s.get("in_ring")),
                 _cam=s.get("ring_camera"), _gv=bool(s.get("gvhmr")),
                 contacts=(np.asarray(s["contacts"]).astype(int).tolist() if s.get("contacts") is not None else None), role=role, frames=[int(f) for f in s["frames"]], stance=meta[tid].get("stance"),
                 forward=meta[tid].get("forward"), kp3d=np.round(xyz, 3).tolist(),
                 events=[{**{k: ev[k] for k in ("label", "token", "side", "target", "frame_start", "frame_peak",
                                                "frame_end", "confidence")},
                          "flags": ev.get("quality_flags", [])} for ev in events_by_tid[tid]],
                 combos=[{k: c[k] for k in ("tokens", "gaps_ms", "t_start", "t_end")} for c in combos_by_tid[tid]])
        if s.get("knockdowns"):
            p["knockdowns"] = s["knockdowns"]
        if s.get("hits"):
            p["hits"] = s["hits"]
        if s.get("llm_knockdowns"):
            p["llm_knockdowns"] = s["llm_knockdowns"]           # knockdowns the AI check saw
        if s.get("llm_bad_frames"):
            p["llm_bad_frames"] = s["llm_bad_frames"]           # frames where the AI says the skeleton is off
        if s.get("proj2d") is not None:
            p["proj2d"] = s["proj2d"]          # MHR70 joints in each frame of the video (0..1 image coords)
        p["unclassified"] = [{k: r[k] for k in ("hand", "frame_start", "frame_peak", "frame_end", "reasons")}
                             for r in meta[tid].get("rejected", [])]
        if analytics and tid in analytics:
            p["analytics"] = analytics[tid]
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
        if not soles:
            continue
        if p.get("_ring"):
            # placed upstream (ring + GVHMR path + separation): the analysed geometry IS the displayed geometry
            p["placement"] = "ring" + ("+gvhmr" if p.get("_gv") else "")
            p.pop("_contacts", None)
            continue
        k = np.array(p["kp3d"])
        low = k[:, soles, 1].min(1)
        n_ = len(low)
        wdw = max(5, int(0.2 * fps) | 1)
        dy = -(savgol_filter(low, min(wdw, n_ - (1 - n_ % 2)), 2) if n_ >= 7 else low)
        # (calibrated clips too: feet must never sink below the floor; smoothed, so short hops survive)
        k[..., 1] += dy[:, None]
        # footstep odometry (no sliding): while a foot is planted it must stay on its spot; the body is shifted
        # horizontally each frame by the planted foot's apparent motion (both planted: average). Removes camera
        # pans and depth wobble; travel through the room then only comes from steps.
        dxz, lk = footstep_odometry(k, K0, fps, contacts=p.pop('_contacts', None), return_locked=True)
        if p.pop("_cc", False):
            # camera-compensated clip: where the fighters stand (and how far apart) comes from the camera;
            # the foot lock must not let each fighter drift away on his own
            dxz = anchored_odometry(dxz, lk, fps)
        k[..., 0] += dxz[:, 0][:, None]
        k[..., 2] += dxz[:, 1][:, None]
        p["kp3d"] = np.round(k, 3).tolist()
        corr = np.stack([dxz[:, 0], dy, dxz[:, 1]], axis=1)
        if p.get("align"):
            a = np.array(p["align"]["t"])
            a += corr[:len(a)]
            p["align"]["t"] = a.tolist()
        p["grounded"] = True
        if p.get("_contacts") is not None:
            p.pop("_contacts")
        p["root_corr"] = np.round(corr, 4).tolist()
        print(f"      ground contact + footstep odometry ({p['role']}): vertical median {np.median(np.abs(dy)) * 100:.0f} cm,"
              f" horizontal correction range {np.ptp(dxz[:, 0]) * 100:.0f} x {np.ptp(dxz[:, 1]) * 100:.0f} cm")

    # two fighters: their body volumes must not pass through each other. Last step on the displayed geometry;
    # shifts mostly along the camera's line of sight (invisible in the image), see ma/collide.py
    if len(people) == 2 and all(p.get("_cam") for p in people) and not all(p.get("_ring") for p in people):
        from . import collide
        A_, B_ = people
        fa = {f: i for i, f in enumerate(A_["frames"])}
        fb = {f: i for i, f in enumerate(B_["frames"])}
        com = sorted(set(fa) & set(fb))
        if com:
            Jc = dict(K0)
            for s_, a_ in (("l", "l_hand_9"), ("r", "r_hand_9")):
                if a_ in Jc:
                    Jc[f"{s_}_fist"] = Jc[a_]
            ia, ib = [fa[f] for f in com], [fb[f] for f in com]
            kA, kB = np.array(A_["kp3d"]), np.array(B_["kp3d"])
            dA, dB = collide.resolve(kA[ia], kB[ib], Jc, np.array(A_["_cam"]), np.array(B_["_cam"]), fps)
            for p_, idx, d_, k_ in ((A_, ia, dA, kA), (B_, ib, dB, kB)):
                full = np.zeros((len(k_), 3))
                full[idx] = d_
                p_["kp3d"] = np.round(k_ + full[:, None, :], 3).tolist()
                if p_.get("align"):
                    a_ = np.array(p_["align"]["t"])
                    a_ += full[:len(a_)]
                    p_["align"]["t"] = a_.tolist()
                if p_.get("root_corr"):
                    p_["root_corr"] = np.round(np.array(p_["root_corr"]) + full, 4).tolist()
    for p in people:
        p.pop("_cam", None)
    # centre the scene on the athlete's average floor position (ring centre); shift everything consistently
    ath = next((p for p in people if p["role"] == "athlete"), people[0])
    K = {n: i for i, n in enumerate(kp_names)}
    hips = np.array(ath["kp3d"])[:, [K["l_hip"], K["r_hip"]]].mean(1)
    cx, cz = float(np.median(hips[:, 0])), float(np.median(hips[:, 2]))
    if all(p.get("_ring") for p in people):        # registered on the real ring: its coordinates ARE the scene
        cx = cz = 0.0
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
            # display = interpolation between frames only; smoothing belongs to the optimiser and GVHMR
            # the mesh gets the same peak-preserving One-Euro filter as the analysed points (ma/smoothing.py)
            size = smooth_resample(baked, baked, factor=display_upsample, fps=fps, smooth=True)
            print(f"      display smoothing: x{display_upsample} spline keyframes, glb {size / 1e6:.2f} MB")
            p["glb_b64"] = base64.b64encode(baked.read_bytes()).decode()
            p.pop("align")
    for p in people:
        p.pop("_contacts", None)
        p.pop("_cc", None)
        p.pop("_ring", None)
        p.pop("_gv", None)
    ring_scale = next((float(sk[t_].get("ring_scale", 1.0)) for t_ in roles if sk[t_].get("in_ring")), 1.0)
    ring_pseudo = any(sk[t_].get("ring_pseudo") for t_ in roles)
    data = {"title": title or vp.stem, "names": names or {}, "timebase": timebase or {}, "ring_scale": ring_scale, "ring_pseudo": ring_pseudo, "version": 2, "fps": fps, "scene_offset": [-cx, 0, -cz], "backend": backend, "kp_names": kp_names, "people": people,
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
    write_index(vdir)
    return data
