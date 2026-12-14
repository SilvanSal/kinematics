"""3D backend: SAM 3D Body (Meta) -> MHR body model per frame.

Per tracked person and frame it stores:
  mhr_params (204)   MHR model parameters (joint angles + scales) -> drives the rigged mesh in the viewer
  shape (45)         identity (body shape); the clip median is used so the body doesn't change over time
  kp3d (70,3)        MHR70 keypoints incl. acromion, heels, toes  (metres, Y up, gravity-aligned)
  cam_t (3)          translation in camera space (for placing the person / two fighters in one scene)
Checkpoints are gated on Hugging Face: request access to facebook/sam-3d-body-dinov3 and run `hf auth login`.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "sam-3d-body"))

KP_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hip",
            "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_big_toe", "l_small_toe", "l_heel", "r_big_toe",
            "r_small_toe", "r_heel"] + [f"r_hand_{i}" for i in range(20)] + ["r_wrist"] + \
           [f"l_hand_{i}" for i in range(20)] + ["l_wrist", "l_olecranon", "r_olecranon", "l_cubital_fossa",
                                                 "r_cubital_fossa", "l_acromion", "r_acromion", "neck"]
K = {n: i for i, n in enumerate(KP_NAMES)}
# fist ~ middle finger first joint (MHR70: right_middle_first_joint=30, left=51)
K["r_fist"], K["l_fist"] = 30, 51


def load(repo="facebook/sam-3d-body-dinov3"):
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body_hf
    model, cfg = load_sam_3d_body_hf(repo)
    return SAM3DBodyEstimator(model, cfg)


def run(video_path, tracks, track_ids, fps, estimator=None, inference_type="body", log_every=10, refine=True,
        static_camera=False, size=None, raw_cache=None, height_m=None, contacts=None, cam_motion=None):
    import pickle
    from . import landmarks as LM
    if raw_cache is not None and raw_cache.exists():          # raw SAM outputs from an earlier run
        raws = pickle.loads(raw_cache.read_bytes())
        lm_table = LM.load()
        lm_idx = np.array([lm_table[k]["vertex"] for k in lm_table])
        est = estimator or (load() if refine else None)
        return _post(raws, tracks, track_ids, fps, est, lm_idx, list(lm_table), refine, static_camera, size, height_m, contacts,
                     cam_motion)
    est = estimator or load()
    lm_table = LM.load()                                  # virtual markers: landmark -> LOD1 vertex index
    lm_names = list(lm_table)
    lm_idx = np.array([lm_table[k]["vertex"] for k in lm_names])
    lookup = {tid: {int(f): i for i, f in enumerate(tracks[tid]["frames"])} for tid in track_ids}
    raw = {tid: {k: [] for k in ("frames", "mhr", "shape", "scale", "kp3d", "cam_t", "joints", "focal", "markers",
                                 "global_rot", "body_pose", "hand_pose")}
           for tid in track_ids}
    cap = cv2.VideoCapture(str(video_path))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    t_start = __import__("time").time()
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        present = [(tid, lookup[tid][fi]) for tid in track_ids if fi in lookup[tid]]
        if present:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes = np.stack([tracks[tid]["boxes"][i] for tid, i in present]).astype(np.float32)
            outs = est.process_one_image(rgb, bboxes=boxes, inference_type=inference_type)
            for (tid, _), o in zip(present, outs):
                r = raw[tid]
                r["frames"].append(fi)
                r["mhr"].append(o["mhr_model_params"])
                r["shape"].append(o["shape_params"])
                r["scale"].append(o["scale_params"])
                r["kp3d"].append(o["pred_keypoints_3d"])
                r["cam_t"].append(o["pred_cam_t"])
                r["joints"].append(o["pred_joint_coords"])
                r["focal"].append(o["focal_length"])
                assert o["pred_vertices"].shape[0] == 18439, "landmark indices are for MHR LOD1"
                r["markers"].append(o["pred_vertices"][lm_idx])
                r["global_rot"].append(o["global_rot"])
                r["body_pose"].append(o["body_pose_params"])
                r["hand_pose"].append(o["hand_pose_params"])
        if log_every and fi % log_every == 0:
            el = __import__("time").time() - t_start
            eta = f", ~{el / fi * (n_total - fi) / 60:.0f} min left" if fi and n_total else ""
            print(f"      SAM 3D Body: frame {fi}/{n_total}{eta}", flush=True)
        fi += 1
    cap.release()
    raws = {tid: {k: np.array(v) for k, v in raw[tid].items()} for tid in track_ids}
    if raw_cache is not None:
        raw_cache.write_bytes(pickle.dumps(raws))
    return _post(raws, tracks, track_ids, fps, est, lm_idx, lm_names, refine, static_camera, size, height_m, contacts, cam_motion)


def _post(raws, tracks, track_ids, fps, est, lm_idx, lm_names, refine, static_camera, size, height_m=None, contacts=None,
          cam_motion=None):
    lookup = {tid: {int(f): i for i, f in enumerate(tracks[tid]["frames"])} for tid in track_ids}
    if refine:
        from . import refine as RF
        from . import occlusion as OC
        cam_poses = None
        if cam_motion is not None and not static_camera:     # measured pan/tilt/zoom -> feet held still in 3D
            from . import camcomp
            foc = float(np.median(np.concatenate([np.ravel(raws[t]["focal"]) for t in track_ids])))
            A_ = camcomp.accumulate(cam_motion["T"], cam_motion["n"], cam_motion.get("shots"))
            cam_poses = camcomp.camera_poses(A_, cam_motion["w"], cam_motion["h"], focal=foc)
        for tid in track_ids:
            lk = lookup[tid]
            kp2d = np.stack([tracks[tid]["kp"][lk[int(f)]] for f in raws[tid]["frames"]])
            # hidden frames (referee / other fighter in front, re-joined gap): SAM pose replaced by interpolation,
            # their 2D keypoints ignored -> the optimiser fills in a plausible motion instead of a wrong pose
            occ = OC.detect(tracks, tid, raws[tid]["frames"])
            raws[tid] = {k_: (np.array(v_, copy=True) if isinstance(v_, np.ndarray) else v_) for k_, v_ in raws[tid].items()}
            n_fill = OC.fill(raws[tid], occ, fps=fps)
            kp2d = kp2d.copy()
            kp2d[occ, :, 2] = 0.0
            raws[tid]["occluded"] = occ
            if occ.any():
                print(f"      hidden frames ({tid}): {occ.sum()} ({occ.mean():.0%}), interpolated {n_fill}")
            h = height_m.get(tid) if isinstance(height_m, dict) else None
            con = None
            if contacts and tid in contacts:
                cc = np.array([contacts[tid].get(int(f), (False, False)) for f in raws[tid]["frames"]])
                con = {"l": cc[:, 0], "r": cc[:, 1]}
            cref = None
            if cam_poses is not None:
                fr_ = np.asarray(raws[tid]["frames"]).astype(int)
                cref = {"R": cam_poses[1][fr_], "zoom": cam_poses[0][fr_]}
            raws[tid] = RF.refine_chunked(raws[tid], kp2d, est, fps, lm_idx, static_camera=static_camera, size=size,
                                          height_m=h, contacts=con, cam_ref=cref)
    out = {tid: _finalise(raws[tid], fps, smooth=not refine) for tid in track_ids}
    for tid in track_ids:
        if raws[tid].get("occluded") is not None:
            out[tid]["occluded"] = np.asarray(raws[tid]["occluded"], bool)
    for r in out.values():
        r["marker_names"] = lm_names
    return out


def _odd(n):
    return max(5, int(n) | 1)


def _finalise(r, fps, smooth=True):
    """Camera coords (x right, y down, z forward) -> Y-up; add translation; gravity-align with the floor; smooth."""
    n = len(r["frames"])
    to_up = np.array([1.0, -1.0, -1.0])
    kp_cam = r["kp3d"] + r["cam_t"][:, None, :]          # camera frame (x right, y down, z forward), metres
    kp = kp_cam * to_up
    joints = (r["joints"] + r["cam_t"][:, None, :]) * to_up
    markers = (r["markers"] + r["cam_t"][:, None, :]) * to_up
    # gravity: fit a plane through the lowest foot points over the clip, rotate its normal to +Y
    feet = kp[:, [K["l_heel"], K["r_heel"], K["l_big_toe"], K["r_big_toe"]]].reshape(-1, 3)
    R = _floor_rotation(feet)
    kp, joints, markers = kp @ R.T, joints @ R.T, markers @ R.T
    floor_y = np.percentile(kp[:, [K["l_heel"], K["r_heel"], K["l_big_toe"], K["r_big_toe"]], 1], 3)
    kp[..., 1] -= floor_y
    joints[..., 1] -= floor_y
    markers[..., 1] -= floor_y
    if smooth and n >= 7:  # light smoothing (only without the per-clip optimisation, which already smooths)
        w = min(_odd(0.12 * fps), n - (1 - n % 2))
        kp = savgol_filter(kp, w, 2, axis=0)
        joints = savgol_filter(joints, w, 2, axis=0)
        markers = savgol_filter(markers, w, 2, axis=0)
        mhr = r["mhr"]          # never smooth MHR params directly: Euler angles wrap at +-180 deg
    else:
        mhr = r["mhr"]
    return dict(frames=r["frames"], kp3d=kp, kp3d_cam=kp_cam, markers_cam=r["markers"] + r["cam_t"][:, None, :],
                joints_cam=r["joints"] + r["cam_t"][:, None, :],
                joints=joints, markers=markers, mhr_params=mhr, mhr_params_raw=r["mhr"],
                shape=np.median(r["shape"], axis=0), scale=np.median(r["scale"], axis=0), floor_rot=R,
                cam_t=r["cam_t"], focal=r["focal"],
                # body parameters for the joint two-fighter fit (ma/jointfit.py), camera frame of each video frame
                fit=dict(global_rot=np.asarray(r["global_rot"]), body_pose=np.asarray(r["body_pose"]),
                         hand_pose=np.asarray(r["hand_pose"]), shape=np.median(r["shape"], axis=0),
                         scale=np.median(r["scale"], axis=0), cam_t=np.array(r["cam_t"], copy=True),
                         height_k=float(r.get("refine_log", {}).get("height_scale", {}).get("k", 1.0))))


def _floor_rotation(pts):
    """Rotation that maps the floor normal (estimated from low foot points) onto +Y."""
    pts = pts[~np.isnan(pts).any(1)]
    if len(pts) < 10:
        return np.eye(3)
    low = pts[pts[:, 1] <= np.percentile(pts[:, 1], 30)]
    c = low.mean(0)
    _, _, vt = np.linalg.svd(low - c)
    nrm = vt[2] * np.sign(vt[2][1] or 1)
    up = np.array([0.0, 1.0, 0.0])
    v, cth = np.cross(nrm, up), float(nrm @ up)
    if np.linalg.norm(v) < 1e-8 or cth < 0.8:  # degenerate or implausible tilt (>37 deg): keep camera frame
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + cth)


def smooth_translation(s, fps, seconds=0.25):
    """Monocular depth noise makes the whole body jump toward/away from the camera between frames (vibration).
    Smooth ONLY the body's translation (cam_t) with a zero-phase filter and move all point sets of the person by the
    same per-frame offset; the pose itself (punch peaks etc.) is untouched. Idempotent via a flag."""
    if s.get("translation_smoothed") or "cam_t" not in s or len(s["cam_t"]) < 7:
        return s
    n = len(s["cam_t"])
    w = min(_odd(seconds * fps), n - (1 - n % 2))
    sm = savgol_filter(s["cam_t"], w, 2, axis=0)
    d_cam = sm - s["cam_t"]                                        # camera frame (x right, y down, z forward)
    R = s.get("floor_rot", np.eye(3))
    d_world = (d_cam * np.array([1.0, -1.0, -1.0])) @ R.T
    for k in ("kp3d_cam", "markers_cam", "joints_cam"):
        if k in s:
            s[k] = s[k] + d_cam[:, None, :]
    for k in ("kp3d", "joints", "markers"):
        if k in s and s[k] is not None and len(s[k]) == n:
            s[k] = s[k] + d_world[:, None, :]
    if "xyz" in s and s["xyz"] is not s.get("kp3d"):
        s["xyz"] = s["xyz"] + d_world[:, None, :]
    else:
        s["xyz"] = s["kp3d"]
    s["cam_t"] = sm
    s["translation_smoothed"] = True
    return s
