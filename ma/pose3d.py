"""3D skeleton per track.

Phase-1 backend: MediaPipe Pose Landmarker (heavy) on the tracked person's crop -> metric 3D
"world" landmarks (hip-centred). Swappable later for SAM 3D Body / GVHMR (same output format).
Output coordinates: metres, Y up, X right (camera view), Z toward camera.
"""
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_heavy.task"

# Reduced joint set used everywhere downstream (name -> MediaPipe index)
JOINTS = {"nose": 0, "l_ear": 7, "r_ear": 8, "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13,
          "r_elbow": 14, "l_wrist": 15, "r_wrist": 16, "l_fist": 19, "r_fist": 20, "l_hip": 23,
          "r_hip": 24, "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28, "l_heel": 29,
          "r_heel": 30, "l_toe": 31, "r_toe": 32}
NAMES = list(JOINTS)
J = {n: i for i, n in enumerate(NAMES)}
BONES = [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
         ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("l_wrist", "l_fist"),
         ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("r_wrist", "r_fist"),
         ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_heel"), ("l_heel", "l_toe"), ("l_ankle", "l_toe"),
         ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_heel"), ("r_heel", "r_toe"), ("r_ankle", "r_toe"),
         ("nose", "l_ear"), ("nose", "r_ear")]


def _ensure_model():
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def _crop(frame, box, pad=0.25):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + pad)
    X1, Y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    X2, Y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return frame[Y1:Y2, X1:X2], (X1, Y1)


def lift_tracks(video_path, tracks, track_ids, fps):
    """Returns {tid: dict(frames, xyz (N,J,3), vis (N,J), root (N,3))}."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    opts = vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(_ensure_model())),
        running_mode=vision.RunningMode.IMAGE, num_poses=1)
    lms = {tid: vision.PoseLandmarker.create_from_options(opts) for tid in track_ids}
    lookup = {tid: {int(f): i for i, f in enumerate(tracks[tid]["frames"])} for tid in track_ids}
    raw = {tid: {"xyz": [], "vis": [], "hip2d": [], "torso2d": []} for tid in track_ids}

    cap = cv2.VideoCapture(str(video_path))
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for tid in track_ids:
            i = lookup[tid].get(fi)
            if i is None:
                continue
            crop, (ox, oy) = _crop(frame, tracks[tid]["boxes"][i])
            xyz = np.full((len(NAMES), 3), np.nan)
            vis = np.zeros(len(NAMES))
            if crop.size:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                res = lms[tid].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
                if res.pose_world_landmarks:
                    wl = res.pose_world_landmarks[0]
                    for k, n in enumerate(NAMES):
                        p = wl[JOINTS[n]]
                        xyz[k] = (p.x, -p.y, -p.z)
                        vis[k] = p.visibility or 0.0
            raw[tid]["xyz"].append(xyz)
            raw[tid]["vis"].append(vis)
            kp = tracks[tid]["kp"][i]  # COCO 2D for root estimate
            hip = (kp[11, :2] + kp[12, :2]) / 2
            sh = (kp[5, :2] + kp[6, :2]) / 2
            raw[tid]["hip2d"].append(hip)
            raw[tid]["torso2d"].append(np.linalg.norm(sh - hip))
        fi += 1
    cap.release()

    out = {}
    for tid in track_ids:
        xyz = np.array(raw[tid]["xyz"])
        vis = np.array(raw[tid]["vis"])
        xyz = _fill_and_smooth(xyz, fps)
        # approximate root motion: 2D hip motion scaled px -> m with the 3D torso length
        torso3d = np.nanmedian(np.linalg.norm(
            (xyz[:, J["l_shoulder"]] + xyz[:, J["r_shoulder"]]) / 2 - (xyz[:, J["l_hip"]] + xyz[:, J["r_hip"]]) / 2, axis=1))
        scale = torso3d / max(np.median(raw[tid]["torso2d"]), 1e-6)
        hip2d = np.array(raw[tid]["hip2d"])
        root = np.zeros((len(xyz), 3))
        root[:, 0] = hip2d[:, 0] * scale
        root[:, 0] = savgol_filter(root[:, 0], _win(fps, 0.25, len(root)), 2) if len(root) > 7 else root[:, 0]
        # feet on the floor: lowest foot point -> y = 0
        feet = xyz[:, [J["l_heel"], J["r_heel"], J["l_toe"], J["r_toe"]], 1]
        root[:, 1] = -np.nanmin(feet, axis=1)
        out[tid] = dict(frames=tracks[tid]["frames"], xyz=xyz, vis=vis, root=root, px_to_m=scale,
                        kp2d=tracks[tid]["kp"])
    return out


def _win(fps, seconds, n):
    w = max(5, int(round(fps * seconds)) | 1)
    return min(w, n - (1 - n % 2))


def _fill_and_smooth(xyz, fps):
    n = len(xyz)
    t = np.arange(n)
    for j in range(xyz.shape[1]):
        for c in range(3):
            v = xyz[:, j, c]
            good = ~np.isnan(v)
            if good.sum() >= 2:
                xyz[:, j, c] = np.interp(t, t[good], v[good])
    if n >= 7:
        xyz = savgol_filter(xyz, _win(fps, 0.12, n), 2, axis=0)
    return xyz
