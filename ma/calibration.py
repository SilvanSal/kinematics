"""Scene calibration + foot-locked positioning for a STATIC camera.

Pipeline
  1. Lens: focal length from the video's metadata (iPhone files) or self-calibrated: the field of view for which
     the feet land on one flat floor and the body stands upright on it.
  2. Per-frame metric position: the 3D skeleton (metric, camera-oriented, from the 3D model) is placed in front of
     the camera so its projection matches the 2D keypoints -> translation T(t) in metres (linear least squares).
  3. Floor: plane fitted through the lowest foot points over the clip -> camera height + tilt; world frame Y-up.
  4. Foot contacts: a foot is planted when it is on the floor and (almost) not moving.
  5. Foot locking: while a foot is planted it must not slide; the body's position is corrected so the planted foot
     stays on its footprint. Between contacts the correction is interpolated, so jumps and steps keep their shape.
Outputs: world-space skeleton (metres, Y up), root path, camera pose, footprints (contacts) with step lengths.
"""
import json
import re
import subprocess

import numpy as np
from scipy.signal import savgol_filter

# 2D (COCO, YOLO) <-> 3D joint names used for the alignment
COCO = {"nose": 0, "l_ear": 3, "r_ear": 4, "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
        "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12, "l_knee": 13, "r_knee": 14, "l_ankle": 15,
        "r_ankle": 16}


# ------------------------------------------------------------------------------------------ 1. lens
def focal_from_metadata(path, width, height):
    """35 mm-equivalent focal length from QuickTime/EXIF-like tags (iPhone) -> fx in pixels, else None."""
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        txt = subprocess.run([ff, "-hide_banner", "-i", str(path), "-f", "ffmetadata", "-"], capture_output=True,
                             text=True, errors="ignore").stdout + subprocess.run(
            [ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="ignore").stderr
    except Exception:
        return None
    m = re.search(r"focal_length[._]35mm[._]equivalent\s*[=:]\s*([\d.]+)", txt, re.I)
    if m:
        f35 = float(m.group(1))
        return f35 / 36.0 * max(width, height)          # 35 mm full frame: 36 mm along the long side
    return None


def K_from_fov(hfov_deg, width, height):
    """Intrinsics from a field of view measured along the LONG image side (phone videos can be portrait)."""
    f = 0.5 * max(width, height) / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


# ------------------------------------------------------------------------------------------ 2. translation
def solve_translation(X, uv, w, K):
    """X (J,3) camera-oriented skeleton (origin anywhere), uv (J,2) pixels, w (J,) weights -> T (3,) such that
    project(X + T) ~ uv. Linear: (u-cx)(Xz+Tz) = fx(Xx+Tx), (v-cy)(Xz+Tz) = fy(Xy+Ty)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    du, dv = uv[:, 0] - cx, uv[:, 1] - cy
    A = np.zeros((2 * len(X), 3))
    b = np.zeros(2 * len(X))
    A[0::2, 0], A[0::2, 2] = fx, -du
    b[0::2] = du * X[:, 2] - fx * X[:, 0]
    A[1::2, 1], A[1::2, 2] = fy, -dv
    b[1::2] = dv * X[:, 2] - fy * X[:, 1]
    W = np.repeat(w, 2)
    T, *_ = np.linalg.lstsq(A * W[:, None], b * W, rcond=None)
    return T


def translations(Xseq, uvseq, wseq, K):
    return np.array([solve_translation(X, uv, w, K) for X, uv, w in zip(Xseq, uvseq, wseq)])


# ------------------------------------------------------------------------------------------ 3. floor
def fit_plane(P, keep=0.7, iters=3):
    """Robust plane through points: trimmed SVD. Returns (unit normal n, offset d) with n.p + d = 0, rms."""
    P = P[~np.isnan(P).any(1)]
    idx = np.arange(len(P))
    for _ in range(iters):
        c = P[idx].mean(0)
        _, s, vt = np.linalg.svd(P[idx] - c)
        n = vt[2]
        r = np.abs((P - c) @ n)
        idx = np.argsort(r)[:max(3, int(keep * len(P)))]
    spread = s[1] / max(len(idx), 1) ** 0.5            # in-plane spread of the 2nd axis (degeneracy check)
    return n, -n @ c, float(np.sqrt(np.mean(r[idx] ** 2))), float(spread)


# ------------------------------------------------------------------------------------------ main
def _odd(n):
    return max(5, int(n) | 1)


def calibrate(xyz_cam, names, kp2d, fps, width, height, focal_px=None, athlete_height_m=None, default_hfov=60.0,
              has_translation=False, verbose=True):
    """xyz_cam (N,J,3): metric skeleton per frame in CAMERA orientation (x right, y down, z forward), any origin.
    names: joint names of xyz_cam. kp2d (N,17,3) COCO pixels + confidence for the same frames."""
    J = {n: i for i, n in enumerate(names)}
    pairs = [(J[n], c) for n, c in COCO.items() if n in J]
    j3, j2 = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    X = xyz_cam.copy()

    # optional: scale the skeleton to the athlete's known height (monocular scale is otherwise a model guess)
    def body_height(Xs):
        mid = lambda a, b: (Xs[:, J[a]] + Xs[:, J[b]]) / 2
        leg = np.linalg.norm(Xs[:, J["l_hip"]] - Xs[:, J["l_knee"]], axis=1) + \
            np.linalg.norm(Xs[:, J["l_knee"]] - Xs[:, J["l_ankle"]], axis=1)
        torso = np.linalg.norm(mid("l_shoulder", "r_shoulder") - mid("l_hip", "r_hip"), axis=1)
        head = np.linalg.norm(Xs[:, J["nose"]] - mid("l_shoulder", "r_shoulder"), axis=1)
        return float(np.median(leg + torso + head)) * 1.13      # + ankle-to-floor and crown above the nose
    h_est = body_height(X)
    scale = athlete_height_m / h_est if athlete_height_m else 1.0
    X *= scale

    feet = [n for n in ("l_heel", "r_heel", "l_toe", "r_toe", "l_ankle", "r_ankle") if n in J]
    up_body = -np.median(((X[:, J["l_shoulder"]] + X[:, J["r_shoulder"]]) / 2 -
                          (X[:, J["l_ankle"]] + X[:, J["r_ankle"]]) / 2), axis=0)
    up_body = -up_body / np.linalg.norm(up_body)            # points "up" in camera coords (negative y-ish)

    def evaluate(K):
        T = np.zeros((len(X), 3)) if has_translation else \
            translations(X[:, j3], kp2d[:, j2, :2], np.clip(kp2d[:, j2, 2], 0, 1) ** 2, K)
        P = X + T[:, None, :]
        F = P[:, [J[n] for n in feet]]
        low = F[np.arange(len(F)), np.argmin(F @ up_body, axis=1)]   # lowest foot point per frame
        n, d, rms, spread = fit_plane(low)
        if n @ up_body < 0:
            n, d = -n, -d
        tilt = np.degrees(np.arccos(np.clip(n @ up_body, -1, 1)))
        return dict(K=K, T=T, n=n, d=d, rms=rms, spread=spread, tilt=tilt)


    # Lens: metadata or a default. (Focal length and distance trade off almost perfectly for a single person in a
    # static shot, so the FOV is NOT self-calibrated; distances toward/away from the camera scale with this choice.)
    if focal_px:
        K = np.array([[focal_px, 0, width / 2], [0, focal_px, height / 2], [0, 0, 1.0]])
        fov_source = "metadata"
    else:
        K = K_from_fov(default_hfov, width, height)
        fov_source = f"default {default_hfov:.0f} deg (unknown lens)"
    best = evaluate(K)
    T = best["T"]
    # Floor orientation from the body (upright on average) - robust even when the feet move along a line;
    # the feet only set the floor height. The free plane fit is kept as a diagnostic.
    n = up_body
    P = X + T[:, None, :]
    F = P[:, [J[f] for f in feet]]
    low = F[np.arange(len(F)), np.argmin(F @ n, axis=1)]
    d = -np.percentile(low @ n, 10)
    floor_rms = float(np.sqrt(np.mean(np.clip(low @ n + d, None, 0.15) ** 2)))
    # ---- world frame: Y = floor normal (up), origin under the camera, camera looks toward -Z
    Y = n / np.linalg.norm(n)
    fwd = np.array([0, 0, 1.0]) - Y * Y[2]
    Zw = -fwd / np.linalg.norm(fwd)
    Xw = np.cross(Y, Zw)
    R = np.stack([Xw, Y, Zw])                          # rows: world axes in camera coords
    cam_height = float(d)                              # distance camera -> floor plane (n.p + d = 0, camera at 0)
    to_world = lambda P: P @ R.T + np.array([0, cam_height, 0])
    Pw = to_world(X + T[:, None, :])

    # ---- foot contacts and foot locking
    res = foot_lock(Pw, J, fps)
    Pw = Pw + res["correction"][:, None, :]
    # centre the scene on the athlete's average floor position (ring centre); camera position follows
    c = np.median((Pw[:, J["l_hip"]] + Pw[:, J["r_hip"]]) / 2, axis=0)
    shift = np.array([-c[0], 0, -c[2]])
    Pw = Pw + shift
    for fp in res["footprints"]:
        fp["pos"] = [round(float(fp["pos"][0] + shift[0]), 3), round(float(fp["pos"][1] + shift[2]), 3)]
    cam_pos = np.array([0, cam_height, 0]) + shift
    cam_look = R @ np.array([0, 0, 1.0])
    pitch = float(np.degrees(np.arcsin(-cam_look[1])))
    out = dict(xyz_world=Pw, K=K.tolist(), focal_px=float(K[0, 0]),
               hfov_deg=float(2 * np.degrees(np.arctan(0.5 * max(width, height) / K[0, 0]))),
               fov_source=fov_source, camera_height_m=cam_height, camera_pitch_deg=pitch,
               camera_pos=cam_pos.tolist(), camera_dir=cam_look.tolist(), floor_rms_m=floor_rms,
               free_plane_tilt_deg=best["tilt"], scale=scale, height_est_m=h_est * scale,
               footprints=res["footprints"], steps=res["steps"], contact=res["contact"],
               correction_m=float(np.abs(res["correction"][:, [0, 2]]).max()))
    if verbose:
        print(f"      calibration: FOV {out['hfov_deg']:.1f} deg ({out['fov_source']}), camera {cam_height:.2f} m high,"
              f" pitch {pitch:.1f} deg, feet-to-floor rms {floor_rms * 100:.1f} cm,"
              f" height est {out['height_est_m']:.2f} m")
        print(f"      foot locking: {len(res['footprints'])} footprints, {len(res['steps'])} steps,"
              f" max correction {out['correction_m'] * 100:.0f} cm")
    return out


def foot_lock(Pw, J, fps, h_thr=0.06, v_thr=0.35, min_len_s=0.08):
    """Detect planted feet and compute a per-frame horizontal+vertical correction that keeps them in place."""
    n = len(Pw)
    feet = {}
    for s in ("l", "r"):
        pts = [J[f"{s}_{p}"] for p in ("heel", "toe", "ankle") if f"{s}_{p}" in J]
        ctr = Pw[:, pts].mean(1)
        low = Pw[:, pts, 1].min(1)
        w = min(_odd(0.15 * fps), n - (1 - n % 2)) if n >= 7 else 0
        ctr_s = savgol_filter(ctr, w, 2, axis=0) if w else ctr
        speed = np.linalg.norm(np.gradient(ctr_s[:, [0, 2]], axis=0), axis=1) * fps
        floor = np.percentile(low, 5)
        planted = (low - floor < h_thr) & (speed < v_thr)
        planted = _clean(planted, int(min_len_s * fps))
        feet[s] = dict(ctr=ctr, low=low, planted=planted, floor=floor)

    # contact intervals -> anchors (footprints)
    footprints = []
    corr_h = np.full((n, 2, 2), np.nan)       # per foot, horizontal correction (x, z)
    corr_v = np.full((n, 2), np.nan)
    for k, s in enumerate(("l", "r")):
        f = feet[s]
        for a, b in _runs(f["planted"]):
            anchor = np.median(f["ctr"][a:b + 1][:, [0, 2]], axis=0)
            corr_h[a:b + 1, k] = anchor - f["ctr"][a:b + 1][:, [0, 2]]
            corr_v[a:b + 1, k] = -f["low"][a:b + 1]          # planted foot exactly on the floor (y = 0)
            footprints.append(dict(side=s, t0=a / fps, t1=b / fps, frame0=a, frame1=b,
                                   pos=[float(anchor[0]), float(anchor[1])]))
    # combine feet: mean of planted feet's corrections; interpolate gaps
    with np.errstate(all='ignore'):
        import warnings
        warnings.simplefilter('ignore', RuntimeWarning)
        ch = np.nanmean(corr_h, axis=1)
        cv = np.nanmean(corr_v, axis=1)
    ch = np.stack([_interp_nan(ch[:, 0]), _interp_nan(ch[:, 1])], axis=1)
    cv = _interp_nan(cv)
    if n >= 7:
        w = min(_odd(0.2 * fps), n - (1 - n % 2))
        ch = savgol_filter(ch, w, 2, axis=0)
        cv = savgol_filter(cv, w, 2)
    corr = np.stack([ch[:, 0], cv, ch[:, 1]], axis=1)

    # steps: consecutive footprints of the same foot
    footprints.sort(key=lambda f: f["t0"])
    steps = []
    for s in ("l", "r"):
        fps_s = [f for f in footprints if f["side"] == s]
        for p, q in zip(fps_s, fps_s[1:]):
            v = np.array(q["pos"]) - np.array(p["pos"])
            # positions here are before the anchor correction is applied to the body; anchors themselves are fixed
            steps.append(dict(side=s, t_lift=p["t1"], t_land=q["t0"], length_m=round(float(np.linalg.norm(v)), 3),
                              dx=round(float(v[0]), 3), dz=round(float(v[1]), 3)))
    steps.sort(key=lambda s: s["t_land"])
    contact = {s: feet[s]["planted"].astype(int).tolist() for s in feet}
    return dict(correction=corr, footprints=footprints, steps=steps, contact=contact)


def _runs(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if (not v or i == len(mask) - 1) and start is not None:
            out.append((start, i if v else i - 1))
            start = None
    return out


def _clean(mask, min_len):
    m = mask.copy()
    for a, b in _runs(m):
        if b - a + 1 < min_len:
            m[a:b + 1] = False
    for a, b in _runs(~m):                     # fill short gaps (flicker)
        if b - a + 1 < min_len and a > 0 and b < len(m) - 1:
            m[a:b + 1] = True
    return m


def _interp_nan(v):
    t = np.arange(len(v))
    good = ~np.isnan(v)
    if not good.any():
        return np.zeros_like(v)
    return np.interp(t, t[good], v[good])
