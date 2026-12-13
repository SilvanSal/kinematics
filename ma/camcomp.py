"""Camera-motion compensation for moving (broadcast) cameras: pan, tilt and zoom.

SAM 3D Body works per frame with ONE assumed lens. When the camera zooms in by 2x, the fighters look twice as big,
so SAM puts them at half the distance: everybody "walks toward the camera". When it pans, everybody slides
sideways. Both are camera motion, not fighter motion.

The background (ropes, crowd, ring posts) shows the camera motion directly: per frame a 2D similarity transform
(contact.background_transforms, people masked out). From the accumulated transform we get, per frame:
  zoom z_f  : focal length relative to the reference frame -> true depth = SAM depth * z_f
              (lateral offsets are unaffected: x = (u - cx) * depth / focal, both scale by z_f)
  rotation  : pan/tilt as a 3D rotation, from pixel rays of frame f vs the same background in the reference frame
Every person is then expressed in the reference camera (first frame of the shot). The same correction applies to
everybody, so the distance between the fighters stays what the camera saw. Finally ONE floor plane is fitted
through the feet of all people, so they also share the floor and the up direction.
"""
import numpy as np

TO_UP = np.array([1.0, -1.0, -1.0])
CAM_KEYS = ("kp3d_cam", "markers_cam", "joints_cam")


def accumulate(T, n, shots=None):
    """Per frame 0..n-1: 3x3 similarity mapping reference-frame pixels -> frame pixels (reset at shot cuts)."""
    starts = {a for a, _ in (shots or [])}
    A = np.zeros((n, 3, 3))
    cur = np.eye(3)
    for f in range(n):
        if f in starts:
            cur = np.eye(3)
        elif f > 0:
            M = T.get(f)
            if M is not None:
                cur = np.vstack([M, [0, 0, 1]]) @ cur
        A[f] = cur
    return A


def _kabsch(a, b):
    """Rotation R minimising |R a_i - b_i| (rows are unit vectors)."""
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def camera_poses(A, w, h, hfov_deg=60.0, focal=None):
    """Per frame: zoom factor and rotation (frame camera -> reference camera). focal: SAM's focal (px) if known."""
    f0 = focal or (w / 2) / np.tan(np.radians(hfov_deg) / 2)
    cx, cy = w / 2, h / 2
    gu, gv = np.meshgrid(np.linspace(0.1, 0.9, 5) * w, np.linspace(0.1, 0.9, 4) * h)
    px = np.stack([gu.ravel(), gv.ravel(), np.ones(gu.size)], 1)
    zoom, R = np.ones(len(A)), np.tile(np.eye(3), (len(A), 1, 1))
    for f, Af in enumerate(A):
        z = float(np.sqrt(abs(np.linalg.det(Af[:2, :2]))))
        ref = px @ np.linalg.inv(Af).T                                 # same background point in the reference frame
        rf = np.stack([px[:, 0] - cx, px[:, 1] - cy, np.full(len(px), f0 * z)], 1)
        rr = np.stack([ref[:, 0] - cx, ref[:, 1] - cy, np.full(len(px), f0)], 1)
        rf /= np.linalg.norm(rf, axis=1, keepdims=True)
        rr /= np.linalg.norm(rr, axis=1, keepdims=True)
        zoom[f], R[f] = z, _kabsch(rf, rr)
    return zoom, R


def compensate(sk, tids, T, n_frames, w, h, shots=None, hfov_deg=60.0, log=True):
    """In place: camera-frame arrays -> reference camera; world arrays from ONE shared floor. SAM people only."""
    from .pose3d_sam import K, _floor_rotation
    tids = [t for t in tids if all(k in sk[t] for k in ("kp3d_cam", "cam_t"))]
    if not tids:
        return
    A = accumulate(T, n_frames, shots)
    focal = float(np.median(np.concatenate([np.ravel(sk[t]["focal"]) for t in tids]))) if all("focal" in sk[t] for t in tids) else None
    zoom, R = camera_poses(A, w, h, hfov_deg, focal)
    for t in tids:
        s = sk[t]
        fr = np.asarray(s["frames"]).astype(int)
        dz = s["cam_t"][:, 2] * (zoom[fr] - 1.0)                       # true depth = SAM depth * zoom
        Rf = R[fr]
        for k in CAM_KEYS:
            if k in s:
                P = s[k] + np.stack([np.zeros_like(dz), np.zeros_like(dz), dz], 1)[:, None, :]
                s[k] = np.einsum("nij,nkj->nki", Rf, P)
        s["cam_t"] = np.einsum("nij,nj->ni", Rf, s["cam_t"] + np.stack([0 * dz, 0 * dz, dz], 1))
    # one floor for everybody
    feet_idx = [K["l_heel"], K["r_heel"], K["l_big_toe"], K["r_big_toe"]]
    feet = np.concatenate([(sk[t]["kp3d_cam"] * TO_UP)[:, feet_idx].reshape(-1, 3) for t in tids])
    Rfl = _floor_rotation(feet)
    floor_y = np.percentile((feet @ Rfl.T)[:, 1], 3)
    for t in tids:
        s = sk[t]
        world = lambda X: (X * TO_UP) @ Rfl.T - np.array([0, floor_y, 0])
        s["kp3d"] = world(s["kp3d_cam"])
        s["xyz"] = s["kp3d"]
        if "joints_cam" in s:
            s["joints"] = world(s["joints_cam"])
        if "markers_cam" in s:
            s["markers"] = world(s["markers_cam"])
        s["floor_rot"] = Rfl
        s["camera_compensated"] = True
    if log:
        print(f"      camera compensation: zoom {zoom.min():.2f}-{zoom.max():.2f}x, "
              f"pan/tilt up to {np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))).max():.0f} deg; "
              f"shared floor for {len(tids)} people")
    return dict(zoom=zoom, R=R, floor_rot=Rfl, floor_y=float(floor_y),
                focal=focal or (w / 2) / np.tan(np.radians(hfov_deg) / 2), w=w, h=h)


def floor_points(cam, frame, uv):
    """Image pixels (M,2) of frame -> points on the shared floor (M,3) in world coords (NaN if above horizon)."""
    f = cam["focal"] * cam["zoom"][frame]
    d = np.stack([uv[:, 0] - cam["w"] / 2, uv[:, 1] - cam["h"] / 2, np.full(len(uv), f)], 1)
    d = d @ cam["R"][frame].T                                       # into the reference camera
    dw = (d * TO_UP) @ cam["floor_rot"].T                           # world direction
    c = np.array([0.0, -cam["floor_y"], 0.0])                       # camera centre in world
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = -c[1] / dw[:, 1]
    P = c + lam[:, None] * dw
    P[~(lam > 0)] = np.nan
    return P
