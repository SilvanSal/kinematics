"""Where is the ring? Register the boxing ring from the video, in the same 3D frame as the fighters.

1. Canvas colour = the colour right under the fighters' feet (works for any canvas colour / venue).
2. Per sampled frame: canvas mask (largest region of that colour); its upper boundary, outside the people's boxes,
   is the canvas edge as seen from the camera (far side, and the sides running toward the camera near corners).
3. Every edge pixel is cast onto the shared floor with the SAME camera model as the fighters (camera compensation:
   pan/tilt/zoom, SAM focal, shared floor plane) -> canvas-edge points in metres, in the fighters' frame.
4. Fit the ring: the dominant straight edge (far side, RANSAC), then a perpendicular side edge at one of its ends
   (corner). The ring square of the sport pack (canvas 7.3 m) is placed against them.
Result: a rigid transform world -> ring coordinates (far side at -z, camera side at +z, centre at 0).
"""
import cv2
import numpy as np

from . import camcomp

COCO_ANKLES = (15, 16)


def canvas_colour(cap, tracks, tids, every=15):
    samp = []
    for tid in tids:
        tr = tracks[tid]
        fr = list(map(int, tr["frames"]))
        for i in range(0, len(fr), every):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr[i])
            ok, im = cap.read()
            if not ok:
                continue
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
            bh = tr["boxes"][i][3] - tr["boxes"][i][1]
            for a in COCO_ANKLES:
                x, y, c = tr["kp"][i][a]
                if c < 0.5:
                    continue
                for dx in (-0.08, 0.0, 0.08):
                    xx, yy = int(x + dx * bh), int(y + 0.05 * bh)
                    if 0 <= xx < im.shape[1] and 0 <= yy < im.shape[0]:
                        samp.append(hsv[yy, xx])
    return np.median(np.array(samp, float), 0) if len(samp) >= 20 else None


def canvas_mask(im, hsv_ref):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(float)
    dh = np.abs(hsv[..., 0] - hsv_ref[0])
    dh = np.minimum(dh, 180 - dh)
    m = ((dh < 10) & (hsv[..., 1] > hsv_ref[1] * 0.45) & (hsv[..., 2] > hsv_ref[2] * 0.5)).astype(np.uint8)
    k = max(5, im.shape[0] // 45)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k // 3 | 1, k // 3 | 1), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < 0.03 * m.size:
        return None
    return lab == big


def edge_pixels(mask, boxes, step=6):
    """Upper boundary of the canvas per column, skipping columns hidden by people and image borders."""
    h, w = mask.shape
    hidden = np.zeros(w, bool)
    for b in boxes:
        x1, y1, x2, y2 = b[:4]
        pad = 0.1 * (x2 - x1)
        hidden[max(0, int(x1 - pad)):min(w, int(x2 + pad))] = True
    out = []
    for u in range(step, w - step, step):
        if hidden[u]:
            continue
        col = np.flatnonzero(mask[:, u])
        if len(col) < 0.05 * h:
            continue
        v = col[0]
        if v <= 3:
            continue
        out.append((u, v))
    return np.array(out, float).reshape(-1, 2)


def _line_ransac(P, thr=0.12, iters=400, rng=np.random.default_rng(0)):
    best, bi = None, None
    for _ in range(iters):
        a, b = P[rng.choice(len(P), 2, replace=False)]
        d = b - a
        if np.linalg.norm(d) < 0.5:
            continue
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        inl = np.abs((P - a) @ n) < thr
        if best is None or inl.sum() > best:
            best, bi = inl.sum(), inl
    if bi is None:
        return None
    Q = P[bi]                                             # refit by PCA
    c = Q.mean(0)
    d = np.linalg.svd(Q - c)[2][0]
    return c, d, bi


def collect_edges(video_path, tracks, tids, frames_by_tid, every=4):
    """Canvas-edge pixels per sampled frame: {frame: (M,2) uv}, plus the canvas colour."""
    cap = cv2.VideoCapture(str(video_path))
    ref = canvas_colour(cap, tracks, tids)
    if ref is None:
        return None, None
    boxes_by = {}
    for tr in tracks.values():
        for f, b in zip(tr["frames"], tr["boxes"]):
            boxes_by.setdefault(int(f), []).append(b)
    frames = sorted({int(f) for t in tids for f in frames_by_tid[t]})
    edges = {}
    for f in frames[::every]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            continue
        m = canvas_mask(im, ref)
        if m is None:
            continue
        uv = edge_pixels(m, boxes_by.get(f, []))
        if len(uv) >= 5:
            edges[f] = uv
    cap.release()
    return edges, ref


def _rays(cam, edges, max_pts=3000, rng=np.random.default_rng(0)):
    """World directions (before the tilt refinement) as A + k * B, k = focal scale."""
    A, B = [], []
    for f, uv in edges.items():
        a = np.stack([uv[:, 0] - cam["w"] / 2, uv[:, 1] - cam["h"] / 2, np.zeros(len(uv))], 1)
        b = np.tile([0.0, 0.0, cam["focal"] * cam["zoom"][f]], (len(uv), 1))
        for X, L in ((a, A), (b, B)):
            L.append(((X @ cam["R"][f].T) * camcomp.TO_UP) @ cam["floor_rot"].T)
    A, B = np.concatenate(A), np.concatenate(B)
    if len(A) > max_pts:
        idx = rng.choice(len(A), max_pts, replace=False)
        A, B = A[idx], B[idx]
    return A, B


def _tilt(ax, az):
    cx, sx, cz, sz = np.cos(ax), np.sin(ax), np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Rx


def _to_ring_xz(prm, A, B):
    lk, ax, az, lh, th, cx, cz = prm
    d = (A + np.exp(lk) * B) @ _tilt(ax, az).T
    h = np.exp(lh)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(d[:, 1] < -1e-6, h / -d[:, 1], np.nan)
    x, z = lam * d[:, 0] - cx, lam * d[:, 2] - cz
    c, s = np.cos(th), np.sin(th)
    return x * c + z * s, -x * s + z * c


def _boundary_dist(x, z, H):
    ax_, az_ = np.abs(x), np.abs(z)
    inside = (ax_ <= H) & (az_ <= H)
    d_in = H - np.maximum(ax_, az_)
    d_out = np.hypot(np.maximum(ax_ - H, 0), np.maximum(az_ - H, 0))
    return np.where(inside, d_in, d_out)


def _clusters(P, half):
    """Split floor points (initial guess) into far edge / left side / right side by RANSAC lines."""
    far = _line_ransac(P)
    if far is None:
        return None
    c, d, inl = far
    n = np.array([-d[1], d[0]])
    if c @ n > 0:
        n = -n                                       # toward the camera (origin)
    ex = np.array([n[1], -n[0]])
    along, away = (P - c) @ ex, (P - c) @ n
    a_far = along[inl]
    lo_a, hi_a = np.percentile(a_far, 2), np.percentile(a_far, 98)
    sides = {}
    for name, sel in (("left", (~inl) & (away > 0.25) & (along < lo_a + 1.5)),
                      ("right", (~inl) & (away > 0.25) & (along > hi_a - 1.5))):
        idx = np.flatnonzero(sel)
        if len(idx) < 15:
            continue
        ln = _line_ransac(P[idx], thr=0.15)
        if ln is None or ln[2].sum() < 12:
            continue
        sides[name] = idx[ln[2]]
    return dict(far=np.flatnonzero(inl), c=c, ex=ex, n=n, lo=lo_a, hi=hi_a, **sides)


def _feet_height(q, F):
    """Height above the canvas of SAM's lowest foot points F (reference camera, metres) under parameters q."""
    lk, ax, az, lh = q[:4]
    X = F * np.array([1.0, 1.0, np.exp(lk)])
    Y = ((X * camcomp.TO_UP) @ _FLOOR_ROT[0].T) @ _tilt(ax, az).T
    return Y[:, 1] + np.exp(lh)


_FLOOR_ROT = [np.eye(3)]


FEET_W = 1.0     # weight of the fighters' feet relative to one canvas edge


ROPES_IN = 3.0   # fighters' feet must be inside the ropes (3.05 m) - a rule for the RING placement


def _resid(q, A, B, half, groups, feet=None, inside=None):
    x, z = _to_ring_xz(q, A, B)
    out = []
    if inside is not None:
        xi, zi = _to_ring_xz(q, inside[0], inside[1])
        over = np.nan_to_num(np.maximum(np.abs(xi), np.abs(zi)) - ROPES_IN, nan=0.0)
        out.append(3.0 * np.maximum(over, 0.0) / np.sqrt(len(xi)))
    if feet is not None and len(feet):
        # second witness: the fighters' feet (SAM, scaled to their known heights) stand on this canvas
        out.append(FEET_W * np.clip(_feet_height(q, feet), -1, 1) / np.sqrt(len(feet)))
    for name, idx in groups.items():                 # every edge weighs the same, however many pixels it has
        r = {"far": z[idx] + half, "left": x[idx] + half, "right": x[idx] - half}[name]
        out.append(np.nan_to_num(r, nan=3.0) / np.sqrt(len(idx)))
    w = 0.15
    out.append(w * np.array([q[0] / 0.3, q[1] / 0.07, q[2] / 0.07]))   # lens ~SAM's, tilt ~0
    return np.concatenate(out)


def fit(cam, edges, half=3.65, log=True, feet=None, inside=None):
    """Solve floor tilt, camera height (and lens) and the ring pose from the canvas edges: the far edge plus the
    side edges seen near the corners. Two side edges fix the scale (canvas width = sport pack size); with one
    side edge the camera height from the fighters' feet is kept; with none only the far edge (yaw, depth)."""
    from scipy.optimize import least_squares
    A, B = _rays(cam, edges)
    _FLOOR_ROT[0] = cam["floor_rot"]
    h0 = -cam["floor_y"]
    p0 = np.array([0.0, 0, 0, np.log(h0), 0, 0, 0])
    x, z = _to_ring_xz(p0, A, B)
    P = np.stack([x, z], 1)
    ok = ~np.isnan(P).any(1)
    ok &= np.linalg.norm(np.nan_to_num(P) - np.nanmedian(P, 0), axis=1) < 20
    keep = np.flatnonzero(ok)
    cl = _clusters(P[keep], half)
    if cl is None:
        return None
    groups = {k: keep[cl[k]] for k in ("far", "left", "right") if k in cl}
    th = np.arctan2(cl["ex"][1], cl["ex"][0])
    if "left" in groups and "right" in groups:
        a0 = 0.5 * (cl["lo"] + cl["hi"])
    elif "right" in groups:
        a0 = cl["hi"] - half
    elif "left" in groups:
        a0 = cl["lo"] + half
    else:
        a0 = 0.5 * (cl["lo"] + cl["hi"])
    ctr = cl["c"] + a0 * cl["ex"] + half * cl["n"]
    p1 = np.array([0.0, 0, 0, np.log(h0), th, ctr[0], ctr[1]])
    both = "left" in groups and "right" in groups
    lo = np.array([np.log(0.6), -0.17, -0.17, np.log(0.5 if both else h0 * 0.999), -np.inf, -np.inf, -np.inf])
    hi = np.array([np.log(2.0), 0.17, 0.17, np.log(12.0 if both else h0 * 1.001), np.inf, np.inf, np.inf])
    if not both:
        lo[0], hi[0] = -1e-3, 1e-3                     # nothing fixes the lens without two side edges
    p1 = np.clip(p1, lo + 1e-9, hi - 1e-9)
    best = least_squares(lambda q: _resid(q, A, B, half, groups, feet, inside), p1, bounds=(lo, hi), loss="soft_l1",
                         f_scale=0.02, max_nfev=500)
    lk, ax, az, lh, th, cx, cz = best.x
    x, z = _to_ring_xz(best.x, A, B)
    err = {k: float(np.nanmedian(np.abs({"far": z[i] + half, "left": x[i] + half, "right": x[i] - half}[k])) * 100)
           for k, i in groups.items()}
    if inside is not None:
        xi, zi = _to_ring_xz(best.x, inside[0], inside[1])
        out_frac = float(np.nanmean(np.maximum(np.abs(xi), np.abs(zi)) > 3.05))
    else:
        out_frac = None
    out = dict(feet_outside_ropes=out_frac, focal_scale=float(np.exp(lk)), focal=float(cam["focal"] * np.exp(lk)), tilt=[float(ax), float(az)],
               cam_height=float(np.exp(lh)), yaw=float(th), center=[float(cx), float(cz)], half=half,
               edges={k: len(i) for k, i in groups.items()}, edge_err_cm=err, n_points=int(len(A)),
               scale_from="two side edges" if both else "fighters' feet (one/no side edge visible)",
               feet_height_cm=float(np.median(np.abs(_feet_height(best.x, feet))) * 100) if feet is not None and len(feet) else None)
    if log:
        print(f"      ring: edges {out['edges']} -> median error (cm) {', '.join(f'{k} {v:.0f}' for k, v in err.items())}; "
              f"lens x{out['focal_scale']:.2f}, camera {out['cam_height']:.2f} m above the canvas "
              f"(was {h0:.2f}), tilt {np.degrees(ax):+.1f}/{np.degrees(az):+.1f} deg, scale from {out['scale_from']}"
              + (f"; fighters' feet {out['feet_height_cm']:.0f} cm from the canvas" if out["feet_height_cm"] is not None else "")
              + (f"; feet outside the ropes {out_frac:.0%}" if out_frac is not None else ""))
    return out


def lowest_feet(sk, tids, every=3):
    """SAM's lowest sole point per frame (reference camera coords), for all fighters."""
    from .pose3d_sam import K
    soles = [K[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe")]
    out = []
    for t in tids:
        X = sk[t]["kp3d_cam"][::every][:, soles]
        Y = (X * camcomp.TO_UP)[..., 1]                    # up component in the reference camera (rough)
        out.append(X[np.arange(len(X)), np.argmin(Y, axis=1)])
    return np.concatenate(out) if out else None


def foot_rays(sk, tids, cam, every=3):
    """The fighters' lowest foot per frame as pixel rays (A + k*B form, like the canvas edges): used to keep the
    RING placed so that every fighter stands inside the ropes (the ring is the less certain estimate)."""
    from .pose3d_sam import K
    soles = [K[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe")]
    A, B = [], []
    for t in tids:
        s = sk[t]
        fr = np.asarray(s["frames"]).astype(int)[::every]
        X = s["kp3d_cam"][::every][:, soles]                       # reference camera
        low = X[np.arange(len(X)), np.argmax(X[..., 1], axis=1)]   # camera y points down: lowest = largest y
        for f, Xr in zip(fr, low):
            Xf = cam["R"][f].T @ Xr                                # back into the frame's camera
            F = cam["focal"] * cam["zoom"][f]
            a = np.array([F * Xf[0] / Xf[2], F * Xf[1] / Xf[2], 0.0])
            b = np.array([0.0, 0.0, F])
            for v, L in ((a, A), (b, B)):
                L.append(((v @ cam["R"][f].T) * camcomp.TO_UP) @ cam["floor_rot"].T)
    return (np.array(A), np.array(B)) if A else None


def register(video_path, tracks, tids, cam, frames_by_tid, half=3.65, every=4, log=True, feet=None, inside=None):
    edges, ref = collect_edges(video_path, tracks, tids, frames_by_tid, every)
    if not edges:
        if log:
            print("      ring: no canvas found -> fighters stay centred, ring not registered")
        return None
    r = fit(cam, edges, half, log, feet=feet, inside=inside)
    if r is not None:
        r["canvas_hsv"] = ref.tolist()
    return r


def world_matrix(ring, cam):
    """Rotation (3x3) and offset: reference-camera point X -> ring coords = M @ (X * TO_UP) + o."""
    th = ring["yaw"]
    c, s = np.cos(th), np.sin(th)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])          # (x, z) -> (x c + z s, -x s + z c)
    M = Ry @ _tilt(*ring["tilt"]) @ cam["floor_rot"]
    o = Ry @ np.array([-ring["center"][0], ring["cam_height"], -ring["center"][1]])
    o[1] = ring["cam_height"]
    return M, o


def place(sk, tids, cam, ring, fps, log=True, feet_on_canvas=True, ropes=True, scale_to_canvas=True):
    """Put every fighter where his feet touch the canvas in the image (depth from the ring, not from SAM's guess).
    The body is shifted along the ray of its lowest foot, so its 2D projection stays (almost) unchanged; frames
    with no foot on the floor are interpolated. Writes ring coordinates into kp3d/xyz/joints/markers."""
    from scipy.signal import savgol_filter
    from .pose3d_sam import K
    soles = [K[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe")]
    k = ring["focal_scale"]
    # RING SIZE from the fighters' known heights: if the fighters must shrink on average to stand on the canvas,
    # the assumed canvas (7.3 m) is too small - scale the ring (and the whole floor) instead of the fighters.
    if scale_to_canvas and not feet_on_canvas and len(tids) >= 2 and not ring.get("world_scale") and not ring.get("pseudo"):
        M0, o0 = world_matrix(ring, cam)
        sizes = []
        for t in tids:
            P = sk[t]["kp3d_cam"] * np.array([1.0, 1.0, k])
            Fy = ((P[:, soles] * camcomp.TO_UP) @ M0.T)[..., 1].min(1)
            mu = np.where(Fy < -1e-3, -o0[1] / Fy, np.nan)
            mu = mu[np.isfinite(mu) & (mu > 0.5) & (mu < 2.0)]
            if len(mu):
                sizes.append(float(np.median(mu)))
        if len(sizes) >= 2:
            c = float(np.clip(1.0 / np.mean(sizes), 0.88, 1.14))
            ring["cam_height"] *= c
            ring["center"] = [ring["center"][0] * c, ring["center"][1] * c]
            ring["world_scale"] = c
            if log:
                print(f"      ring size from the fighters' heights: x{c:.3f} -> canvas {2 * ring['half'] * c:.2f} m, "
                      f"ropes {2 * 3.05 * c:.2f} m")
    M, o = world_matrix(ring, cam)
    for t in tids:
        s = sk[t]
        n = len(s["frames"])
        s["ring_scale"] = ring.get("world_scale", 1.0)
        s["ring_pseudo"] = bool(ring.get("pseudo"))
        fix = lambda X: X * np.array([1.0, 1.0, k])           # same pixel ray under the solved lens
        P = fix(s["kp3d_cam"])
        Fy = ((P[:, soles] * camcomp.TO_UP) @ M.T)[..., 1]     # height of each sole point relative to the camera
        lo = np.argmin(Fy, axis=1)
        F = P[np.arange(n), [soles[i] for i in lo]]           # lowest foot point per frame (camera coords)
        uF = ((F * camcomp.TO_UP) @ M.T)[:, 1]
        mu = np.where(uF < -1e-3, -o[1] / uF, np.nan)
        # every frame: a boxer practically always has a foot on the canvas (detected contacts miss many frames,
        # and falling back to SAM's depth there is exactly what made the feet slide). Jumps are short; a running
        # median removes them before light smoothing.
        mu_raw = mu.copy()
        if not feet_on_canvas:          # keep SAM's distance to the camera (best video match); only change frame
            mu = np.ones(n)
        # ONE size factor per fighter for the whole clip: scale him about the camera so his feet stand on the canvas.
        # Bigger-and-farther looks exactly like smaller-and-closer in the video, so his picture does not change;
        # it absorbs errors in his assumed height / the lens. (The per-frame version would make him "breathe".)
        okm = np.isfinite(mu_raw) & (mu_raw > 0.5) & (mu_raw < 2.0)
        size = float(np.median(mu_raw[okm])) if okm.any() and scale_to_canvas and not feet_on_canvas else 1.0
        good = np.isfinite(mu) & (mu > 0.2) & (mu < 5)
        idx = np.arange(n)
        mu = np.interp(idx, idx[good], mu[good]) if good.any() else np.ones(n)
        if n >= 9:
            from scipy.ndimage import median_filter
            mu = median_filter(mu, size=max(3, int(0.1 * fps) | 1), mode="nearest")
            mu = savgol_filter(mu, min(max(5, int(0.2 * fps) | 1), n - (1 - n % 2)), 2)
        shift = (mu - 1)[:, None] * F                             # camera coords
        for key in camcomp.CAM_KEYS:
            if key in s:
                s[key] = (fix(s[key]) + shift[:, None, :]) * size
        s["cam_t"] = (fix(s["cam_t"]) + shift) * size
        s["size_factor"] = size
        if "fit" in s:                                            # the joint fit starts from the same scaled body
            s["fit"] = dict(s["fit"], height_k=s["fit"]["height_k"] * size, cam_t=np.asarray(s["fit"]["cam_t"]) * size)
        W = lambda X: (X * camcomp.TO_UP) @ M.T + o
        s["kp3d"] = W(s["kp3d_cam"])
        s["xyz"] = s["kp3d"]
        if "joints_cam" in s:
            s["joints"] = W(s["joints_cam"])
        if "markers_cam" in s:
            s["markers"] = W(s["markers_cam"])
        s["floor_rot"] = M
        s["ring_M"], s["ring_o"] = M, o
        if ropes:
            inside_ropes(s, o, fps, log=log, name=t)
        s["lens_k"] = k
        s["in_ring"] = True
        s["ring_camera"] = o.tolist()                 # camera position in ring coordinates
        if log:
            pel = s["kp3d"][:, [K["l_hip"], K["r_hip"]]].mean(1)
            print(f"      ring placement ({t}): size x{size:.3f} (feet on the canvas, picture unchanged), "
                  f"feet on canvas in {good.mean():.0%} "
                  f"of frames, pelvis x {pel[:, 0].min():+.1f}..{pel[:, 0].max():+.1f} z {pel[:, 2].min():+.1f}..{pel[:, 2].max():+.1f} m")


def to_ring(X, ring):
    """World points (..., 3) -> ring coordinates (same y)."""
    c, ex, ez = np.array(ring["center"]), np.array(ring["ex"]), np.array(ring["ez"])
    rel = X[..., [0, 2]] - c
    out = X.copy()
    out[..., 0] = rel @ ex
    out[..., 2] = rel @ ez
    return out


def rotation(ring):
    """3x3 rotation of to_ring (for orientations / glb root)."""
    ex, ez = ring["ex"], ring["ez"]
    return np.array([[ex[0], 0, ex[1]], [0, 1, 0], [ez[0], 0, ez[1]]])



def separate(sk, tids, fps, log=True):
    """Two fighters in the ring: remove body-volume overlaps (ma.collide) with the smallest shifts, mostly along
    the camera's line of sight (invisible in the image). Runs once, before anything is measured."""
    from . import collide
    from .pose3d_sam import K
    if len(tids) != 2 or not all(sk[t].get("ring_camera") for t in tids):
        return
    a, b = tids
    fa = {int(f): i for i, f in enumerate(sk[a]["frames"])}
    fb = {int(f): i for i, f in enumerate(sk[b]["frames"])}
    com = sorted(set(fa) & set(fb))
    if not com:
        return
    ia, ib = np.array([fa[f] for f in com]), np.array([fb[f] for f in com])
    dA, dB = collide.resolve(sk[a]["kp3d"][ia], sk[b]["kp3d"][ib], K, np.array(sk[a]["ring_camera"]),
                             np.array(sk[b]["ring_camera"]), fps, log=log)
    for t, idx, d in ((a, ia, dA), (b, ib, dB)):
        s = sk[t]
        full = np.zeros((len(s["frames"]), 3))
        full[idx] = d
        for key in ("kp3d", "joints", "markers"):
            if key in s and s[key] is not None and len(s[key]) == len(full):
                s[key] = s[key] + full[:, None, :]
        s["xyz"] = s["kp3d"]
        shift_cam(s, full)
        s["separated"] = True


def shift_cam(s, d_world):
    """Apply a world-space shift (N, 3) to the camera-frame arrays too (they must stay in sync)."""
    if "ring_M" not in s:
        return
    dcam = (d_world @ s["ring_M"]) * camcomp.TO_UP
    for key in camcomp.CAM_KEYS:
        if key in s:
            s[key] = s[key] + dcam[:, None, :]
    s["cam_t"] = s["cam_t"] + dcam


def inside_ropes(s, cam_pos, fps, ropes=3.05, margin=0.05, log=True, name=""):
    """Rule: a fighter's feet are inside the ropes. Where they are not, the whole fighter is moved along the camera's
    line of sight (the direction a single camera cannot measure well): his image position and his posture stay
    exactly as they are. World arrays only; called before the camera-frame arrays are derived again."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from .pose3d_sam import K
    soles = [K[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe")]
    lim = ropes - margin
    k = s["kp3d"]
    n = len(k)
    pel = k[:, [K["l_hip"], K["r_hip"]]].mean(1)
    u = pel[:, [0, 2]] - np.asarray(cam_pos)[[0, 2]]
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9               # horizontal line of sight
    lam = np.zeros(n)
    for i in range(n):
        F = k[i, soles][:, [0, 2]]
        if np.abs(F).max() <= lim:
            continue
        # smallest move along +-u that brings every sole point inside the square (1D search)
        best = None
        for d in np.r_[np.arange(0.01, 3.0, 0.01), -np.arange(0.01, 3.0, 0.01)]:
            if np.abs(F + d * u[i]).max() <= lim and (best is None or abs(d) < abs(best)):
                best = d
                break
        if best is None:                                             # line of sight cannot fix it: push straight in
            best = 0.0
        lam[i] = best
    if not lam.any():
        return 0
    # a move must not pop in for one frame: widen to the neighbourhood, then smooth
    w = max(1, int(0.15 * fps))
    big = np.where(np.abs(maximum_filter1d(np.abs(lam), 2 * w + 1)) > 0,
                   np.sign(lam + 1e-12) * maximum_filter1d(np.abs(lam), 2 * w + 1), 0)
    lam = gaussian_filter1d(big, sigma=w / 2)
    d = np.zeros((n, 3))
    d[:, 0], d[:, 2] = lam * u[:, 0], lam * u[:, 1]
    for key in ("kp3d", "joints", "markers"):
        if key in s and s[key] is not None and len(s[key]) == n:
            s[key] = s[key] + d[:, None, :]
    s["xyz"] = s["kp3d"]
    shift_cam(s, d) if "ring_M" in s else None
    k2 = s["kp3d"][:, soles][..., [0, 2]]
    if log:
        print(f"      ropes rule ({name}): feet outside in {np.mean(np.abs(k[:, soles][..., [0, 2]]).max(axis=(1, 2)) > ropes):.0%} "
              f"of frames -> {np.mean(np.abs(k2).max(axis=(1, 2)) > ropes):.0%}; moved along the line of sight up to "
              f"{np.abs(lam).max() * 100:.0f} cm")
    return int((lam != 0).sum())


def ground_snap(s, fps, log=True, name=""):
    """Feet on the canvas the way the one-person path does it (the 55-105 clip): every frame is moved VERTICALLY so
    the lowest sole point touches the canvas (smoothed over 0.2 s, so short hops survive). Costs a little video
    match, but nothing sinks into or floats above the floor."""
    from scipy.signal import savgol_filter
    from .pose3d_sam import K
    soles = [K[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe")]
    low = s["kp3d"][:, soles, 1].min(1)
    n = len(low)
    w = min(max(5, int(0.2 * fps) | 1), n - (1 - n % 2))
    dy = -(savgol_filter(low, w, 2) if n >= 7 else low)
    d = np.zeros((n, 3))
    d[:, 1] = dy
    for key in ("kp3d", "joints", "markers"):
        if key in s and s[key] is not None and len(s[key]) == n:
            s[key] = s[key] + d[:, None, :]
    s["xyz"] = s["kp3d"]
    shift_cam(s, d)
    if log:
        print(f"      feet on the canvas ({name}): vertical correction median {np.median(np.abs(dy)) * 100:.0f} cm, "
              f"max {np.abs(dy).max() * 100:.0f} cm")


FOOTLOCK_TAU = 0.5   # s: how fast the lock lets go back to where the camera saw the fighter (also while planted)


def foot_lock(s, fps, log=True, name="", use_image_contacts=False):
    """Gentle foot lock (the 55-105 / one-person method): while a foot stands on the canvas, the WHOLE body is moved
    horizontally so that foot stays on its spot; while no foot is planted it relaxes back to where the camera saw it.
    Only horizontal whole-body shifts: the posture is never bent."""
    from .viewer_data import footstep_odometry, anchored_odometry
    from .pose3d_sam import KP_NAMES
    K = {n: i for i, n in enumerate(KP_NAMES)}
    k = s["kp3d"][:, :70]
    n = len(k)
    # standing foot = the LOWER foot (a boxer steps with the other one); switch only when the other foot has been
    # clearly lower (> 2 cm) for 3 frames. Plus image-based contacts where available.
    hl = k[:, [K["l_heel"], K["l_big_toe"]], 1].min(1)
    hr = k[:, [K["r_heel"], K["r_big_toe"]], 1].min(1)
    cur, cnt = (0 if hl[0] <= hr[0] else 1), 0
    con = np.zeros((n, 2), bool)
    for i in range(n):
        other = (hr[i] < hl[i] - 0.02) if cur == 0 else (hl[i] < hr[i] - 0.02)
        cnt = cnt + 1 if other else 0
        if cnt >= 3:
            cur, cnt = 1 - cur, 0
        con[i, cur] = True
    img = s.get("contacts")
    if use_image_contacts and img is not None and len(img) == n:
        con |= np.asarray(img, bool).reshape(n, -1)[:, :2]
    corr, locked = footstep_odometry(k, K, fps, contacts=con, return_locked=True)
    import os
    tau = float(os.environ.get("MA_FOOTLOCK_TAU", FOOTLOCK_TAU))
    corr = anchored_odometry(corr, locked, fps, tau_free=0.3, tau_planted=tau)
    d = np.zeros((n, 3))
    d[:, 0], d[:, 2] = corr[:, 0], corr[:, 1]
    for key in ("kp3d", "joints", "markers"):
        if key in s and s[key] is not None and len(s[key]) == n:
            s[key] = s[key] + d[:, None, :]
    s["xyz"] = s["kp3d"]
    shift_cam(s, d)
    if log:
        print(f"      foot lock ({name}): foot planted in {locked.mean():.0%} of frames, body moved horizontally "
              f"median {np.median(np.linalg.norm(corr, axis=1)) * 100:.0f} cm, max {np.linalg.norm(corr, axis=1).max() * 100:.0f} cm")


def pseudo_ring(cam, sk, tids):
    """No canvas visible (e.g. old film, camera at canvas height): use the floor estimated from the fighters' feet
    as the ring frame, centred under the fighters, so the same chain (size factor, feet on the floor, smoothing,
    no-overlap fit) runs. No ropes / ring size are known."""
    from .pose3d_sam import K
    pel = np.concatenate([sk[t]["kp3d"][:, [K["l_hip"], K["r_hip"]]].mean(1) for t in tids])
    cx, cz = float(np.median(pel[:, 0])), float(np.median(pel[:, 2]))
    return dict(yaw=0.0, tilt=[0.0, 0.0], center=[cx, cz], cam_height=float(-cam["floor_y"]), focal_scale=1.0,
                half=3.65, pseudo=True, edges={}, edge_err_cm={})


def raise_floor(sk, tids, ring, fps, window_s=1.0, log=True):
    """Estimated floor (no canvas visible): put the floor where the fighters' feet actually stand. Both fighters
    float by about the same amount when the estimated floor is too low, so the FLOOR is moved, not the bodies:
    the camera height in the ring frame and every world array shift by one constant -> the picture is unchanged
    (moving a body vertically, or along the line of sight, cost 7 -> 50-80 px on Ali-Frazier: low film camera).
    Floor height = median height of the planted feet (frames where the video shows the foot down: image-based
    contacts, the same measure as the 'planted foot in the air' check), both fighters together."""
    from scipy.ndimage import minimum_filter1d
    from .pose3d_sam import K
    soles = [K[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe")]
    w = max(3, int(2 * window_s * fps) | 1)
    lows = {}
    for t in tids:
        k, c_ = sk[t]["kp3d"], sk[t].get("contacts")
        if c_ is not None and np.asarray(c_).size == 2 * len(k):
            c_ = np.asarray(c_, bool).reshape(len(k), 2)
            h = [np.minimum(k[:, K[f"{q}_heel"], 1], k[:, K[f"{q}_big_toe"], 1])[c_[:, j]] for j, q in enumerate("lr")]
            lows[t] = np.concatenate(h)
        if t not in lows or len(lows[t]) < 10:           # no contacts: lowest sole point over +-window_s
            lows[t] = minimum_filter1d(k[:, soles, 1].min(1), w, mode="nearest")
    c = float(np.median(np.concatenate(list(lows.values()))))
    for t in tids:
        s = sk[t]
        for key in ("kp3d", "joints", "markers"):
            if key in s and s[key] is not None and len(s[key]) == len(s["kp3d"]):
                s[key] = s[key] - np.array([0.0, c, 0.0])
        s["xyz"] = s["kp3d"]
        if "ring_o" in s:
            s["ring_o"] = np.asarray(s["ring_o"], float) - np.array([0.0, c, 0.0])
            s["ring_camera"] = s["ring_o"].tolist()
    ring["cam_height"] = float(ring["cam_height"] - c)
    if log:
        per = ", ".join(f"{t}: {np.median(v) * 100:+.0f} cm" for t, v in lows.items())
        print(f"      floor moved by {c * 100:+.0f} cm (planted feet stood at: {per}); camera now "
              f"{ring['cam_height']:.2f} m above it, picture unchanged")
    return c


def no_sink(s, fps, log=True, name=""):
    """Nothing below the floor: if any body point other than the feet (head, hand, knee, hip of a fighter going
    down) is below the canvas,
    the fighter is lifted just enough (widened a little in time so he does not pop)."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from .pose3d_sam import KP_NAMES
    k = s["kp3d"]
    n = len(k)
    foot = ("heel", "toe", "ankle", "foot", "ball", "sole")    # feet dip a few cm in SAM's estimate: not a sink
    keep = [i for i, nm in enumerate(KP_NAMES[:70]) if not any(f in nm for f in foot)]
    pts = k[:, keep, 1]
    if "markers" in s and s["markers"] is not None and len(s["markers"]) == n:
        mk = [i for i, nm in enumerate(s.get("marker_names", [])) if not any(f in str(nm) for f in foot)]
        if mk:
            pts = np.concatenate([pts, s["markers"][:, mk, 1]], 1)
    need = np.maximum(0.0, -pts.min(1))
    if not need.any():
        return
    w = max(3, int(0.1 * fps) | 1)
    lift = np.maximum(uniform_filter1d(maximum_filter1d(need, w, mode="nearest"), w, mode="nearest"), need)
    d = np.zeros((n, 3))
    d[:, 1] = lift
    for key in ("kp3d", "joints", "markers"):
        if key in s and s[key] is not None and len(s[key]) == n:
            s[key] = s[key] + d[:, None, :]
    s["xyz"] = s["kp3d"]
    shift_cam(s, d)
    if log:
        print(f"      no sinking ({name}): lifted out of the floor in {np.mean(lift > 0.005):.0%} of frames, "
              f"max {lift.max() * 100:.0f} cm")


def on_ground(s, fps, log=True, name="", smooth_s=0.1):
    """LAST geometric step, the rule (user): a fighter stands on the floor and never goes below it - done RIGIDLY:
    one vertical translation per frame for the whole body, so the figure's proportions and movement are untouched.
    - frames where the video shows a foot planted (image contacts): that foot's sole goes to the floor;
    - frames with no foot down (a step, a jump): the correction is interpolated between planted frames, so a jump
      stays a jump;
    - hard limit: no body point (feet included) below the floor, ever.
    fps: frames per REAL second (slow motion: the smoothing window is real time)."""
    from scipy.ndimage import uniform_filter1d
    from .pose3d_sam import K
    k = s["kp3d"]
    n = len(k)
    sole = {q: np.min(k[:, [K[f"{q}_heel"], K[f"{q}_big_toe"], K[f"{q}_small_toe"]], 1], 1) for q in "lr"}
    c = s.get("contacts")
    need = np.full(n, np.nan)
    if c is not None and np.asarray(c).size == 2 * n:
        c = np.asarray(c, bool).reshape(n, 2)
        h = np.where(c, np.stack([sole["l"], sole["r"]], 1), np.inf).min(1)
        need[np.isfinite(h)] = -h[np.isfinite(h)]
    have = np.isfinite(need)
    idx = np.arange(n)
    need = np.interp(idx, idx[have], need[have]) if have.sum() >= 2 else np.zeros(n)
    w = max(1, int(round(smooth_s * fps)) | 1)
    need = uniform_filter1d(need, w, mode="nearest")
    pts = k[:, :70, 1]
    if "markers" in s and s["markers"] is not None and len(s["markers"]) == n:
        pts = np.concatenate([pts, s["markers"][..., 1]], 1)
    floor_need = -pts.min(1)                         # lift needed so the lowest point is exactly on the floor
    dy = np.maximum(need, floor_need)
    d = np.zeros((n, 3))
    d[:, 1] = dy
    for key in ("kp3d", "joints", "markers"):
        if key in s and s[key] is not None and len(s[key]) == n:
            s[key] = s[key] + d[:, None, :]
    s["xyz"] = s["kp3d"]
    shift_cam(s, d)
    if log:
        print(f"      on the ground ({name}, rigid): median correction {np.median(np.abs(dy)) * 100:.1f} cm, "
              f"planted feet in {have.mean():.0%} of frames, lowest point after: "
              f"{(s['kp3d'][:, :70, 1].min()) * 100:+.1f} cm")

