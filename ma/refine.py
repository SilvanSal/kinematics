"""Per-clip optimisation of SAM 3D Body / MHR results (SMPLify-style, temporal).

SAM fits every frame independently: legs jitter, feet slide, poses flicker. This refines ALL frames of a clip
jointly, starting from SAM's estimate, with SAM's own differentiable MHR body function:

  variables per frame : body orientation (rotation increment), body pose (130 MHR joint params), translation
  fixed for the clip  : body shape (45) and bone scales = clip median, hands as estimated
  losses
    2D       robust fit of the projected joints to the video's 2D keypoints (YOLO, confidence-weighted)
    prior3D  stay close to SAM's 3D pose (body-relative), SAM knows depth better than 2D alone
    pose     stay close to SAM's joint parameters (avoids drifting into odd poses)
    smooth   small joint accelerations (3D) and smooth parameters
    contact  static camera: planted feet do not move; moving camera: the distance between two planted feet stays
             constant (camera motion cannot change it). Contacts are detected on SAM's initial estimate.
Outputs replace SAM's per-frame arrays (keypoints, joints, landmarks, MHR params, translation).
"""
import time

import numpy as np
import torch

# YOLO/COCO 17 -> MHR70 keypoint index
COCO_TO_MHR70 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
COCO_W = np.array([.5, .3, .3, .3, .3, 1, 1, 1, 1, 1, 1, .4, .4, 1, 1, 1, 1])   # hips: different anatomical definition
FEET = {"l": [17, 15], "r": [20, 18]}         # MHR70: heel, big toe


def _rotvec_to_mat(v):
    th = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-8)
    k = v / th
    K = torch.zeros(v.shape[:-1] + (3, 3), device=v.device, dtype=v.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, device=v.device) + s * K + (1 - c) * K @ K


def detect_contacts(kp, fps):
    """kp (N,70,3) camera frame (y down). Planted = foot slow relative to the pelvis and near the lowest foot."""
    pel = kp[:, [9, 10]].mean(1)
    up = -np.median(kp[:, 69] - (kp[:, 13] + kp[:, 14]) / 2, axis=0)
    up = -up / np.linalg.norm(up)                    # points up (camera y is down)
    out = {}
    hgt = {s: kp[:, FEET[s]].mean(1) @ up for s in "lr"}
    low = np.minimum(hgt["l"], hgt["r"])
    for s in "lr":
        f = kp[:, FEET[s]].mean(1)
        rel_v = np.linalg.norm(np.gradient(f - pel, axis=0), axis=1) * fps
        out[s] = (rel_v < 0.6) & (hgt[s] - low < 0.05)
    return out


def _runs(mask, min_len=3, bridge=2):
    m = np.array(mask, bool)
    idx = np.where(m)[0]                       # bridge gaps of <= `bridge` frames
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= bridge + 1:
            m[a:b] = True
    runs, start = [], None
    for i, v in enumerate(list(m) + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    return runs


def refine(r, kp2d, est, fps, lm_idx, static_camera=False, size=None, iters=150, lr=0.03, log=True,
           w=None, chunk=None, height_m=None, contacts=None, cam_ref=None):
    """r: raw SAM arrays of one person (frames, global_rot, body_pose, hand_pose, shape, scale, cam_t, focal, ...).
    kp2d: (N,17,3) YOLO keypoints (pixels + confidence) for the same frames. size: (width, height) of the video."""
    import roma
    W = dict(d2=1.0, prior3d=40.0, pose=0.5, smooth=25.0, psmooth=2.0, contact=5000.0, root=2e-4, plant=2e-3)
    W.update(w or {})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = est.model.head_pose
    N = len(r["frames"])
    t0 = time.time()
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    R0 = roma.euler_to_rotmat("ZYX", T(r["global_rot"]))                       # (N,3,3)
    pose0 = T(r["body_pose"])
    hand = T(r["hand_pose"])
    shape = T(np.median(r["shape"], 0))[None].repeat(N, 1)
    scale = T(np.median(r["scale"], 0))[None].repeat(N, 1)
    expr = torch.zeros((N, 72), device=dev)
    zeros3 = torch.zeros((N, 3), device=dev)
    f = T(r["focal"]).reshape(N, 1)
    cx, cy = (size[0] / 2, size[1] / 2) if size else (0.0, 0.0)
    obs = T(kp2d[:, :, :2])
    conf = T(np.clip(kp2d[:, :, 2], 0, 1) ** 2 * COCO_W)
    kp_init = T(r["kp3d"])                                                      # (N,70,3) flipped camera frame
    pel0 = kp_init[:, [9, 10]].mean(1, keepdim=True)
    lm = torch.as_tensor(np.asarray(lm_idx), device=dev)

    d_rot = torch.zeros((N, 3), device=dev, requires_grad=True)
    d_pose = torch.zeros_like(pose0, requires_grad=True)
    trans = T(r["cam_t"]).clone().requires_grad_(True)
    opt = torch.optim.Adam([d_rot, d_pose, trans], lr=lr)

    if contacts is None:                                 # fallback: 3D-based detection
        contacts = detect_contacts(r["kp3d"] + r["cam_t"][:, None], fps)
    # moving camera with measured pan/zoom (cam_ref: per frame R = frame camera -> reference camera, zoom):
    # feet are held still in the REFERENCE camera, exactly like a static camera. Which foot is planted:
    # image contacts OR "the lower foot, moving slowly" (a boxer almost always stands on one foot).
    if cam_ref is not None:
        Rref = T(np.asarray(cam_ref["R"]))
        zoomt = T(np.asarray(cam_ref["zoom"])).reshape(N, 1)
        X0 = r["kp3d"] + r["cam_t"][:, None]
        X0 = X0 + np.stack([np.zeros(N), np.zeros(N), r["cam_t"][:, 2] * (np.asarray(cam_ref["zoom"]) - 1)], 1)[:, None]
        X0 = np.einsum("nij,nkj->nki", np.asarray(cam_ref["R"]), X0)
        from scipy.signal import savgol_filter
        ft0 = {q: X0[:, FEET[q]].mean(1) for q in "lr"}
        sp = {q: np.linalg.norm(np.gradient(savgol_filter(ft0[q], min(max(5, int(0.2 * fps) | 1), N - (1 - N % 2)), 2, axis=0), axis=0), axis=1) * fps
              if N >= 7 else np.zeros(N) for q in "lr"}
        lower_l = ft0["l"][:, 1] >= ft0["r"][:, 1]             # camera y points down: larger y = lower
        guess = {"l": lower_l & (sp["l"] < 0.8), "r": (~lower_l) & (sp["r"] < 0.8)}
        contacts = {q: np.asarray(contacts[q], bool) | guess[q] for q in "lr"}
        static_camera = True                                 # same planted-foot terms, in the reference frame
    runs = {s: _runs(contacts[s]) for s in "lr"}
    both = _runs(contacts["l"] & contacts["r"])

    def forward(full=False):
        R = R0 @ _rotvec_to_mat(d_rot)
        grot = roma.rotmat_to_euler("ZYX", R)
        out = head.mhr_forward(zeros3, grot, pose0 + d_pose, hand, scale, shape, expr, return_keypoints=True,
                               return_joint_coords=full, return_model_params=full,
                               do_pcblend=full)        # pose correctives only for the final result (speed)
        verts, kps = out[0], out[1]
        kps = kps[:, :70].clone()
        kps[..., [1, 2]] *= -1
        res = dict(kp=kps + trans[:, None], kp_local=kps)
        if full:
            verts = verts.clone()
            verts[..., [1, 2]] *= -1
            jc = out[2].clone()
            jc[..., [1, 2]] *= -1
            res.update(verts_lm=verts[:, lm] + trans[:, None], joints=jc + trans[:, None], params=out[3], grot=grot)
        return res

    def losses():
        o = forward()
        kp = o["kp"]
        # 2D reprojection (normalised image coordinates, Geman-McClure)
        p = kp[:, COCO_TO_MHR70]
        uv = torch.stack([f * p[..., 0] / p[..., 2].clamp_min(0.1) + cx, f * p[..., 1] / p[..., 2].clamp_min(0.1) + cy], -1)
        e = ((uv - obs) / f[..., None]).pow(2).sum(-1)
        sig = 0.02 ** 2
        l2d = (conf * (e * sig / (e + sig))).sum() / conf.sum().clamp_min(1) / sig
        # 3D prior: body-relative pose close to SAM's
        loc = o["kp_local"] - o["kp_local"][:, [9, 10]].mean(1, keepdim=True)
        loc0 = kp_init - pel0
        lp3 = (loc - loc0).pow(2).sum(-1).mean()
        lpose = d_pose.pow(2).mean() + d_rot.pow(2).mean()
        # temporal smoothness: joint accelerations (camera frame) + parameter velocities
        acc = kp[2:] - 2 * kp[1:-1] + kp[:-2]
        lsm = acc.pow(2).sum(-1).mean()
        prm = torch.cat([d_pose, d_rot], 1)
        lps = (prm[1:] - prm[:-1]).pow(2).mean()
        # body translation in PHYSICAL units (m/s^2): monocular depth noise -> whole-body vibration
        tacc = (trans[2:] - 2 * trans[1:-1] + trans[:-2]) * fps * fps
        lroot = tacc.pow(2).sum(-1).mean()
        # feet
        lc = torch.zeros((), device=dev)
        lplant = torch.zeros((), device=dev)
        if static_camera:
            if cam_ref is not None:                          # into the reference camera (undo pan/tilt/zoom)
                kpw = kp + torch.cat([torch.zeros_like(trans[:, :2]), trans[:, 2:3] * (zoomt - 1)], 1)[:, None]
                kpw = torch.einsum("nij,nkj->nki", Rref, kpw)
            else:
                kpw = kp
            for s in "lr":
                for a, b in runs[s]:
                    ft = kpw[a:b, FEET[s]]
                    lc = lc + (ft - ft.mean(0, keepdim=True)).pow(2).sum(-1).mean()
                    # planted foot velocity in physical units (m/s): must be ~0
                    lplant = lplant + ((ft[1:] - ft[:-1]) * fps).pow(2).sum(-1).mean()
        else:
            for a, b in both:
                dl = kp[a:b, FEET["l"]].mean(1) - kp[a:b, FEET["r"]].mean(1)
                dist = dl.norm(dim=-1)
                lc = lc + (dist - dist.mean()).pow(2).mean()
        total = (W["d2"] * l2d + W["prior3d"] * lp3 + W["pose"] * lpose + W["smooth"] * lsm + W["psmooth"] * lps
                 + W["contact"] * lc + W["root"] * lroot + W["plant"] * lplant)
        return total, dict(d2=float(l2d.detach()), p3=float(lp3.detach()), sm=float(lsm.detach()), c=float(lc.detach()),
                           root=float(lroot.detach()))

    hist = []
    for it in range(iters):
        opt.zero_grad()
        tot, parts = losses()
        tot.backward()
        opt.step()
        if it in (0, iters - 1) or (log and it % 50 == 0):
            hist.append((it, float(tot), parts))
            if log:
                print(f"      refine it {it:3d}: total {float(tot):.4f}  " +
                      "  ".join(f"{k} {v:.5f}" for k, v in parts.items()), flush=True)
    with torch.no_grad():
        o = forward(full=True)
    out = dict(r)
    kp = o["kp"].cpu().numpy()
    tr = trans.detach().cpu().numpy()
    out.update(kp3d=kp - tr[:, None], cam_t=tr, joints=o["joints"].cpu().numpy() - tr[:, None],
               markers=o["verts_lm"].cpu().numpy() - tr[:, None], mhr=o["params"].cpu().numpy(),
               global_rot=o["grot"].cpu().numpy(), body_pose=(pose0 + d_pose).detach().cpu().numpy(),
               shape=np.repeat(np.median(r["shape"], 0)[None], N, 0),
               scale=np.repeat(np.median(r["scale"], 0)[None], N, 0),
               refine_log=dict(history=hist, seconds=round(time.time() - t0, 1),
                               contacts={s: int(contacts[s].sum()) for s in "lr"}, static_camera=static_camera))
    # known athlete height (fighter lookup / user profile): rescale body AND distance by the same factor k.
    # Scaling around the camera keeps every 2D projection identical; only the metric size changes.
    if height_m:
        with torch.no_grad():
            z = torch.zeros((1, 3), device=dev)
            rest = head.mhr_forward(z, z, torch.zeros_like(pose0[:1]), hand[:1], scale[:1], shape[:1], expr[:1])
            rest = rest[0] if isinstance(rest, (tuple, list)) else rest     # verts only -> plain tensor
            rest = rest.reshape(-1, 3)
            h_rest = float(rest[:, 1].max() - rest[:, 1].min())
        k = height_m / h_rest
        for key in ("kp3d", "cam_t", "joints", "markers"):
            out[key] = out[key] * k
        out["refine_log"]["height_scale"] = dict(known_m=height_m, model_rest_m=round(h_rest, 3), k=round(k, 3))
        if log:
            print(f"      height: known {height_m:.2f} m, model {h_rest:.2f} m -> scale x{k:.3f}")
    if log:
        print(f"      refine done in {time.time() - t0:.0f}s (contacts l {contacts['l'].sum()}, r {contacts['r'].sum()})")
    return out


PER_FRAME = ("frames", "mhr", "shape", "scale", "kp3d", "cam_t", "joints", "focal", "markers", "global_rot", "body_pose",
             "hand_pose", "occluded")
POSITIONS = ("kp3d", "cam_t", "joints", "markers")


def refine_chunked(r, kp2d, est, fps, lm_idx, chunk=200, overlap=30, contacts=None, cam_ref=None, log=True, **kw):
    """Long clips in pieces (graphics memory stays the same for any length). Every piece uses the SAME body build
    (shape / bone scales = median of the whole clip), positions are blended across the overlap, joint angles switch
    in the middle of it (blending Euler angles can jump)."""
    n = len(r["frames"])
    if n <= chunk + overlap:
        return refine(r, kp2d, est, fps, lm_idx, contacts=contacts, cam_ref=cam_ref, log=log, **kw)
    r = dict(r)
    r["shape"] = np.repeat(np.median(np.asarray(r["shape"]), 0)[None], n, 0)
    r["scale"] = np.repeat(np.median(np.asarray(r["scale"]), 0)[None], n, 0)
    starts = list(range(0, n - overlap, chunk))
    pieces = []
    for k, s in enumerate(starts):
        e = min(n, s + chunk + overlap)
        sub = {key: (np.asarray(v)[s:e] if key in PER_FRAME and v is not None and len(v) == n else v) for key, v in r.items()}
        con = {q: np.asarray(contacts[q])[s:e] for q in "lr"} if contacts is not None else None
        cref = {q: np.asarray(cam_ref[q])[s:e] for q in ("R", "zoom")} if cam_ref is not None else None
        if log:
            print(f"      refine piece {k + 1}/{len(starts)}: frames {s}-{e - 1}", flush=True)
        pieces.append((s, e, refine(sub, kp2d[s:e], est, fps, lm_idx, contacts=con, cam_ref=cref, log=False, **kw)))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                                  # give the memory back before the next piece
        if e == n:
            break
    out = dict(pieces[0][2])
    keys = [key for key, v in pieces[0][2].items() if isinstance(v, np.ndarray) and len(v) == pieces[0][1] - pieces[0][0]]
    full = {key: np.zeros((n,) + pieces[0][2][key].shape[1:], pieces[0][2][key].dtype) for key in keys}
    for i, (s, e, o) in enumerate(pieces):
        nxt = pieces[i + 1][0] if i + 1 < len(pieces) else n          # where the next piece starts
        prv_end = pieces[i - 1][1] if i > 0 else 0                    # where the previous piece ends
        for key in keys:
            v = np.asarray(o[key])
            if key in POSITIONS:
                w = np.ones(e - s)
                if i > 0:                                             # fade in over the overlap with the previous
                    ov = prv_end - s
                    w[:ov] = np.linspace(0, 1, ov + 2)[1:-1]
                if i + 1 < len(pieces):                               # fade out over the overlap with the next
                    ov = e - nxt
                    w[e - s - ov:] = np.minimum(w[e - s - ov:], np.linspace(1, 0, ov + 2)[1:-1])
                full[key][s:e] += v * w.reshape((-1,) + (1,) * (v.ndim - 1))
            else:                                                     # angles etc.: hard switch mid-overlap
                a = s if i == 0 else (s + prv_end) // 2
                b = e if i + 1 == len(pieces) else (nxt + e) // 2
                full[key][a:b] = v[a - s:b - s]
    out.update(full)
    out["refine_log"] = dict(pieces[0][2].get("refine_log", {}), pieces=len(pieces), chunk=chunk, overlap=overlap)
    if log:
        print(f"      refine done in {len(pieces)} pieces of {chunk} frames")
    return out
