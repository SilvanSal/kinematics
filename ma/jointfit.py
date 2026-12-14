"""Joint fit of both fighters in the ring: ONE optimisation that satisfies every rule at the same time.

Before, separate steps (feet on the canvas, path, separation) each moved the bodies and undid each other. Here both
fighters are optimised together (multi-person fitting, cf. Jiang et al. CVPR 2020 "Coherent reconstruction of
multiple humans", BUDDI 2024 for close contact), starting from each fighter's own fit (ma/refine.py):

  variables  per fighter and frame: body orientation and pose (MHR), translation in the frame's camera
  losses     video     joints projected into the frame match the 2D detections (hidden frames ignored)
             pose      stay close to the fighter's own fit (body-relative), no odd poses
             smooth    small joint accelerations in the RING frame (camera motion removed)
             floor     the lowest sole point is on the canvas, nothing below it
             planted   a planted foot does not move on the canvas (image contacts + "lower foot, moving slowly")
             ring      feet inside the ropes
             volumes   no part of one fighter inside the other (capsules: torso, head, arms, gloves, legs);
                       because all frames are fitted together, a glove stops at the surface it hits and the
                       motion before and after stays continuous (no whole-body shoving)
Everything is expressed through the camera model of camcomp (pan, tilt, zoom) and the ring fit (ma/ring.py).
"""
import time

import numpy as np
import torch

from . import camcomp
from .refine import COCO_TO_MHR70, COCO_W, FEET, _rotvec_to_mat, _runs

ROPES = 2.95                                   # m from the ring centre: inside the ropes (3.05) with a small margin
# capsules on MHR70 keypoints: (a, b, radius m); a pair of indices is averaged when given as a tuple
CAPS = [((9, 10), (5, 6), 0.15),              # torso: pelvis -> shoulder centre
        ((3, 4), (3, 4), 0.11),               # head: between the ears
        (5, 7, 0.055), (6, 8, 0.055),         # upper arms
        (7, 62, 0.045), (8, 41, 0.045),       # forearms (elbow -> wrist)
        (51, 51, 0.065), (30, 30, 0.065),     # gloves (hand centre)
        (9, 11, 0.08), (10, 12, 0.08),        # thighs
        (11, 13, 0.055), (12, 14, 0.055)]     # shins
SOLES = [15, 16, 17, 18, 19, 20]              # MHR70 toes + heels


def _pt(kp, a):
    return kp[:, list(a)].mean(1) if isinstance(a, tuple) else kp[:, a]


def _seg_dist(a0, a1, b0, b1):
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = (d1 * d1).sum(-1).clamp_min(1e-9)
    e = (d2 * d2).sum(-1).clamp_min(1e-9)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = (a * e - b * b).clamp_min(1e-9)
    s = ((b * f - c * e) / den).clamp(0, 1)
    t = ((b * s + f) / e)
    s = torch.where(t < 0, (-c / a).clamp(0, 1), torch.where(t > 1, ((b - c) / a).clamp(0, 1), s))
    t = t.clamp(0, 1)
    return ((a0 + d1 * s[..., None]) - (b0 + d2 * t[..., None])).norm(dim=-1)


def _capsules(kp):
    a0 = torch.stack([_pt(kp, c[0]) for c in CAPS], 1)
    a1 = torch.stack([_pt(kp, c[1]) for c in CAPS], 1)
    r = torch.tensor([c[2] for c in CAPS], device=kp.device, dtype=kp.dtype)
    return a0, a1, r


def fit(sk, tids, cam, ring, est, tracks, fps, iters=120, lr=0.015, log=True, w=None, match_current=False):
    from .ring import world_matrix
    W = dict(d2=1.0, prior3d=40.0, pose=0.5, smooth=25.0, root=2e-4, floor=200.0, below=2000.0, plant=5000.0,
             ring=1e5, volume=4000.0)
    W.update(w or {})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    head = est.model.head_pose
    M, o = world_matrix(ring, cam)
    Mt, ot = T(M), T(o)
    k_lens = float(ring["focal_scale"])
    up = T([1.0, -1.0, -1.0])
    t0 = time.time()
    P = {}
    for t in tids:
        s = sk[t]
        f = s["fit"]
        fr = np.asarray(s["frames"]).astype(int)
        N = len(fr)
        tr = tracks[t]
        idx = {int(x): i for i, x in enumerate(tr["frames"])}
        kp2d = np.stack([tr["kp"][idx[x]] if x in idx else np.zeros((17, 3)) for x in fr])
        occ = np.asarray(s.get("occluded", np.zeros(N, bool)), bool)
        kp2d[occ, :, 2] = 0
        import roma
        p = dict(fr=fr, N=N, R0=roma.euler_to_rotmat("ZYX", T(f["global_rot"])), pose0=T(f["body_pose"]),
                 hand=T(f["hand_pose"]), shape=T(f["shape"])[None].repeat(N, 1), scale=T(f["scale"])[None].repeat(N, 1),
                 expr=torch.zeros((N, 72), device=dev), z3=torch.zeros((N, 3), device=dev), hk=float(f["height_k"]),
                 focal=T(np.ravel(s["focal"])).reshape(N, 1), obs=T(kp2d[:, :, :2]),
                 conf=T(np.clip(kp2d[:, :, 2], 0, 1) ** 2 * COCO_W), Rf=T(cam["R"][fr]), zoom=T(cam["zoom"][fr]).reshape(N, 1),
                 d_rot=torch.zeros((N, 3), device=dev, requires_grad=True),
                 d_pose=torch.zeros((N, f["body_pose"].shape[1]), device=dev, requires_grad=True),
                 trans=T(f["cam_t"]).clone().requires_grad_(True))
        P[t] = p

    def forward(p, full=False):
        R = p["R0"] @ _rotvec_to_mat(p["d_rot"])
        grot = roma.rotmat_to_euler("ZYX", R)
        out = head.mhr_forward(p["z3"], grot, p["pose0"] + p["d_pose"], p["hand"], p["scale"], p["shape"], p["expr"],
                               return_keypoints=True, return_joint_coords=full, return_model_params=full, do_pcblend=full)
        kps = out[1][:, :70].clone() * p["hk"]
        kps[..., [1, 2]] *= -1
        res = dict(local=kps, cam=kps + p["trans"][:, None])
        if full:
            v = out[0].clone() * p["hk"]
            v[..., [1, 2]] *= -1
            jc = out[2].clone() * p["hk"]
            jc[..., [1, 2]] *= -1
            res.update(verts=v + p["trans"][:, None], joints=jc + p["trans"][:, None], params=out[3], grot=grot)
        return res

    def to_world(p, X):
        """camera of the frame -> reference camera (pan/tilt/zoom undone) -> lens fix -> ring coordinates."""
        dz = torch.cat([torch.zeros_like(p["trans"][:, :2]), p["trans"][:, 2:3] * (p["zoom"] - 1)], 1)
        Xr = torch.einsum("nij,nkj->nki", p["Rf"], X + dz[:, None])
        Xr = Xr * torch.tensor([1.0, 1.0, k_lens], device=dev)
        return (Xr * up) @ Mt.T + ot, Xr

    # initial state: body-relative pose to stay close to, contacts from the initial world feet
    with torch.no_grad():
        for t, p in P.items():
            o0 = forward(p)
            p["loc0"] = o0["local"] - o0["local"][:, [9, 10]].mean(1, keepdim=True)
            w0, _ = to_world(p, o0["cam"])
            # start from the CURRENT state (feet on the canvas, smoothed): the per-frame shift between the
            # optimiser's body and the current one is carried through the fit
            p["off"] = (T(sk[t]["kp3d"][:, :70]) - w0).mean(1, keepdim=True) if match_current else torch.zeros_like(w0[:, :1])
            w0 = w0 + p["off"]
            w0 = w0.cpu().numpy()
            ft = {q: w0[:, FEET[q]].mean(1) for q in "lr"}
            from scipy.signal import savgol_filter
            win = min(max(5, int(0.2 * fps) | 1), p["N"] - (1 - p["N"] % 2))
            sp = {q: np.linalg.norm(np.gradient(savgol_filter(ft[q][:, [0, 2]], win, 2, axis=0), axis=0), axis=1) * fps
                  if p["N"] >= 7 else np.zeros(p["N"]) for q in "lr"}
            # standing foot = the lower foot (a boxer steps with the OTHER foot); switch only when the other foot has
            # been clearly lower (> 2 cm) for 3 frames, so the stance does not flicker
            hl, hr = ft["l"][:, 1], ft["r"][:, 1]
            stand = np.zeros(p["N"], int)                 # 0 = left, 1 = right
            cur, cnt = (0 if hl[0] <= hr[0] else 1), 0
            for i in range(p["N"]):
                other_lower = (hr[i] < hl[i] - 0.02) if cur == 0 else (hl[i] < hr[i] - 0.02)
                cnt = cnt + 1 if other_lower else 0
                if cnt >= 3:
                    cur, cnt = 1 - cur, 0
                stand[i] = cur
            img = np.asarray(sk[t].get("contacts", np.zeros((p["N"], 2))), bool).reshape(p["N"], -1)
            con = {"l": (stand == 0) | img[:, 0], "r": (stand == 1) | img[:, 1]}
            p["runs"] = {q: _runs(con[q]) for q in "lr"}
            p["contacts"] = np.stack([con["l"], con["r"]], 1)
    # common frames of the two fighters (for the volume term)
    pair = None
    if len(tids) == 2:
        a, b = tids
        fa = {int(x): i for i, x in enumerate(P[a]["fr"])}
        fb = {int(x): i for i, x in enumerate(P[b]["fr"])}
        com = sorted(set(fa) & set(fb))
        if com:
            pair = (torch.as_tensor([fa[x] for x in com], device=dev), torch.as_tensor([fb[x] for x in com], device=dev))

    params = [x for p in P.values() for x in (p["d_rot"], p["d_pose"], p["trans"])]
    opt = torch.optim.Adam(params, lr=lr)
    hist = []
    for it in range(iters):
        opt.zero_grad()
        tot = torch.zeros((), device=dev)
        parts = {k: 0.0 for k in ("d2", "floor", "plant", "ring", "volume")}
        Wd = {}
        for t, p in P.items():
            o_ = forward(p)
            kp = o_["cam"]
            pc = kp[:, COCO_TO_MHR70]
            f_ = p["focal"]
            uv = torch.stack([f_ * pc[..., 0] / pc[..., 2].clamp_min(0.1) + cam["w"] / 2,
                              f_ * pc[..., 1] / pc[..., 2].clamp_min(0.1) + cam["h"] / 2], -1)
            e = ((uv - p["obs"]) / f_[..., None]).pow(2).sum(-1)
            sig = 0.02 ** 2
            l2d = (p["conf"] * (e * sig / (e + sig))).sum() / p["conf"].sum().clamp_min(1) / sig
            loc = o_["local"] - o_["local"][:, [9, 10]].mean(1, keepdim=True)
            lp3 = (loc - p["loc0"]).pow(2).sum(-1).mean()
            lpose = p["d_pose"].pow(2).mean() + p["d_rot"].pow(2).mean()
            Wk, _ = to_world(p, kp)
            Wk = Wk + p["off"]
            Wd[t] = Wk
            acc = Wk[2:] - 2 * Wk[1:-1] + Wk[:-2]
            lsm = acc.pow(2).sum(-1).mean()
            pel = Wk[:, [9, 10]].mean(1)
            lroot = ((pel[2:] - 2 * pel[1:-1] + pel[:-2]) * fps * fps).pow(2).sum(-1).mean()
            sole_y = Wk[:, SOLES, 1]
            low = -0.02 * torch.logsumexp(-sole_y / 0.02, dim=1)          # soft minimum = lowest sole point
            lfloor = low.pow(2).mean()
            lbelow = torch.relu(-sole_y).pow(2).mean()
            lplant = torch.zeros((), device=dev)
            for q in "lr":
                for a_, b_ in p["runs"][q]:
                    ftq = Wk[a_:b_, FEET[q]][..., [0, 2]]
                    lplant = lplant + (ftq - ftq.mean(0, keepdim=True)).pow(2).sum(-1).mean()
                    # a planted foot (footprint shown) really touches the canvas: its lower sole point at height 0
                    sole = Wk[a_:b_][:, FEET[q], 1]
                    lplant = lplant + (-0.01 * torch.logsumexp(-sole / 0.01, dim=1)).pow(2).mean()
            sxz = Wk[:, SOLES][..., [0, 2]].abs()
            lring = torch.relu(sxz - ROPES).pow(2).mean()
            tot = tot + (W["d2"] * l2d + W["prior3d"] * lp3 + W["pose"] * lpose + W["smooth"] * lsm + W["root"] * lroot
                         + W["floor"] * lfloor + W["below"] * lbelow + W["plant"] * lplant + W["ring"] * lring)
            parts["d2"] += float(l2d.detach())
            parts["floor"] += float(lfloor.detach())
            parts["plant"] += float(lplant.detach())
            parts["ring"] += float(lring.detach())
        if pair is not None:
            a, b = tids
            A0, A1, rA = _capsules(Wd[a][pair[0]])
            B0, B1, rB = _capsules(Wd[b][pair[1]])
            d = _seg_dist(A0[:, :, None], A1[:, :, None], B0[:, None], B1[:, None])
            pen = torch.relu(rA[:, None] + rB[None, :] - d)
            lvol = pen.pow(2).sum((1, 2)).mean()
            tot = tot + W["volume"] * lvol
            parts["volume"] = float(lvol.detach())
        tot.backward()
        opt.step()
        if log and (it % 40 == 0 or it == iters - 1):
            print(f"      joint fit it {it:3d}: total {float(tot):.4f}  " + "  ".join(f"{k} {v:.5f}" for k, v in parts.items()),
                  flush=True)
            hist.append((it, float(tot), dict(parts)))

    # write back: camera-frame arrays (reference camera), world (ring) arrays, MHR params for the mesh export
    lm = None
    with torch.no_grad():
        for t, p in P.items():
            s = sk[t]
            o_ = forward(p, full=True)
            Wk, Xr = to_world(p, o_["cam"])
            Wj, Xj = to_world(p, o_["joints"])
            Wk, Wj = Wk + p["off"], Wj + p["off"]
            if match_current:                              # camera-frame copies follow the shifted world
                Mt_inv = Mt                               # world = M @ (X * up) + o  ->  X = (M^T (world - o)) * up
                Xr = ((Wk - ot) @ Mt_inv) * up
                Xj = ((Wj - ot) @ Mt_inv) * up
            s["kp3d"] = Wk.cpu().numpy()
            s["xyz"] = s["kp3d"]
            s["joints"] = Wj.cpu().numpy()
            s["kp3d_cam"] = Xr.cpu().numpy()
            s["joints_cam"] = Xj.cpu().numpy()
            if "markers" in s and "marker_idx" in s:
                Wm, Xm = to_world(p, o_["verts"][:, torch.as_tensor(s["marker_idx"], device=dev)])
                Wm = Wm + p["off"]
                if match_current:
                    Xm = ((Wm - ot) @ Mt) * up
                s["markers"], s["markers_cam"] = Wm.cpu().numpy(), Xm.cpu().numpy()
            s["mhr_params"] = o_["params"].cpu().numpy()
            s["cam_t"] = p["trans"].detach().cpu().numpy()
            if W["plant"] > 0:                       # only replace contacts when the fit used its own
                s["contacts"] = p["contacts"]
            s["floor_rot"], s["ring_M"], s["ring_o"], s["lens_k"] = M, M, o, k_lens
            s["ring_camera"] = o.tolist()
            s["in_ring"] = True
            s["joint_fit"] = dict(seconds=round(time.time() - t0, 1), history=hist)
    if log:
        print(f"      joint fit of {len(tids)} fighters done in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------- local version
PER_FRAME_KEYS = ("frames", "kp3d", "xyz", "joints", "markers", "kp3d_cam", "joints_cam", "markers_cam", "mhr_params",
                  "cam_t", "focal", "occluded", "contacts", "kp2d")
FIT_KEYS = ("global_rot", "body_pose", "hand_pose", "cam_t")


MAX_WIN, WIN_OVERLAP = 200, 20


def _windows(sk, tids, fps, pad_s=0.3, tol=0.02):
    """Common-frame windows (video frame numbers) around the moments where the two bodies overlap."""
    from . import collide
    from .pose3d_sam import K
    a, b = tids
    fa = {int(f): i for i, f in enumerate(sk[a]["frames"])}
    fb = {int(f): i for i, f in enumerate(sk[b]["frames"])}
    com = sorted(set(fa) & set(fb))
    if not com:
        return []
    pen, _ = collide.penetration(collide.points(sk[a]["kp3d"][[fa[f] for f in com]], K),
                                 collide.points(sk[b]["kp3d"][[fb[f] for f in com]], K))
    bad = np.flatnonzero(pen > tol)
    if not len(bad):
        return []
    pad = int(pad_s * fps)
    out, cur = [], None
    for i in bad:
        lo, hi = max(0, i - pad), min(len(com) - 1, i + pad)
        if cur and lo <= cur[1] + 1:
            cur[1] = max(cur[1], hi)
        else:
            if cur:
                out.append(cur)
            cur = [lo, hi]
    out.append(cur)
    # long clinches -> pieces of at most MAX_WIN frames (graphics memory grows with the window; 8 GB ran out on
    # the 40 s Ali-Frazier clip); pieces overlap a little and are blended like any window edge
    pieces = []
    for lo, hi in out:
        while hi - lo + 1 > MAX_WIN:
            pieces.append((lo, lo + MAX_WIN - 1))
            lo += MAX_WIN - WIN_OVERLAP
        pieces.append((lo, hi))
    return [(com[lo], com[hi]) for lo, hi in pieces]


def _slice(s, idx):
    sub = {}
    n = len(s["frames"])
    for k, v in s.items():
        if k in PER_FRAME_KEYS and v is not None and hasattr(v, "__len__") and len(v) == n:
            sub[k] = np.asarray(v)[idx]
        elif k == "fit":
            sub[k] = {kk: (np.asarray(vv)[idx] if kk in FIT_KEYS else vv) for kk, vv in v.items()}
        else:
            sub[k] = v
    return sub


def fit_local(sk, tids, cam, ring, est, tracks, fps, iters=120, blend=6, log=True, w=None):
    """No-overlap joint fit ONLY around the moments where the bodies overlap (clinches, punches landing), each
    window on its own: little graphics memory, minutes instead of a quarter hour, the rest of the clip untouched.
    Window edges are blended over a few frames into the untouched motion."""
    import time as _t
    if len(tids) != 2:
        return
    t0 = _t.time()
    wins = _windows(sk, tids, fps)
    if log:
        print(f"      local no-overlap fit: {len(wins)} windows, {sum(b - a + 1 for a, b in wins)} frames")
    for (fa_, fb_) in wins:
        subs, idxs = {}, {}
        for t in tids:
            fr = np.asarray(sk[t]["frames"]).astype(int)
            idx = np.flatnonzero((fr >= fa_) & (fr <= fb_))
            idxs[t] = idx
            subs[t] = _slice(sk[t], idx)
        if min(len(i) for i in idxs.values()) < 5:
            continue
        fit(subs, tids, cam, ring, est, tracks, fps, iters=iters, log=False, w=w, match_current=True)
        import torch
        torch.cuda.empty_cache()
        for t in tids:
            s, sub, idx = sk[t], subs[t], idxs[t]
            m = len(idx)
            wgt = np.ones(m)
            r = min(blend, m // 3)
            if r:
                ramp = np.linspace(0, 1, r + 2)[1:-1]
                wgt[:r], wgt[-r:] = ramp, ramp[::-1]
            for k in ("kp3d", "joints", "markers", "kp3d_cam", "joints_cam", "markers_cam", "cam_t"):
                if k in sub and k in s and s[k] is not None:
                    old, new = np.asarray(s[k])[idx], np.asarray(sub[k])
                    ww = wgt.reshape((-1,) + (1,) * (old.ndim - 1))
                    arr = np.array(s[k], copy=True)
                    arr[idx] = old * (1 - ww) + new * ww
                    s[k] = arr
            if "mhr_params" in sub:                       # mesh pose: take the window's middle part
                core = slice(r, m - r) if r else slice(0, m)
                arr = np.array(s["mhr_params"], copy=True)
                arr[idx[core]] = np.asarray(sub["mhr_params"])[core]
                s["mhr_params"] = arr
            s["xyz"] = s["kp3d"]
    if log:
        print(f"      local no-overlap fit done in {_t.time() - t0:.0f}s")
