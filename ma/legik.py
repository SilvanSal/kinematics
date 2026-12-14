"""Feet on the floor by leg IK (foot-contact cleanup, as in motion-capture post-processing).

The pelvis and upper body stay exactly where the video put them; only the leg joint angles of the 3D body model
(hip, knee, ankle, ball: MHR pose parameters 50-67) change, so bone lengths cannot change and mesh, joints and stick
figure stay one body. Per foot and frame:
  - the video shows the foot planted (image contacts) -> its sole goes onto the floor (pulled down or lifted);
  - not planted -> only lifted if it would go through the floor;
  - short blend in time, and never below the floor.
The new leg angles are solved through the differentiable MHR model (the one inside SAM 3D Body) on the GPU:
targets are the ankle and ball joints moved vertically, mapped into the model's own space with the per-frame
similarity that links the model to our world joints.
"""
import numpy as np

LEG_PARAMS = list(range(50, 68))          # r_upleg_twist .. l_ball_bend
LEG_JOINTS = range(2, 34)                 # l_upleg .. r leg twist joints (MHR skeleton: legs are joints 2-33)
ANKLE = {"l": 5, "r": 21}                 # l_talocrural / r_talocrural
BALL = {"l": 8, "r": 24}
TSMOOTH = 0.3                             # steadiness of the leg corrections over time (higher: less foot jitter)
BODY_JOINTS = [1] + list(range(34, 127))  # root + spine, arms, head: the similarity is fitted on these


def _similarity(A, B):
    """B ~ s R A + t (Umeyama)."""
    ma, mb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((B - mb).T @ (A - ma))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / ((A - ma) ** 2).sum()
    return s, R, mb - s * R @ ma


HIP = {"l": 2, "r": 18}
KNEE = {"l": 3, "r": 19}
LEG_CAPS = [("l", "hip", "knee", 0.08), ("l", "knee", "ankle", 0.055), ("r", "hip", "knee", 0.08),
            ("r", "knee", "ankle", 0.055)]          # same radii as ma/collide.py (thigh, shin)
W_OVERLAP = 300.0                                   # leg volumes inside the other fighter: strongly penalised
TOL = 0.01


def _seg_dist_t(a0, a1, b0, b1):
    """torch: closest distance between segments (broadcast over leading dims)."""
    import torch
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = (d1 * d1).sum(-1); e = (d2 * d2).sum(-1); f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1); b = (d1 * d2).sum(-1)
    den = a * e - b * b
    sp = torch.where(den > 1e-9, ((b * f - c * e) / den.clamp_min(1e-9)).clamp(0, 1), torch.zeros_like(den))
    t = torch.where(e > 1e-9, (b * sp + f) / e.clamp_min(1e-9), torch.zeros_like(e))
    s0 = torch.where(a > 1e-9, (-c / a.clamp_min(1e-9)).clamp(0, 1), torch.zeros_like(a))
    s1 = torch.where(a > 1e-9, ((b - c) / a.clamp_min(1e-9)).clamp(0, 1), torch.zeros_like(a))
    sp = torch.where(t < 0, s0, torch.where(t > 1, s1, sp))
    t = t.clamp(0, 1)
    return ((a0 + d1 * sp[..., None]) - (b0 + d2 * t[..., None])).norm(dim=-1)


def other_capsules(s_other, frames):
    """The other fighter's capsules (world) for the given video frames: (N, C, 2, 3), radii (C,), valid (N,)."""
    from . import collide
    from .pose3d_sam import K
    fo = {int(f): i for i, f in enumerate(s_other["frames"])}
    P = collide.points(np.asarray(s_other["kp3d"]), K)
    C = len(collide.CAPSULES)
    out = np.zeros((len(frames), C, 2, 3))
    ok = np.zeros(len(frames), bool)
    for i, f in enumerate(frames):
        j = fo.get(int(f))
        if j is None:
            continue
        ok[i] = True
        for c, (_, a, b, _) in enumerate(collide.CAPSULES):
            out[i, c, 0], out[i, c, 1] = P[a][j], P[b][j]
    return out, np.array([c[3] for c in collide.CAPSULES]), ok


def _attach(X, W):
    """Leg joint (index into the 127) nearest to each point over the clip (world arrays)."""
    leg = np.array(list(LEG_JOINTS))
    d = np.median(np.linalg.norm(np.asarray(X)[:, :, None] - np.asarray(W)[:, None, leg], axis=-1), 0)
    return leg[d.argmin(1)]


def foot_targets(s, fps, smooth_s=0.1, max_down=0.12, max_up=0.30):
    """Vertical move (N, 2) for the left/right foot: planted -> sole to the floor, else only out of the floor."""
    from scipy.ndimage import uniform_filter1d
    from .pose3d_sam import K
    k = s["kp3d"]
    n = len(k)
    c = s.get("contacts")
    c = np.asarray(c, bool).reshape(n, 2) if c is not None and np.asarray(c).size == 2 * n else np.zeros((n, 2), bool)
    out = np.zeros((n, 2))
    w = max(1, int(round(smooth_s * fps)) | 1)
    for j, q in enumerate("lr"):
        sole = np.min(k[:, [K[f"{q}_heel"], K[f"{q}_big_toe"], K[f"{q}_small_toe"]], 1], 1)
        d = np.where(c[:, j], -sole, np.maximum(0.0, -sole))
        d = np.clip(uniform_filter1d(d, w, mode="nearest"), -max_down, max_up)
        out[:, j] = np.maximum(d, -sole)                  # never below the floor
    return out


def solve(s, est, fps, iters=200, chunk=300, log=True, name="", other=None):
    """other: the other fighter's sk dict (held fixed): this fighter's thighs / shins may not enter his volumes."""
    import torch
    n = len(s["kp3d"])
    if "mhr_params" not in s or "joints" not in s or len(s["mhr_params"]) != n or np.asarray(s["joints"]).shape[1] != 127:
        return None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mhr = est.model.head_pose.mhr
    dq = foot_targets(s, fps)
    mp0 = np.asarray(s["mhr_params"], np.float32)
    shape = np.asarray(s["shape"], np.float32).reshape(-1)[:45]
    W = np.asarray(s["joints"], np.float64)

    def fk(mp_t):
        sh = torch.as_tensor(shape, device=dev)[None].expand(len(mp_t), -1)
        _, st = mhr(sh, mp_t, torch.zeros((len(mp_t), 72), device=dev))
        return st[..., :3] / 100.0, st[..., 3:7]

    import roma
    from .pose3d_sam import K
    soles = [K[f"{q}_{p}"] for q in "lr" for p in ("heel", "big_toe", "small_toe")]
    sole_side = [0, 0, 0, 1, 1, 1]
    att = _attach(np.asarray(s["kp3d"])[:, soles], W)            # leg joint carrying each sole point
    if other is not None:
        oc_w, oc_r, oc_ok = other_capsules(other, s["frames"])
    new_mp = mp0.copy()
    sims = []
    res_before, res_after = [], []
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        mp_t = torch.as_tensor(mp0[a:b], device=dev)
        with torch.no_grad():
            J0, J0q = fk(mp_t)
        Rj0 = roma.unitquat_to_rotmat(J0q[:, att]).cpu().numpy().astype(np.float64)       # (n, 6, 3, 3)
        J0 = J0.cpu().numpy().astype(np.float64)
        sim = [_similarity(J0[i, BODY_JOINTS], W[a + i, BODY_JOINTS]) for i in range(b - a)]
        sims += sim
        to_m = lambda i, x: sim[i][1].T @ (x - sim[i][2]) / sim[i][0]       # world -> model space
        kp = np.asarray(s["kp3d"])
        tgt_j = np.zeros((b - a, 2, 3))
        tgt_s = np.zeros((b - a, 6, 3))
        loc = np.zeros((b - a, 6, 3))
        for i in range(b - a):
            for col, q in enumerate("lr"):
                tgt_j[i, col] = to_m(i, W[a + i, ANKLE[q]] + np.array([0.0, dq[a + i, col], 0.0]))
            for m, (ki, side) in enumerate(zip(soles, sole_side)):
                xm = to_m(i, kp[a + i, ki])
                loc[i, m] = Rj0[i, m].T @ (xm - J0[i, att[m]])            # point in its joint's frame
                tgt_s[i, m] = to_m(i, kp[a + i, ki] + np.array([0.0, dq[a + i, side], 0.0]))
        tgt_j_t = torch.as_tensor(tgt_j, dtype=torch.float32, device=dev)
        tgt_s_t = torch.as_tensor(tgt_s, dtype=torch.float32, device=dev)
        loc_t = torch.as_tensor(loc, dtype=torch.float32, device=dev)
        att_t = torch.as_tensor(att, device=dev)
        if other is not None:      # the other fighter's capsules in this fighter's model space (per frame)
            ocm = np.zeros((b - a,) + oc_w.shape[1:])
            orad = np.zeros((b - a, len(oc_r)))
            for i in range(b - a):
                sc_, R_, t_ = sim[i]
                ocm[i] = np.einsum("ji,cpj->cpi", R_, oc_w[a + i] - t_) / sc_
                orad[i] = oc_r / sc_
            ocm_t = torch.as_tensor(ocm, dtype=torch.float32, device=dev)
            orad_t = torch.as_tensor(orad, dtype=torch.float32, device=dev)
            ook_t = torch.as_tensor(oc_ok[a:b], dtype=torch.float32, device=dev)
            jid = {"hip": HIP, "knee": KNEE, "ankle": ANKLE}
            cap_a = torch.as_tensor([jid[p0][q] for q, p0, p1, r in LEG_CAPS], device=dev)
            cap_b = torch.as_tensor([jid[p1][q] for q, p0, p1, r in LEG_CAPS], device=dev)
            cap_r = torch.as_tensor([r for *_, r in LEG_CAPS], dtype=torch.float32, device=dev)
        idx = [ANKLE["l"], ANKLE["r"]]
        delta = torch.zeros((b - a, len(LEG_PARAMS)), device=dev, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.03)
        base = torch.as_tensor(mp0[a:b], device=dev)
        legi = torch.as_tensor(LEG_PARAMS, device=dev)
        for it in range(iters):
            mp_new = base.index_add(1, legi, delta)
            J, Jq = fk(mp_new)
            P = torch.einsum("npij,npj->npi", roma.unitquat_to_rotmat(Jq[:, att_t]), loc_t) + J[:, att_t]
            err = torch.cat([((J[:, idx] - tgt_j_t) ** 2).sum(-1), ((P - tgt_s_t) ** 2).sum(-1)], 1)
            loss = err.sum() + 1e-3 * (delta ** 2).sum() + TSMOOTH * ((delta[1:] - delta[:-1]) ** 2).sum()
            if other is not None:
                A0, A1 = J[:, cap_a][:, :, None], J[:, cap_b][:, :, None]          # (n, 4, 1, 3)
                d_ = _seg_dist_t(A0, A1, ocm_t[:, None, :, 0], ocm_t[:, None, :, 1])   # (n, 4, C)
                pen = torch.relu(cap_r[None, :, None] + orad_t[:, None, :] + TOL - d_)
                loss = loss + W_OVERLAP * (pen ** 2 * ook_t[:, None, None]).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it == 0:
                res_before.append(err.detach().sqrt().cpu().numpy())
        res_after.append(err.detach().sqrt().cpu().numpy())
        new_mp[a:b, LEG_PARAMS] += delta.detach().cpu().numpy()
        del delta, opt
        torch.cuda.empty_cache()

    # new leg joints in world + every leg-attached point carried rigidly with its joint
    J_old, Q_old, J_new, Q_new = [], [], [], []
    with torch.no_grad():
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            j0, q0 = fk(torch.as_tensor(mp0[a:b], device=dev))
            j1, q1 = fk(torch.as_tensor(new_mp[a:b], device=dev))
            J_old.append(j0.cpu().numpy()); Q_old.append(q0.cpu().numpy())
            J_new.append(j1.cpu().numpy()); Q_new.append(q1.cpu().numpy())
    J_old, Q_old, J_new, Q_new = (np.concatenate(x).astype(np.float64) for x in (J_old, Q_old, J_new, Q_new))
    from scipy.spatial.transform import Rotation
    leg = np.array(list(LEG_JOINTS))
    Ro = Rotation.from_quat(Q_old[:, leg].reshape(-1, 4)).as_matrix().reshape(n, len(leg), 3, 3)
    Rn = Rotation.from_quat(Q_new[:, leg].reshape(-1, 4)).as_matrix().reshape(n, len(leg), 3, 3)
    sc = np.array([x[0] for x in sims])
    R = np.stack([x[1] for x in sims])
    t = np.stack([x[2] for x in sims])
    to_w = lambda X: sc[:, None, None] * np.einsum("nij,nkj->nki", R, X) + t[:, None, :]
    Jw_old, Jw_new = to_w(J_old[:, leg]), to_w(J_new[:, leg])
    # world rotation of each leg joint = R_sim @ R_model; a point moves with  Rn Ro^T  about its joint
    Mo = np.einsum("nij,nljk->nlik", R, Ro)
    Mn = np.einsum("nij,nljk->nlik", R, Rn)

    def carry(X):
        X = np.asarray(X, np.float64)
        dist = np.median(np.linalg.norm(X[:, :, None] - np.asarray(W)[:, None, :, :], axis=-1), 0)   # (P, 127)
        near = dist.argmin(1)
        out = X.copy()
        for p_, jn in enumerate(near):
            if jn in LEG_JOINTS:
                li = jn - LEG_JOINTS.start
                loc = np.einsum("nji,nj->ni", Mo[:, li], X[:, p_] - Jw_old[:, li])
                out[:, p_] = np.einsum("nij,nj->ni", Mn[:, li], loc) + Jw_new[:, li]
        return out

    s["kp3d"] = carry(s["kp3d"])
    s["xyz"] = s["kp3d"]
    if "markers" in s and s["markers"] is not None and len(s["markers"]) == n:
        s["markers"] = carry(s["markers"])
    Wn = W.copy()
    Wn[:, leg] = Jw_new
    s["joints"] = Wn
    s["mhr_params"] = new_mp
    if "ring_M" in s:                                   # camera-frame copies follow the world arrays
        from .camcomp import TO_UP
        M, o = np.asarray(s["ring_M"]), np.asarray(s["ring_o"])
        for wk, ck in (("kp3d", "kp3d_cam"), ("joints", "joints_cam"), ("markers", "markers_cam")):
            if wk in s and ck in s and s[wk] is not None:
                s[ck] = ((s[wk] - o) @ M) * TO_UP
    from .ring import shift_cam
    pts = s["kp3d"][:, :70, 1]
    lift = np.maximum(0.0, -pts.min(1))
    if lift.any():
        d3 = np.zeros((n, 3))
        d3[:, 1] = lift
        for key in ("kp3d", "joints", "markers"):
            if key in s and s[key] is not None and len(s[key]) == n:
                s[key] = s[key] + d3[:, None, :]
        s["xyz"] = s["kp3d"]
        shift_cam(s, d3)
    rb, ra = np.concatenate(res_before), np.concatenate(res_after)
    if log:
        print(f"      leg IK ({name}): feet moved median {np.median(np.abs(dq)) * 100:.1f} cm (max "
              f"{np.abs(dq).max() * 100:.0f}); joint target error {np.median(rb) * 100:.1f} -> {np.median(ra) * 100:.1f} cm "
              f"(p95 {np.percentile(ra, 95) * 100:.1f}); out of reach -> lifted in {np.mean(lift > 0.002):.0%} of frames "
              f"(median {np.median(lift[lift > 0.002]) * 100 if (lift > 0.002).any() else 0:.1f} cm)")
    return dict(dq=dq, err_cm=float(np.median(ra) * 100))
