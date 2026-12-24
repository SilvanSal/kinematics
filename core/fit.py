"""The 3D fit: both fighters, all pictures of a shot at once, in ring coordinates (metres, y up, canvas y = 0).

Unknown per picture and fighter: rotation of the whole body, 76 joint angles, position. Unknown once per shot: 28 bone
scales, the size and a constant tilt error of the start poses per fighter, the error of the canvas height, and the two
directions in which the ring lines leave the camera undecided (core.camera: mode_*).

Every term is a robust least squares term on the 25 body points or on the unknowns themselves, so the gradient and the
Gauss-Newton matrix are exact and need no automatic differentiation:
    point terms -> gradient and 3x3 blocks per point -> chain rule with the body's Jacobian -> core.solve -> accept test
Loss convention: loss = sum w * rho(r^2); `gradient` and `matrix` are half of its derivatives.
"""
import time
from pathlib import Path

import numpy as np
import torch

from core.body import FEET, HIPS, P, Body, left_jacobian, rotation
from core.solve import solve_shot

PRIOR = Path(__file__).with_name("prior.npz")

# capsules for "two bodies cannot be in the same place": ends (mean of points), radius in metres
_c = lambda a, b, r: ([P[i] for i in a.split()], [P[i] for i in b.split()], r)
CAPSULES = [_c("l_hip r_hip", "l_shoulder r_shoulder", .15), _c("l_ear r_ear", "l_ear r_ear", .11),
            _c("l_shoulder", "l_elbow", .055), _c("r_shoulder", "r_elbow", .055), _c("l_elbow", "l_wrist", .045),
            _c("r_elbow", "r_wrist", .045), _c("l_fist", "l_fist", .065), _c("r_fist", "r_fist", .065),
            _c("l_hip", "l_knee", .08), _c("r_hip", "r_knee", .08), _c("l_knee", "l_ankle", .055),
            _c("r_knee", "r_ankle", .055)]
SOLE_POINTS = sum(FEET, [])                                # l big toe, small toe, heel, r big toe, small toe, heel
SOLE_REST = [.019, .014, .027] * 2                         # their height above the lowest skin of a flat foot, m
# share of the body mass that moves with each point (Dempster's segment masses put on the ends of the segments)
MASS = {"l_ear": .040, "r_ear": .040, "l_shoulder": .140, "r_shoulder": .140, "l_hip": .165, "r_hip": .165,
        "l_elbow": .021, "r_elbow": .021, "l_wrist": .016, "r_wrist": .016, "l_knee": .069, "r_knee": .069,
        "l_ankle": .034, "r_ankle": .034, "l_big_toe": .008, "r_big_toe": .008}

SETTINGS = dict(
    # picture evidence: standard deviation (m beside the viewing ray), weight, softening constant of the robust curve
    sources=dict(sam=(.03, 1.0, 9.0), yolo=(.02, 0.0, 16.0), net=(.02, 3.0, 400.0)),
    net_depth=0.6,                                         # share of core.detect in the depth of a point it sees clearly
    # shape of the body as the network sees it: sd sideways and along the view (m)
    shape3d=.3, shape_side=.05, shape_depth=.10, shape_c=9.0,
    front=1.0, front_sd=.04, front_c=25.0,                 # a visible point behind the other's skin: metres, robust limit
    # joint angles: prior weight (1 = as measured), softening, change per picture (rad at 60 pictures/s)
    pose=1.0, pose_c=0.0, pose_step=.35, turn_sd=.058,
    tilt=0.0, tilt_sd=.05,                                 # mean tilt error of the network: tilt * camera pitch
    # motion: usual acceleration (m/s^2) at 60 pictures/s and fastest believable speed (m/s) per group
    motion=.5, motion_c=9.0, acc_trunk=25., acc_hip=12., acc_elbow=50., acc_hand=250.,
    top_trunk=6., top_leg=8., top_elbow=10., top_hand=14., speed=1.0,
    # feet
    sink_sd=.01, floor_sd=.015, floor_c=9.0, floor2=.5, floor2_sd=.03, floor2_c=2.0, slide=.5, slide_sd=.15, slide_c=4.0,
    balance=.03, balance_sd=.15,
    overlap_sd=.015, rope=.2, rope_sd=.05,
    bone_sd=.034, height_sd=.01, unknown_height_sd=.04,
    firm=100.0,                                            # errors of the picture points last for many pictures: what is
                                                           # shared by the shot must not be judged as if they were independent
    softness=(16.0, 1.0), max_steps=40, tol=1e-3)


def soft(e, c):
    """Robust curve c e / (c + e) of the squared residual e, and its derivative."""
    return c * e / (c + e), (c / (c + e)) ** 2


class ShotFit:
    def __init__(self, shot, model, device="cuda", dtype=torch.float32, **settings):
        """shot: from core.init (pictures, time, view, people)."""
        self.set = {**SETTINGS, **settings}
        q = self.set
        self.shot, self.device, self.dtype = shot, device, dtype
        to = self._to
        people, view = shot.people, shot.view
        self.A, self.T = len(people), len(shot.time)
        A, T, N = self.A, self.T, self.A * self.T
        self.body = Body(model, np.stack([p["shape"] for p in people]), np.stack([p["bone"] for p in people]),
                         [p["height"] or 1.8 for p in people], device, dtype)
        self.K = self.body.K
        self.n_pose = self.body.n_pose
        self.p1 = self.n_pose + 6                          # unknowns per picture and fighter: turn, angles, position
        self.nb1 = 30                                      # shared per fighter: 28 bones, size, tilt; then the canvas
        self.nb = self.nb1 * A + 3                          # + canvas height, two free directions of the camera
        self.who = torch.arange(A, device=device).repeat(T)
        self.pic = torch.arange(T, device=device).repeat_interleave(A)
        both = lambda k: to(np.stack([p[k] for p in people], 1)).flatten(0, 1)                  # (T*A, ...)
        self.R0, self.pose0, self.fingers, self.valid = both("R0"), both("pose0"), both("fingers"), both("valid")
        self.x = torch.zeros(N, self.p1, device=device, dtype=dtype)
        self.x[:, -3:] = both("T0")
        self.s = torch.zeros(self.nb, device=device, dtype=dtype)
        self._camera(view)
        self._priors(view, people)
        self._time(shot.time)
        self._tables(shot)
        self.softness, self.front = 1.0, None
        X = self.points(self.x, self.s)
        self.shape0 = both("shape0") if "shape0" in people[0] else X - X[:, HIPS].mean(1, keepdim=True)
        self.trust = torch.ones(N, self.K, device=device, dtype=dtype)
        self.angle_trust = torch.ones(N, self.n_pose, device=device, dtype=dtype)
        self.set_evidence([p["seen"] for p in people])

    def _to(self, a):
        return torch.as_tensor(np.asarray(a), device=self.device, dtype=self.dtype)

    # ------------------------------------------------------------------------------------------------ tables
    def _camera(self, view):
        self.Rc = self._to(view.R)[self.pic]
        self.C = self._to(view.C)
        self.f = self._to(view.f)[self.pic]
        z = ((self.x[:, -3:] - self.C)[:, None] @ self.Rc.mT)[:, 0, 2]                         # distance of the fighter
        self.cam_var = (self._to(view.sd)[self.pic] / self.f * z)[:, None, None] ** 2          # camera error, m^2
        self.half = view.half
        self.mode_turn = self._to(view.mode_turn)[self.pic]                                    # (N,3,2)
        self.mode_focal, self.mode_C = self._to(view.mode_focal)[self.pic], self._to(view.mode_C)
        q = self.set
        D = self._to([1 / q["shape_side"] ** 2] * 2 + [1 / q["shape_depth"] ** 2])
        self.shape_W = torch.einsum("nji,j,njk->nik", self.Rc, D, self.Rc)
        self.right = self.Rc[:, 0]                                                             # tilt axis, ring frame

    def _priors(self, view, people):
        q, to, A = self.set, self._to, self.A
        z = np.load(PRIOR) if PRIOR.exists() else None
        z = people[0].get("prior", z)
        n = self.n_pose
        self.angle_w = to(1 / z["pose_sd"] ** 2) if z is not None else torch.full((n,), 30., device=self.device,
                                                                                  dtype=self.dtype)
        self.angle_mean = to(z["pose_mean"]) if z is not None else torch.zeros(n, device=self.device, dtype=self.dtype)
        # known heights: the standing height may change little, but the ring size (hence every length) is uncertain too
        dh = []
        for a in range(A):
            b0 = self.body.bone0[a:a + 1]
            step = torch.cat([b0, b0 + .1 * torch.eye(28, device=self.device, dtype=self.dtype)])
            h = torch.cat([self.body.standing_height(a, part) for part in step.split(8)]).log()
            dh.append((h[1:] - h[0]) / .1)
        G = torch.zeros(A, self.nb, device=self.device, dtype=self.dtype)
        for a in range(A):
            G[a, a * self.nb1:a * self.nb1 + 28] = dh[a].to(self.device)
            G[a, a * self.nb1 + 28] = 1
        sd = to([q["height_sd"] if p["height"] else q["unknown_height_sd"] for p in people])
        cov = torch.diag(sd ** 2) + view.scale_sd ** 2
        S = q["firm"] * G.T @ torch.linalg.inv(cov) @ G
        pitch = float(np.arcsin(-np.asarray(view.R)[:, 2, 1]).mean())                          # camera looks down by
        mean = torch.zeros(self.nb, device=self.device, dtype=self.dtype)
        for a in range(A):
            i = a * self.nb1
            S[range(i, i + 28), range(i, i + 28)] += 1 / q["bone_sd"] ** 2
            S[i + 29, i + 29] += q["firm"] / q["tilt_sd"] ** 2
            mean[i + 29] = q["tilt"] * pitch
        S[-3, -3] += q["firm"] / max(view.canvas_sd, 1e-4) ** 2
        S[-2, -2] += q["firm"]
        S[-1, -1] += q["firm"]
        self.shared_W, self.shared_mean = S, mean
        self.s[:] = mean

    def _time(self, t):
        q, to = self.set, self._to
        t = np.asarray(t, float)
        h = np.diff(t)
        self.dt = to(h)[:, None, None]
        h1, h2 = h[:-1], h[1:]
        self.acc = [to(v)[:, None, None] for v in (2 / (h1 * (h1 + h2)), -2 / (h1 * h2), 2 / (h2 * (h1 + h2)))]
        n = self.K
        usual, top = np.full(n, q["acc_trunk"]), np.full(n, q["top_trunk"])
        hands, elbows = [P[i] for i in ("l_wrist", "r_wrist", "l_fist", "r_fist")], [P["l_elbow"], P["r_elbow"]]
        usual[hands], usual[elbows], usual[HIPS] = q["acc_hand"], q["acc_elbow"], q["acc_hip"]
        top[P["l_knee"]:P["r_heel"] + 1], top[hands], top[elbows] = q["top_leg"], q["top_hand"], q["top_elbow"]
        self.top = to(top)
        self.acc_w = to(q["motion"] * (h1 + h2)[:, None] / 2 * 60 / usual ** 2)[:, None]      # (T-2,1,K)
        self.pose_step_w = to(1 / q["pose_step"] ** 2 / (h * 60))[:, None, None]

    def _tables(self, shot):
        K, to = self.K, self._to
        cap = np.zeros((len(CAPSULES), 2, K))
        for i, (a, b, _) in enumerate(CAPSULES):
            cap[i, 0, a], cap[i, 1, b] = 1 / len(a), 1 / len(b)
        self.cap, self.radius = to(cap), to([c[2] for c in CAPSULES])
        self.foot = torch.tensor(SOLE_POINTS, device=self.device)
        self.foot_rest = to(SOLE_REST) + shot.sole
        centre = np.eye(K)
        centre[:, HIPS] -= .5
        self.centre = to(centre)                                                              # minus the pelvis
        b = np.zeros(K)
        for name, m in MASS.items():
            b[P[name]] = m
        b /= b.sum()
        b[SOLE_POINTS] -= 1 / 6
        self.over_feet = to(b)
        self.k_all = torch.arange(K, device=self.device)

    def set_evidence(self, seen):
        """seen: per fighter {source: (uv (T,K,2) pixels, weight (T,K))} or with a third entry: extra sd in metres."""
        view, q = self.shot.view, self.set
        self.seen = seen
        slopes, w, sd, c = [], [], [], []
        for name in seen[0]:
            s, weight, soft_c = q["sources"][name]
            if not weight:
                continue
            both = lambda i, f=lambda v: v: self._to(np.stack([f(p[name][i]) for p in seen], 1)).flatten(0, 1)
            slopes.append(both(0, view.slopes))
            w.append(both(1) * weight * (self.trust if name == "sam" else 1))
            own = both(2) if len(seen[0][name]) > 2 else torch.full_like(w[-1], s)
            sd.append(own)
            c.append(torch.full_like(own, soft_c))
        self.src = [torch.stack(v, 1) for v in (slopes, w, sd, c)]                            # (N, sources, K, ...)

    def set_trust(self, trust):
        """trust (A,T,K) 0..1: how far the network's own body is believed per point. Where the picture shows a limb
        somewhere else, neither its 3D points nor its joint angles may hold the limb back."""
        self.trust = self._to(np.stack(trust, 1)).flatten(0, 1)
        if not hasattr(self, "limbs"):
            _, J, _ = self._points(self.x[:1], self.s, slice(0, 1), True)
            size = J[0, 3:-3].view(self.n_pose, self.K, 3).norm(dim=-1)
            self.limbs = []
            for s in "lr":
                for names in (("elbow", "wrist", "fist"),):
                    mine = [P[f"{s}_{n}"] for n in names]
                    rest = [k for k in range(self.K) if k not in mine]
                    self.limbs.append((mine, (size[:, mine].amax(1) > 1e-4) & (size[:, rest].amax(1) < 1e-4)))
        self.angle_trust = torch.ones_like(self.angle_trust)
        for points, columns in self.limbs:
            t = self.trust[:, points].amin(1)
            self.angle_trust[:, columns] = (.05 + .95 * t)[:, None]
        self.set_evidence(self.seen)

    def set_front(self, limit, w):
        """limit (A,T,K): depth of the other fighter's skin at the place of each point (inf: none), w: how clearly the point
        itself is seen, 0..1. The points are middles of gloves and joints: they may lie 8 cm deeper than the skin."""
        w = np.where(np.isfinite(limit), w, 0)
        both = lambda v: self._to(np.stack(v, 1)).flatten(0, 1)
        self.root = torch.tensor([P[n[0] + "_shoulder"] if n[2:] in ("elbow", "wrist", "fist") else k for n, k in P.items()],
                                 device=self.device)
        X = self.points(self.x, self.s)
        z = ((X - self.C) * self.Rc[:, None, 2]).sum(-1)[:, self.root]
        self.front = both(np.where(np.isfinite(limit), limit, 0) + .08) - z, both(w)

    def set_depth(self, z, w):
        """z (A,T,K): second opinion on the depth behind the pelvis (m), w its weight 0..1; mixed into the body shape."""
        if not hasattr(self, "shape_sam"):
            self.shape_sam = self.shape0
        both = lambda v: self._to(np.stack(v, 1)).flatten(0, 1)
        own = self.shape_sam @ self.Rc.mT
        own[..., 2] += self.set["net_depth"] * both(w) * (both(z) - own[..., 2])
        self.shape0 = own @ self.Rc

    # ------------------------------------------------------------------------------------------------ body points
    def points(self, x, s, jacobian=False, chunk=400):
        """-> X (N,K,3). jacobian: also Jx (N, p1, 3K) and Js (N, 29, 3K) for bones and size of the own fighter."""
        out = [self._points(x[i:i + chunk], s, slice(i, i + chunk), jacobian) for i in range(0, len(x), chunk)]
        return tuple(torch.cat(v) for v in zip(*out)) if jacobian else torch.cat(out)

    def _points(self, x, s, i, jacobian):
        who = self.who[i]
        shared = s[:-3].view(self.A, self.nb1)[who]
        size = torch.exp(shared[:, 28])[:, None, None]
        v, T = x[:, :3], x[:, None, -3:]
        R = rotation(v) @ self.R0[i]
        pose = self.pose0[i].index_add(1, self.body.pose_cols, x[:, 3:-3])
        params = self.body.parameters(pose, self.fingers[i], self.body.bone0[who] + shared[:, :28])
        out = self.body.points(params, who, jacobian)
        if not jacobian:
            return (out @ R.mT) * size + T
        X, J = out
        Y = (X @ R.mT) * size
        J = (J @ R.mT[:, None]) * size[:, None]
        n = len(x)
        Jx = torch.zeros(n, self.p1, self.K, 3, device=self.device, dtype=self.dtype)
        L = left_jacobian(v).mT[:, :, None].expand(-1, -1, self.K, -1)
        Jx[:, :3] = torch.linalg.cross(L, Y[:, None].expand(-1, 3, -1, -1), dim=-1)
        Jx[:, 3:-3] = J[:, :self.n_pose]
        Jx[:, -3:] = torch.eye(3, device=self.device, dtype=self.dtype)[:, None]
        return Y + T, Jx.flatten(2), torch.cat([J[:, self.n_pose:], Y[:, None]], 1).flatten(2)

    # ------------------------------------------------------------------------------------------------ terms on points
    def point_terms(self, X, s, full):
        """Loss of all terms that depend on the points only. full: also their derivatives:
        g (N,K,3), M0 (T, 3KA, 3KA), M1 (T-1,A,K,3), M2 (T-2,A,K,3) diagonal couplings to the next pictures,
        gh (3), Hh (3,3), Mh (N,K,3,3): the same for canvas height and camera directions."""
        q, T, A, K, N = self.set, self.T, self.A, self.K, len(X)
        Y = X.view(T, A, K, 3)
        L = {}
        if full:
            g = torch.zeros_like(X)
            gy = g.view(T, A, K, 3)
            B = torch.zeros(N, K, 3, 3, device=self.device, dtype=self.dtype)                  # per point 3x3
            W = torch.zeros(T, A, K, 3, device=self.device, dtype=self.dtype)                  # per point, diagonal
            M1 = torch.zeros(T - 1, A, K, 3, device=self.device, dtype=self.dtype)
            M2 = torch.zeros(T - 2, A, K, 3, device=self.device, dtype=self.dtype)
            Mh = torch.zeros(N, K, 3, 3, device=self.device, dtype=self.dtype)
            gh, Hh = torch.zeros_like(s[-3:]), torch.zeros_like(Mh[0, 0])

        # picture: distance beside the viewing ray, x_cam - slope * z_cam
        slope, w, sd, c = self.src
        m = s[-2:]
        Rc = rotation(self.mode_turn @ m) @ self.Rc
        cam = (X - self.C - m @ self.mode_C) @ Rc.mT
        slope = slope * (1 - self.mode_focal @ m)[:, None, None, None]
        r = cam[:, None, :, :2] - slope * cam[:, None, :, 2:]
        var = sd ** 2 + self.cam_var
        rho, d = soft((r * r).sum(-1) / var, c * self.softness)
        L["picture"] = (rho * w).sum()
        if full:
            a = d * w / var
            sx, sy = slope.unbind(-1)
            gz = -(r * slope).sum(-1)
            gc = torch.stack([(a * r[..., 0]).sum(1), (a * r[..., 1]).sum(1), (a * gz).sum(1)], -1)
            g += gc @ Rc
            o = torch.zeros_like(a[:, 0])
            H = torch.stack([a.sum(1), o, -(a * sx).sum(1), o, a.sum(1), -(a * sy).sum(1), -(a * sx).sum(1),
                             -(a * sy).sum(1), (a * (sx * sx + sy * sy)).sum(1)], -1).unflatten(-1, (3, 3))
            B += Rc.mT[:, None] @ H @ Rc[:, None]
            for j in (0, 1):                                                                   # moving camera
                e = torch.linalg.cross(self.mode_turn[:, None, :, j].expand_as(cam), cam, dim=-1) \
                    - (Rc @ self.mode_C[j])[:, None]
                dr = e[:, None, :, :2] - slope * (e[:, None, :, 2:] - self.mode_focal[:, None, None, None, j]
                                                  * cam[:, None, :, 2:])
                gh[1 + j] += (a[..., None] * r * dr).sum()
                push = torch.cat([dr, -(dr * slope).sum(-1, keepdim=True)], -1)
                Mh[..., 1 + j] += (a[..., None] * push).sum(1) @ Rc
                Hh[1 + j, 1 + j] += (a[..., None] * dr * dr).sum()
                if j:
                    Hh[1, 2] += (a[..., None] * dr * first_dr).sum()
                    Hh[2, 1] = Hh[1, 2]
                first_dr = dr

        # what is clearly visible lies in front of the other fighter's body: only the arm reaches forward for that, so depths
        # count from the own shoulder
        if self.front is not None:
            limit, w = self.front
            z = ((X - self.C) * self.Rc[:, None, 2]).sum(-1)
            e = torch.relu(z - z[:, self.root] - limit) / q["front_sd"]
            rho, d = soft(e * e, q["front_c"])
            L["front"] = q["front"] * (w * rho).sum()
            if full:
                a = q["front"] * w * d / q["front_sd"]
                push = (a * e)[..., None] * self.Rc[:, None, 2]
                hold = 2 * (a * (e > 0) / q["front_sd"])[..., None, None] * (self.Rc[:, 2, :, None] * self.Rc[:, 2, None])[:, None]
                g += push - torch.zeros_like(g).index_add_(1, self.root, push)
                B += hold + torch.zeros_like(B).index_add_(1, self.root, hold)       # (u-v)^2 <= 2u^2 + 2v^2: safe steps

        # body shape as seen by the network
        d3 = X - X[:, HIPS].mean(1, keepdim=True) - self.shape0
        Wd = d3 @ self.shape_W
        rho, d = soft((d3 * Wd).sum(-1), q["shape_c"] * self.softness)
        a3 = q["shape3d"] * self.valid[:, None] * self.trust * d
        L["shape3d"] = q["shape3d"] * ((rho * self.trust).sum(1) * self.valid).sum()
        if full:
            g += self.centre.T @ (Wd * a3[..., None])

        # motion: accelerations, and speeds above the believable limit
        ca, cb, cc = (v[..., None] for v in self.acc)
        acc = ca * Y[:-2] + cb * Y[1:-1] + cc * Y[2:]
        c_m = q["motion_c"] * self.softness
        rho, d = soft((acc * acc).sum(-1) * self.acc_w / q["motion"], c_m)
        L["motion"] = q["motion"] * rho.sum()
        move = Y[1:] - Y[:-1]
        speed = move.norm(dim=-1).clamp_min(1e-6) / self.dt
        over = torch.relu(speed - self.top)
        L["speed"] = q["speed"] * (over ** 2).sum()
        if full:
            h = (self.acc_w * d)[..., None]
            for i, u in enumerate((ca, cb, cc)):
                gy[i:T - 2 + i] += h * u * acc
                W[i:T - 2 + i] += h * u * u
            M1[:-1] += h * ca * cb
            M1[1:] += h * cb * cc
            M2 += (h * ca * cc).expand_as(M2)
            a = (q["speed"] * over / speed / self.dt ** 2)[..., None]
            gy[1:] += a * move
            gy[:-1] -= a * move
            W[1:] += a
            W[:-1] += a
            M1 -= a

        # feet: never below the canvas, the lowest point on it, the other foot usually near it, no sliding
        up = X[:, self.foot, 1] - s[-3] - self.foot_rest
        sink = torch.relu(-up) / q["sink_sd"]
        feet = up.view(N, 2, 3)
        low, at = feet.min(2)
        first = low.argmin(1)
        lowest = low.gather(1, first[:, None])[:, 0]
        rho, d1 = soft((lowest / q["floor_sd"]) ** 2, q["floor_c"] * self.softness)
        other = low.gather(1, 1 - first[:, None])[:, 0]
        rho2, d2 = soft((other / q["floor2_sd"]) ** 2, q["floor2_c"] * self.softness)
        L["feet"] = (sink ** 2).sum() + rho.sum() + q["floor2"] * rho2.sum()
        slide = (Y[1:][:, :, self.foot] - Y[:-1][:, :, self.foot])[..., [0, 2]] / self.dt[..., None]
        rho, d3s = soft((slide ** 2).sum(-1) / q["slide_sd"] ** 2, q["slide_c"])
        L["slide"] = q["slide"] * rho.sum()
        if full:
            gu, hu = -sink / q["sink_sd"], (sink > 0).to(X) / q["sink_sd"] ** 2
            for f, value, a in ((first, lowest, d1 / q["floor_sd"] ** 2),
                                (1 - first, other, q["floor2"] * d2 / q["floor2_sd"] ** 2)):
                i = (3 * f + at.gather(1, f[:, None])[:, 0])[:, None]
                gu = gu.scatter_add(1, i, (a * value)[:, None])
                hu = hu.scatter_add(1, i, a[:, None])
            g[:, self.foot, 1] += gu
            W.view(N, K, 3)[:, self.foot, 1] += hu
            Mh[:, self.foot, 1, 0] -= hu
            gh[0] -= gu.sum()
            Hh[0, 0] += hu.sum()
            a = (q["slide"] * d3s / q["slide_sd"] ** 2 / self.dt)[..., None] * slide
            b = (q["slide"] * d3s / q["slide_sd"] ** 2 / self.dt ** 2)
            for ax, j in ((0, 0), (2, 1)):
                gy[1:, :, self.foot, ax] += a[..., j]
                gy[:-1, :, self.foot, ax] -= a[..., j]
                W[1:, :, self.foot, ax] += b
                W[:-1, :, self.foot, ax] += b
                M1[:, :, self.foot, ax] -= b

        # the centre of mass stays roughly over the feet; the ropes hold the fighters in the ring
        lean = torch.einsum("k,nkx->nx", self.over_feet, X)[:, [0, 2]] / q["balance_sd"]
        L["balance"] = q["balance"] * (lean ** 2).sum()
        flat = X[..., [0, 2]]
        out = torch.relu(flat.abs() - self.half - .1) / q["rope_sd"]
        L["rope"] = q["rope"] * (out ** 2).sum()
        if full:
            g[..., [0, 2]] += q["rope"] * out * flat.sign() / q["rope_sd"]
            W.view(N, K, 3)[..., [0, 2]] += q["rope"] * (out > 0) / q["rope_sd"] ** 2
            g[..., [0, 2]] += q["balance"] / q["balance_sd"] * self.over_feet[:, None] * lean[:, None]

        hits = None
        if A == 2:
            L["overlap"], hits = self._overlap(Y, full)
        loss = float(sum(L.values()))
        if not full:
            return loss, L

        B.diagonal(dim1=2, dim2=3).add_(W.view(N, K, 3))
        full_M = torch.einsum("ka,kb,nk->nab", self.centre, self.centre, a3)[..., None, None] * self.shape_W[:, None, None]
        full_M[:, self.k_all, self.k_all] += B
        bal = q["balance"] / q["balance_sd"] ** 2 * self.over_feet[:, None] * self.over_feet[None]
        full_M[..., 0, 0] += bal
        full_M[..., 2, 2] += bal
        full_M = full_M.permute(0, 1, 3, 2, 4).reshape(T, A, 3 * K, 3 * K)
        M0 = torch.zeros(T, A * 3 * K, A * 3 * K, device=self.device, dtype=self.dtype)
        for a in range(A):
            i = slice(a * 3 * K, (a + 1) * 3 * K)
            M0[:, i, i] = full_M[:, a]
        if hits is not None:
            t, row, res = hits
            gy.view(T, -1).index_add_(0, t, row * res[:, None])
            M0.index_add_(0, t, row[:, :, None] * row[:, None])
        return loss, L, g, M0, M1, M2, gh, Hh, Mh

    def _overlap(self, Y, full):
        """Capsules of the two fighters that run into each other (closest points of two segments)."""
        E = torch.einsum("cek,takx->tacex", self.cap, Y)
        a0, a1, b0, b1 = E[:, 0, :, None, 0], E[:, 0, :, None, 1], E[:, 1, None, :, 0], E[:, 1, None, :, 1]
        u, v, w = a1 - a0, b1 - b0, a0 - b0
        dot = lambda p, q: (p * q).sum(-1)
        uu, vv, uv, uw, vw = dot(u, u).clamp_min(1e-6), dot(v, v).clamp_min(1e-6), dot(u, v), dot(u, w), dot(v, w)
        i = ((uv * vw - uw * vv) / (uu * vv - uv * uv).clamp_min(1e-10)).clamp(0, 1)
        j = (uv * i + vw) / vv
        i = torch.where(j < 0, (-uw / uu).clamp(0, 1), torch.where(j > 1, ((uv - uw) / uu).clamp(0, 1), i))
        j = j.clamp(0, 1)
        gap = (a0 + u * i[..., None]) - (b0 + v * j[..., None])
        dist = gap.norm(dim=-1).clamp_min(1e-6)
        sd = self.set["overlap_sd"]
        deep = torch.relu(self.radius[:, None] + self.radius[None] - dist) / sd
        deep = deep * (self.valid.view(-1, 2).amin(1) > 0)[:, None, None]            # a guessed body pushes nobody away
        loss = (deep ** 2).sum()
        if not full:
            return loss, None
        t, m, n = torch.nonzero(deep > 0, as_tuple=True)
        if not len(t):
            return loss, None
        normal = gap[t, m, n] / dist[t, m, n][:, None]
        i, j = i[t, m, n][:, None], j[t, m, n][:, None]
        ka = self.cap[m, 0] * (1 - i) + self.cap[m, 1] * i
        kb = self.cap[n, 0] * (1 - j) + self.cap[n, 1] * j
        row = torch.cat([ka[..., None] * normal[:, None], -kb[..., None] * normal[:, None]], 1).flatten(1) * (-1 / sd)
        return loss, (t, row, deep[t, m, n])

    # ------------------------------------------------------------------------------------------------ priors
    def prior_terms(self, x, s, full):
        """Terms on the unknowns themselves. full: gradient and diagonal, and the coupling of rotation and tilt."""
        q, T, A = self.set, self.T, self.A
        tilt = s[:-3].view(A, self.nb1)[self.who, 29]
        turn = x[:, :3] - tilt[:, None] * self.right
        e = x[:, 3:-3] - self.angle_mean
        w_turn, w_e = 1 / q["turn_sd"] ** 2, q["pose"] * self.angle_w * self.angle_trust
        if q["pose_c"]:
            rho, d = soft(e * e * self.angle_w, q["pose_c"] * self.softness)
            loss_e, w_e = q["pose"] * (rho * self.angle_trust).sum(), w_e * d
        else:
            loss_e = (e * e * w_e).sum()
        z = x[:, 3:-3].view(T, A, -1)
        step = z[1:] - z[:-1]
        ds = s - self.shared_mean
        Ws = self.shared_W @ ds
        L = dict(pose=loss_e + w_turn * (turn ** 2).sum(), pose_step=(step ** 2 * self.pose_step_w).sum(),
                 shared=ds @ Ws)
        loss = float(sum(L.values()))
        if not full:
            return loss, L
        g = torch.zeros_like(x)
        g[:, :3], g[:, 3:-3] = w_turn * turn, w_e * e
        a = (self.pose_step_w * step)
        gt = g.view(T, A, -1)
        gt[1:, :, 3:-3] += a
        gt[:-1, :, 3:-3] -= a
        D = torch.zeros_like(x)
        D[:, :3], D[:, 3:-3] = w_turn, w_e
        Dt = D.view(T, A, -1)
        E = torch.zeros(T - 1, A, self.p1, device=self.device, dtype=self.dtype)
        E[..., 3:-3] = -self.pose_step_w
        Dt[1:, :, 3:-3] += self.pose_step_w
        Dt[:-1, :, 3:-3] += self.pose_step_w
        gs, S = Ws.clone(), self.shared_W.clone()
        for f in range(A):
            i, m = f * self.nb1 + 29, self.who == f
            gs[i] -= w_turn * (self.right[m] * turn[m]).sum()
            S[i, i] += w_turn * m.sum()
        return loss, L, g, D, E, gs, S, -w_turn * self.right

    # ------------------------------------------------------------------------------------------------ whole system
    def loss(self, x, s):
        a, La = self.point_terms(self.points(x, s), s, False)
        b, Lb = self.prior_terms(x, s, False)
        return a + b, {**La, **Lb}

    def system(self, x, s):
        T, A, p1, k3, nb1 = self.T, self.A, self.p1, 3 * self.K, self.nb1
        X, Jx, Js = self.points(x, s, True)
        la, La, g, M0, M1, M2, gh, Hh, Mh = self.point_terms(X, s, True)
        lb, Lb, gp, Dp, Ep, gs, S, tilt_row = self.prior_terms(x, s, True)
        J = torch.zeros(T, A * p1, A * k3, device=self.device, dtype=self.dtype)
        Sb = torch.zeros(T, self.nb, A * k3, device=self.device, dtype=self.dtype)
        Jx, Js = Jx.view(T, A, p1, k3), Js.view(T, A, 29, k3)
        for a in range(A):
            J[:, a * p1:(a + 1) * p1, a * k3:(a + 1) * k3] = Jx[:, a]
            Sb[:, a * nb1:a * nb1 + 29, a * k3:(a + 1) * k3] = Js[:, a]
        del X, Jx, Js
        m1, m2 = M1.reshape(T - 1, 1, -1), M2.reshape(T - 2, 1, -1)
        D = (J @ M0) @ J.mT
        E = (J[:-1] * m1) @ J[1:].mT
        F = (J[:-2] * m2) @ J[2:].mT
        St = Sb.mT
        V = M0 @ St
        V[:-1] += m1.mT * St[1:]
        V[1:] += m1.mT * St[:-1]
        V[:-2] += m2.mT * St[2:]
        V[2:] += m2.mT * St[:-2]
        Mh = Mh.reshape(T, -1, 3)
        V[:, :, -3:] += Mh                                                                     # canvas and camera
        C = J @ V
        SV = Sb @ V
        S = S + SV.sum(0)
        S[-3:] += (Sb @ Mh).sum(0).T
        S[-3:, -3:] += Hh
        g = g.reshape(T, -1, 1)
        G = (J @ g)[..., 0] + gp.view(T, -1)
        gs = gs + (Sb @ g)[..., 0].sum(0)
        gs[-3:] += gh
        D.diagonal(dim1=1, dim2=2).add_(Dp.view(T, -1))
        E.diagonal(dim1=1, dim2=2).add_(Ep.view(T - 1, -1))
        for a in range(A):
            C[:, a * p1:a * p1 + 3, a * nb1 + 29] += tilt_row.view(T, A, 3)[:, a]
        return la + lb, {**La, **Lb}, (D, E, F, C, S, G, gs)

    def run(self, softness=None, log=False, max_steps=None, tol=None):
        """Damped Gauss-Newton; the robust curves start wide and become narrow."""
        start = time.perf_counter()
        q, lam = self.set, 1e-3
        tol = tol or q["tol"]
        for self.softness in (softness or q["softness"]):
            lam = max(lam, 1e-3)
            for it in range(max_steps or q["max_steps"]):
                L, _, sys = self.system(self.x, self.s)
                dx_, ds_ = sys[0].diagonal(dim1=1, dim2=2), sys[4].diagonal()
                for _ in range(7):
                    dx, ds = solve_shot(*sys, damp=lam, damp_x=dx_, damp_s=ds_)
                    x, s = self.x + dx.reshape(self.x.shape), self.s + ds
                    new = self.loss(x, s)[0]
                    if np.isfinite(new) and new < L:
                        break
                    lam = min(max(lam * 8, 1e-4), 1e5)
                else:
                    new = L
                if log:
                    print(f"  softness {self.softness:4.0f} step {it:2d} loss {L:10.1f} -> {new:10.1f} "
                          f"damping {lam:.0e} {time.perf_counter() - start:.2f} s", flush=True)
                if new >= L:
                    break
                self.x, self.s, lam = x, s, max(lam * .2, 1e-6)
                if L - new < tol * L * (3 if self.softness > 1 else 1):
                    break
        self.seconds = time.perf_counter() - start
        self.parts = {k: round(float(v), 1) for k, v in self.loss(self.x, self.s)[1].items()}
        return self

    # ------------------------------------------------------------------------------------------------ results
    def skin(self):
        """Vertices of both fighters, per fighter (T,V,3)."""
        N = self.T * self.A
        pose = self.pose0.index_add(1, self.body.pose_cols, self.x[:, 3:-3])
        shared, out = self.s[:-3].view(self.A, self.nb1), []
        for a in range(self.A):
            i = torch.arange(a, N, self.A, device=self.device)
            par = self.body.parameters(pose[i], self.fingers[i], (self.body.bone0[a] + shared[a, :28]).expand(len(i), -1))
            v = self.body.mesh(rotation(self.x[i, :3]) @ self.R0[i], par, torch.zeros_like(self.x[i, -3:]), a)
            out.append((v * float(shared[a, 28].exp()) + self.x[i, -3:].cpu().float()[:, None]).numpy())
        return out

    def view(self):
        """The camera as the fit moved it."""
        return self.shot.view.moved(self.s[-2:].detach().cpu().numpy())

    def result(self, covariance=True):
        """X (A,T,K,3) in metres; sd (A,T,K,3): one standard deviation along picture right, down and depth."""
        T, A = self.T, self.A
        X, J, _ = self.points(self.x, self.s, True)
        out = dict(X=X.view(T, A, self.K, 3).transpose(0, 1), x=self.x.view(T, A, -1).transpose(0, 1),
                   shared=self.s[:-3].view(A, self.nb1), canvas=float(self.s[-3]), camera=self.s[-2:])
        if covariance:
            _, _, sys = self.system(self.x, self.s)
            _, _, V, Vs = solve_shot(*sys, covariance=True)
            p, sd = self.p1, []
            R = self.Rc.view(T, A, 3, 3)[:, 0]
            J = J.view(T, A, p, self.K, 3)
            for a in range(A):
                j = torch.einsum("tpkx,tyx->tkyp", J[:, a], R)
                v = torch.einsum("tkyp,tpq,tkyq->tky", j, V[:, a * p:(a + 1) * p, a * p:(a + 1) * p], j)
                sd.append(v.clamp_min(0).sqrt())
            out["sd"] = torch.stack(sd)
            out["shared_sd"] = Vs.diagonal().clamp_min(0).sqrt()
        return out


def main():
    import argparse
    import sys
    from core.body import ROOT, load_model
    a = argparse.ArgumentParser(description="Fits one shot: out/<clip>/fit_v2.npz")
    a.add_argument("clip")
    a.add_argument("--frames", help="first,last video frame")
    a.add_argument("--sheet", help="also draw old against new for these frames, e.g. 396,397,398")
    a = a.parse_args()
    sys.path.insert(0, str(ROOT / "third_party" / "sam-3d-body"))
    from core.init import load_shot
    from core.output import old_points, save, sheet
    from core.run import Pipeline, load_eyes
    torch.cuda.set_per_process_memory_fraction(.9)
    t = time.time()
    model = load_model()
    shot = load_shot(a.clip, model, *([int(x) for x in a.frames.split(",")] if a.frames else ()))
    ready = time.time() - t
    pipe = Pipeline(shot, model, load_eyes()).run()
    out = ROOT / "out" / a.clip
    result = save(pipe, out / "fit_v2.npz")
    print(f"{fit_text(pipe)}\nreading {ready:.0f} s, {pipe.seconds}, together {time.time() - t:.0f} s -> {out / 'fit_v2.npz'}")
    if a.sheet:
        sheet(a.clip, [int(f) for f in a.sheet.split(",")], result, out / "check_v2" / "sheet.jpg", old_points(a.clip), columns=6)


def fit_text(pipe):
    r = pipe.fit.result(False)
    lines = [f"{pipe.fit.T} pictures; canvas {r['canvas'] * 100:+.1f} cm, camera moved by {r['camera'].tolist()} sd"]
    for a, q in enumerate(r["shared"]):
        n = pipe.count()[a]
        lines.append(f"fighter {a + 1}: size {100 * (float(q[28].exp()) - 1):+.1f} %, tilt {np.degrees(float(q[29])):.1f} deg; "
                     f"[ok, hidden, conflict, unclear] " + ", ".join(f"{j} {v}" for j, v in n.items()))
    return "\n".join(lines + [f"other explanations tried: {pipe.repairs}"])


if __name__ == "__main__":
    main()
