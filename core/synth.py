"""Rendered fight pictures with exactly known bodies: training pictures for core.detect and test clips for the fit.

Two MHR bodies in poses of earlier fits, changed at random (arms exchanged, punches that end on the opponent, distance,
viewing angle), with boxing gloves, cuffs, wristbands, trunks, boots, random colours and light, motion blur and video
noise, in front of real backgrounds. Nothing is copied from the look of a particular fighter.

    r = Renderer(model, poses, plates); picture, labels = r.scene(rng)
"""
import numpy as np
import torch
import cv2

from core.body import N_VERTS, P, ROOT, Body, hand_angles                       # noqa: F401
from core.init import View

SIZE = (1920, 1080)
HANDS = dict(r=(41, 28, 40), l=(62, 49, 61))                                    # wrist, index knuckle, little knuckle


# ------------------------------------------------------------------------------------------------ backgrounds
def make_plates(clip, targets=6, sources=28):
    """Empty ring pictures: frames of the clip turned onto each other (the camera only turns and zooms), people cut out."""
    import pickle
    out = ROOT / "out" / clip
    cam = np.load(out / "camera_v2.npz")
    good = np.nonzero(cam["valid"])[0]
    pick = good[np.linspace(0, len(good) - 1, sources).astype(int)]
    boxes = {}
    for t in pickle.loads((out / "cache_tracks.pkl").read_bytes()).values():
        for f, b in zip(t["frames"], t["boxes"]):
            boxes.setdefault(int(f), []).append(b)
    video, pictures = cv2.VideoCapture(str(out / "video.mp4")), {}
    for f in range(int(pick[-1]) + 1):
        ok, im = video.read()
        if f in set(pick.tolist()):
            pictures[f] = im
    plates = []
    for g in pick[np.linspace(1, sources - 2, targets).astype(int)]:
        stack = []
        for f in pick:
            H = cam["K"][g] @ cam["R"][g] @ cam["R"][f].T @ np.linalg.inv(cam["K"][f])
            mask = np.full(pictures[f].shape[:2], 255, np.uint8)
            for x0, y0, x1, y1 in boxes.get(int(f), []):
                w = .12 * (x1 - x0)
                mask[max(0, int(y0 - 20)):int(y1 + 25), max(0, int(x0 - w)):int(x1 + w)] = 0
            im = cv2.warpPerspective(pictures[f], H, SIZE).astype(np.float32)
            im[cv2.warpPerspective(mask, H, SIZE, flags=cv2.INTER_NEAREST) == 0] = np.nan
            stack.append(im[::2, ::2])
        with np.errstate(all="ignore"):
            p = np.nanmedian(np.stack(stack), 0)
        bad = np.isnan(p[..., 0])
        p = cv2.inpaint(np.nan_to_num(p).astype(np.uint8), bad.astype(np.uint8), 5, cv2.INPAINT_TELEA)
        plates.append(cv2.resize(p, SIZE))
    return np.stack(plates)


# ------------------------------------------------------------------------------------------------ drawing
def raster(uv, z, faces, size, limit=128):
    """uv (V,2) pixels, z (V) depth -> face index per pixel (-1 = none) and barycentric weights (H,W,3)."""
    w, h = size
    t, d = uv[faces], z[faces]
    low, high = t.amin(1).floor(), t.amax(1).ceil()
    a, b, c = t.unbind(1)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    span = (high - low).amax(1)
    keep = (high[:, 0] >= 0) & (high[:, 1] >= 0) & (low[:, 0] < w) & (low[:, 1] < h) & (d.amin(1) > .1)
    keep &= (area.abs() > 1e-6) & (span <= limit)
    far = 1 << 62
    buffer = torch.full((h * w,), far, dtype=torch.long, device=uv.device)
    edge = 0
    for size_ in (3, 6, 12, 24, 48, limit):
        face = torch.nonzero(keep & (span <= size_) & (span > edge))[:, 0]
        edge = size_
        g = torch.arange(size_ + 1, device=uv.device, dtype=uv.dtype)
        off = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
        for f in face.split(max(1, 6_000_000 // len(off))):
            q = low[f, None] + off
            w0, w1, w2 = _weights(q, t[f, None])
            ok = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            ok &= (q[..., 0] >= 0) & (q[..., 0] < w) & (q[..., 1] >= 0) & (q[..., 1] < h)
            zz = w0 * d[f, 0:1] + w1 * d[f, 1:2] + w2 * d[f, 2:3]
            key = ((zz * 1e5).long() << 20 | f[:, None])[ok]
            buffer.scatter_reduce_(0, (q[..., 1] * w + q[..., 0])[ok].long(), key, "amin")
    hit = torch.nonzero(buffer < far)[:, 0]
    f = buffer[hit] & ((1 << 20) - 1)
    q = torch.stack([hit % w, hit // w], -1).to(uv)
    return hit, f, torch.stack(_weights(q, t[f]), -1)


def _weights(q, t):
    a, b, c = t.unbind(-2)
    area = (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    w1 = ((q[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (q[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])) / area
    w2 = ((b[..., 0] - a[..., 0]) * (q[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (q[..., 0] - a[..., 0])) / area
    return 1 - w1 - w2, w1, w2


def ball(level=3):
    """Vertices and faces of a sphere."""
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=level)
    return np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int64)


def tube(n=24, rings=5):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.concatenate([np.c_[np.full(n, x), np.cos(a), np.sin(a)] for x in np.linspace(0, 1, rings)]).astype(np.float32)
    f = []
    for r in range(rings - 1):
        for i in range(n):
            p, q = r * n + i, r * n + (i + 1) % n
            f += [(p, q, p + n), (q, q + n, p + n)]
    return v, np.array(f)


# ------------------------------------------------------------------------------------------------ scenes
class Renderer:
    def __init__(self, model, poses, plates, device="cuda"):
        """poses: list of dicts with R, pose, T, fingers (T,2,...), bone, size, shape (2,...), one per clip."""
        self.dev, self.plates = device, plates
        self.poses = [{k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device) for k, v in p.items()}
                      for p in poses]
        self.faces = model.head["faces"].long().to(device)
        self.map = model.head["keypoint_mapping"].to(device).float()
        self.body = Body(model, np.concatenate([p["shape"].cpu() for p in self.poses]),
                         np.concatenate([p["bone"].cpu() for p in self.poses]), None, device)
        self.mhr = model.mhr.to(device)                                           # moves the shared model: do this last
        self._regions(model)
        self.ball, self.ball_f = (torch.as_tensor(a, device=device) for a in ball())
        self.tube, self.tube_f = (torch.as_tensor(a, device=device) for a in tube())

    def _regions(self, model):
        import json
        names = json.loads((ROOT / "models/mhr/joints.json").read_text())["joint_names"]
        skin = model.mhr.character_torch.linear_blend_skinning
        W = torch.zeros(N_VERTS, len(names), device=self.dev)
        W.index_put_((skin.vert_indices_flattened.long().to(self.dev), skin.skin_indices_flattened.long().to(self.dev)),
                     skin.skin_weights_flattened.float().to(self.dev), accumulate=True)
        fingers = ("pinky", "ring", "middle", "index", "thumb")
        hand = torch.tensor([any(k in n for k in fingers) or n[2:] == "wrist" for n in names], device=self.dev)
        leg = torch.tensor([any(k in n for k in ("leg", "foot", "talo", "subt", "transv", "ball")) for n in names],
                           device=self.dev)
        self.hand = W[:, hand].sum(1) > .5
        z = torch.zeros(1, 130, device=self.dev)
        par = self.body.parameters(z, torch.zeros(1, 54, device=self.dev), torch.zeros(1, 28, device=self.dev))
        self.rest = self.vertices(par, torch.zeros(1, 45, device=self.dev))[0][0]
        self.is_leg = W[:, leg].sum(1) > .5
        head = torch.tensor([n in ("c_head", "c_neck") or "eye" in n or "jaw" in n or "tongue" in n for n in names],
                            device=self.dev)
        self.is_head = W[:, head].sum(1) > .6
        used = ~self.hand[self.faces].any(1)
        self.body_f = self.faces[used]

    def vertices(self, params, shape):
        """-> vertices (N,V,3) and the 308 keypoints of SAM (N,308,3), metres."""
        with torch.no_grad():
            v, state = self.mhr(shape.expand(len(params), -1), params, torch.zeros(len(params), 72, device=self.dev))
        v, j = v / 100, state[..., :3] / 100
        return v, torch.einsum("kv,nvc->nkc", self.map, torch.cat([v, j], 1))

    # ---------------------------------------------------------------- poses
    def draw_pose(self, rng, clip=None):
        """A random pair of poses. Returns lists of R, pose, T, fingers for the two fighters and their body numbers."""
        c = clip if clip is not None else rng.integers(len(self.poses))
        q = self.poses[c]
        i = rng.integers(len(q["R"]))
        R, pose, T, F = (q[k][i].clone() for k in ("R", "pose", "T", "fingers"))
        who = torch.tensor([2 * c, 2 * c + 1], device=self.dev)
        mid = T.mean(0) * torch.tensor([1., 0, 1], device=self.dev)
        T = T - mid
        if rng.random() < .5:                                                     # other distance, small turns
            d = T[1] - T[0]
            d[1] = 0
            want = rng.uniform(.55, 1.3) - float(d.norm())
            T[1] += d / d.norm() * want
            for a in (0, 1):
                y = float(rng.normal(0, .35))
                Ry = torch.tensor([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]], device=self.dev,
                                  dtype=torch.float32)
                R[a] = Ry @ R[a]
        arm = self._arm_columns()
        for a in (0, 1):
            if rng.random() < .5:                                                 # arms of another moment
                p = self.poses[rng.integers(len(self.poses))]
                other = p["pose"][rng.integers(len(p["pose"])), rng.integers(2)]
                for side in (0, 1):
                    if rng.random() < .7:
                        pose[a, arm[side]] = other[arm[side]]
            pose[a, torch.cat(arm)] += torch.as_tensor(rng.normal(0, .08, sum(map(len, arm))), device=self.dev,
                                                       dtype=torch.float32)
        before = pose.clone()
        for a in (0, 1):
            if rng.random() < .55:
                side = int(rng.integers(2))
                goal = self._points(R, pose, T, F, who)[1 - a]
                spot = [P["nose"], P["l_ear"], P["r_ear"], P["l_shoulder"], P["r_shoulder"], P["l_wrist"], P["r_wrist"]]
                g = goal[spot[rng.choice(7, p=[.3, .2, .2, .08, .08, .07, .07])]]
                g = g + torch.as_tensor(rng.normal(0, .07, 3), device=self.dev, dtype=torch.float32)
                # half of the punches with the elbow anywhere from hanging to above (hooks, overhands)
                elbow = self._swing(self._points(R, pose, T, F, who)[a], side, g, rng.uniform(0, 160)) if rng.random() < .5 else None
                pose[a] = self._reach(R[a], pose[a], T[a], F[a], who[a], side, g, elbow)
            elif rng.random() < .25:                                              # guard with a raised elbow
                side = int(rng.integers(2))
                X = self._points(R, pose, T, F, who)[a]
                g = X[P["lr"[side] + "_fist"]]
                pose[a] = self._reach(R[a], pose[a], T[a], F[a], who[a], side, g, self._swing(X, side, g, rng.uniform(0, 120)))
        step = torch.as_tensor(rng.uniform(0, .15, (2, 1)), device=self.dev, dtype=torch.float32)
        return R, pose, T, F, who, pose + (before - pose) * step                   # last: where the arms were just before

    def _arm_columns(self):
        if not hasattr(self, "_arms"):
            z = torch.zeros(1, 130, device=self.dev) + .1
            par = self.body.parameters(z, torch.zeros(1, 54, device=self.dev), torch.zeros(1, 28, device=self.dev))
            J = self.body.points(par, torch.zeros(1, dtype=torch.long, device=self.dev), True)[1][0, :self.body.n_pose]
            size = J.norm(dim=-1)
            out = []
            for s in "lr":
                mine = size[:, [P[s + "_elbow"], P[s + "_wrist"], P[s + "_fist"]]].amax(1) > 1e-4
                rest = [i for n, i in P.items() if n not in (s + "_elbow", s + "_wrist", s + "_fist", s + "_shoulder")]
                out.append(self.body.pose_cols[mine & (size[:, rest].amax(1) < 1e-4)])
            self._arms = out
        return self._arms

    def _points(self, R, pose, T, F, who):
        X = self.body.points(self.body.parameters(pose, F, self.body.bone0[who]), who)
        return X @ R.mT + T[:, None]

    def _swing(self, X, side, goal, angle):
        """Where the elbow is when the fist is at the goal and the arm is turned about the line shoulder-fist.
        X (25,3) points of the fighter; angle 0: elbow hangs down, 90: points outward (hook), 150: above (overhand)."""
        s = "lr"[side]
        S, E, W, H = (X[P[f"{s}_{j}"]] for j in ("shoulder", "elbow", "wrist", "fist"))
        upper, lower = (E - S).norm(), (W - E).norm() + .9 * (H - W).norm()
        d = (goal - S).norm().clamp(max=.98 * (upper + lower))
        u = (goal - S) / (goal - S).norm()
        x = ((upper ** 2 - lower ** 2 + d ** 2) / (2 * d)).clamp(-upper, upper)
        down = torch.tensor([0., -1, 0], device=self.dev)
        down = down - (down @ u) * u
        down = down / down.norm().clamp_min(1e-3)
        out = S - X[[P["l_shoulder"], P["r_shoulder"]]].mean(0)
        out = out - (out @ u) * u - (out @ down) * down
        out = out / out.norm().clamp_min(1e-3)
        a = np.radians(angle)
        return S + x * u + (upper ** 2 - x ** 2).clamp_min(0).sqrt() * (np.cos(a) * down + np.sin(a) * out)

    def _reach(self, R, pose, T, F, who, side, goal, elbow=None, steps=8):
        """Damped least squares on the joints of one arm until the fist (and the elbow, if given) is at its goal."""
        col, ids = self._arm_columns()[side], [P["lr"[side] + "_fist"]] + ([] if elbow is None else [P["lr"[side] + "_elbow"]])
        idx = torch.stack([(self.body.pose_cols == c).nonzero()[0, 0] for c in col])
        g = (torch.stack([goal] + ([] if elbow is None else [elbow])) - T) @ R
        free = .8 if elbow is None else 1.6
        w = torch.tensor([.02] if elbow is None else [.02] * 3 + [.04] * 3, device=self.dev)
        p, p0 = pose.clone(), pose.clone()
        for _ in range(steps if elbow is None else 2 * steps):
            X, J = self.body.points(self.body.parameters(p[None], F[None], self.body.bone0[who][None]), who[None], True)
            r, J = (X[0, ids] - g).flatten(), J[0, idx][:, ids].flatten(1)
            H = J / w ** 2 @ J.T + torch.eye(len(col), device=self.dev) * (1 / free ** 2 + 2.)
            s = torch.linalg.solve(H, J @ (r / w ** 2) + (p[col] - p0[col]) / free ** 2)
            p[col] -= s.clamp(-.5, .5)
        return p

    # ---------------------------------------------------------------- one fighter's surface
    def outfit(self, rng):
        """Random look: colour per vertex and shapes of the clothes, fixed for one fighter."""
        c = lambda *a: torch.tensor(a, device=self.dev, dtype=torch.float32)
        vivid = lambda: c(*(np.array(cv2.cvtColor(np.uint8([[[rng.integers(180), rng.integers(90, 256),
                                                              rng.integers(60, 240)]]]), cv2.COLOR_HSV2BGR)[0, 0]) / 255.))
        grey = lambda lo, hi: c(*[rng.uniform(lo, hi)] * 3) + c(*rng.normal(0, .02, 3))
        cloth = lambda: vivid() if rng.random() < .6 else grey(.03, .2) if rng.random() < .5 else grey(.7, .95)
        tone = rng.uniform(0, 1)
        skin = (1 - tone) * c(.55, .66, .86) + tone * c(.13, .19, .32)
        skin = (skin * c(*rng.normal(1, .08, 3))).clamp(.03, .95)
        y, rest = self.rest[:, 1], self.rest
        col = skin.expand(N_VERTS, 3).clone()
        k = torch.as_tensor(rng.normal(0, 9, (6, 3)), device=self.dev, dtype=torch.float32)
        col *= (1 + .05 * torch.sin(rest @ k.T + 3 * k[:, 0]).sum(1, keepdim=True)).clamp(.7, 1.3)
        if rng.random() < .85:                                                    # hair
            line = rng.uniform(.035, .06)                                         # hair line above the forehead
            top = self.is_head & ((y > y.max() - line) | ((rest[:, 2] < rest[self.is_head, 2].median() - .01)
                                                          & (y > y.max() - .17)))
            col[top] = grey(.02, .15) if rng.random() < .8 else c(.3, .5, .65)
        puff = torch.zeros(N_VERTS, device=self.dev)
        hem, waist = rng.uniform(.48, .75), rng.uniform(1.02, 1.14)
        narrow = rest[:, 0].abs() < .32
        shorts = (y > hem) & (y < waist) & narrow & ~self.hand
        col[shorts] = cloth()
        puff[shorts] = rng.uniform(.005, .03) * ((waist - y[shorts]) / (waist - hem)).sqrt() + .006
        belt = shorts & (y > waist - rng.uniform(.04, .09))
        col[belt] = cloth()
        boots = self.is_leg & (y < rng.uniform(.18, .42))
        col[boots] = cloth()
        puff[boots] = .006
        glove = vivid() if rng.random() < .7 else grey(.02, .14) if rng.random() < .6 else grey(.7, .95)
        return dict(colour=col.clamp(.01, .98), puff=puff, glove=glove, cuff=glove if rng.random() < .35 else cloth(),
                    band=grey(.75, .97) if rng.random() < .6 else cloth(), band_len=rng.uniform(.0, .06),
                    cuff_len=rng.uniform(.04, .09), big=rng.uniform(.92, 1.15), gloss=rng.uniform(.1, .8))

    def _hand_parts(self, kp, side, look):
        """Glove, thumb, cuff and wristband of one hand from the wrist, knuckles and elbow."""
        w, i, l = (kp[k] for k in HANDS[side])
        elbow = kp[8 if side == "r" else 7]
        knuckles = (i + l) / 2
        ax = torch.nn.functional.normalize(knuckles - w, dim=0)
        ay = i - l
        ay = torch.nn.functional.normalize(ay - ax * (ay @ ax), dim=0)
        az = torch.linalg.cross(ax, ay)
        B, big = torch.stack([ax, ay, az]), look["big"]
        s = lambda *a: torch.tensor(a, device=self.dev) * big
        b = self.ball
        sgn = b.sign() * b.abs() ** .85                                            # a little boxier than an ellipsoid
        glove = (sgn * s(.088, .058, .062)) @ B + knuckles - ax * .012
        palm = -az if side == "r" else az
        thumb = ((b * s(.058, .024, .025)) @ B + knuckles - ax * .035 + ay * .052 * big + palm * .018)
        f = torch.nn.functional.normalize(elbow - w, dim=0)
        u = torch.nn.functional.normalize(torch.linalg.cross(f, ay), dim=0)
        F = torch.stack([f, torch.linalg.cross(u, f), u])
        t = self.tube
        ring = lambda x0, x1, r0, r1: ((torch.cat([x0 + t[:, :1] * (x1 - x0),
                                                   t[:, 1:] * (r0 + t[:, :1] * (r1 - r0))], 1)) @ F + w)
        parts = [(glove, self.ball_f, look["glove"]), (thumb, self.ball_f, look["glove"]),
                 (ring(-.045, look["cuff_len"], .046 * big, .043), self.tube_f, look["cuff"])]
        if look["band_len"] > .02:
            parts.append((ring(look["cuff_len"] - .005, look["cuff_len"] + look["band_len"], .041, .043), self.tube_f,
                          look["band"]))
        return parts

    def surface(self, R, pose, T, F, who, look):
        """One fighter -> vertices, faces, colours, gloss, part (0 body, 1 right glove, 2 left glove), keypoints (70)."""
        par = self.body.parameters(pose[None], F[None], self.body.bone0[who][None])
        v, kp = self.vertices(par, self.body.shapes[int(who)].float().to(self.dev)[None])
        v, kp = v[0], kp[0, :70]
        n = torch.zeros_like(v)
        t = v[self.faces]
        fn = torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n = torch.nn.functional.normalize(n.index_add(0, self.faces.reshape(-1), fn.repeat_interleave(3, 0)), dim=1)
        v = v + n * look["puff"][:, None]
        size = self.sizes[int(who)]
        turn = lambda a: (a * size) @ R.T + T
        kp = turn(kp)
        V, Fa, C, G, part = [turn(v)], [self.body_f], [look["colour"]], [torch.full((len(v),), .15, device=self.dev)], \
            [torch.zeros(len(v), device=self.dev, dtype=torch.long)]
        off = len(v)
        for k, side in enumerate("rl"):
            for j, (pv, pf, col) in enumerate(self._hand_parts(kp, side, look)):
                V.append(pv), Fa.append(pf + off), C.append(col.expand(len(pv), 3))
                G.append(torch.full((len(pv),), look["gloss"], device=self.dev))
                part.append(torch.full((len(pv),), k + 1 if j < 2 else 0, device=self.dev, dtype=torch.long))
                off += len(pv)
        return torch.cat(V), torch.cat(Fa), torch.cat(C), torch.cat(G), torch.cat(part), kp

    # ---------------------------------------------------------------- picture
    def paint(self, moments, f, Rc, C, centre, background, light, keep=0):
        """moments: list of [fighter surfaces] over the exposure; averages them. Returns picture and owner maps."""
        w, h = SIZE
        total = torch.zeros(h * w, 3, device=self.dev)
        info = None
        for m, people in enumerate(moments):
            V = torch.cat([s[0] for s in people])
            off = np.cumsum([0] + [len(s[0]) for s in people])
            faces = torch.cat([s[1] + int(o) for s, o in zip(people, off)])
            cam = (V - C) @ Rc.T
            uv = centre + f * cam[:, :2] / cam[:, 2:]
            hit, face, bary = raster(uv, cam[:, 2], faces, SIZE)
            tri = faces[face]
            mix = lambda a: (a[tri] * bary[..., None]).sum(1)
            t = V[faces]
            fn = torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            n = torch.zeros_like(V).index_add(0, faces.reshape(-1), fn.repeat_interleave(3, 0))
            n = torch.nn.functional.normalize(mix(n), dim=1)
            view = torch.nn.functional.normalize(C - mix(V), dim=1)
            n = n * (n * view).sum(1, keepdim=True).sign()
            colour, gloss = mix(torch.cat([s[2] for s in people])), (torch.cat([s[3] for s in people])[tri] * bary).sum(1)
            shade, shine = light["ambient"] * (.8 + .2 * n[:, 1:2]), 0
            for d, a in light["lamps"]:
                shade = shade + a * torch.relu(n @ d)[:, None]
                shine = shine + a * torch.relu((n * torch.nn.functional.normalize(view + d, dim=1)).sum(1)) ** 28 * gloss
            picture = background.clone()
            picture[hit] = (colour * shade + shine[:, None]).clamp(0, 1)
            total += picture
            if m == keep:
                owner = torch.zeros(h * w, dtype=torch.long, device=self.dev)
                fighter = torch.bucketize(tri[:, 0], torch.as_tensor(off[1:], device=self.dev), right=True)
                owner[hit] = 1 + 3 * fighter + torch.cat([s[4] for s in people])[tri[:, 0]]
                info = owner, V, uv, cam[:, 2], off
        return total / len(moments), info

    def scene(self, rng, clip=None):
        """A random picture (H,W,3) uint8 BGR and labels per fighter: uv (25,2), depth (25), seen (25), glove_seen (2),
        box, plus the parameters of the scene."""
        if not hasattr(self, "_last") or rng.random() < .5:                       # each pose is seen from about two sides
            self._last = self.draw_pose(rng, clip)
        R, pose, T, F, who, before = self._last
        looks = [self.outfit(rng) for _ in range(2)]
        yaw, pitch = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(0, 20))
        fwd = np.array([np.sin(yaw) * np.cos(pitch), -np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        roll = rng.normal(0, .02)
        down = np.cross(fwd, right)
        Rc = np.stack([right * np.cos(roll) + down * np.sin(roll), down * np.cos(roll) - right * np.sin(roll), fwd])
        dist = rng.uniform(7, 40)
        look_at = np.array([rng.normal(0, .3), rng.uniform(.75, 1.05), rng.normal(0, .3)])
        C = look_at - fwd * dist
        f = rng.uniform(430, 1000) / 1.8 * dist
        light = dict(ambient=rng.uniform(.25, .6), lamps=[])
        for _ in range(rng.integers(1, 4)):
            d = np.array([rng.normal(), rng.uniform(.4, 2.5), rng.normal()])
            light["lamps"].append((self._t(d / np.linalg.norm(d)), rng.uniform(.25, .8)))
        steps = 7 if rng.random() < .6 else 1
        moments = []
        for u in np.linspace(0, 1, steps):
            p = pose + (before - pose) * float(u)
            moments.append([self.surface(R[a], p[a], T[a], F[a], int(who[a]), looks[a]) for a in (0, 1)])
        keep = steps // 2
        bg = self.background(rng)
        picture, info = self.paint(moments, f, self._t(Rc), self._t(C), self._t([960., 540.]), bg, light, keep)
        labels = self.labels(moments[keep], info, f, Rc, C)
        return self.film(picture, rng), labels

    def _t(self, a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

    def background(self, rng):
        p = self.plates[rng.integers(len(self.plates))]
        z = rng.uniform(1, 2)
        w, h = int(SIZE[0] / z), int(SIZE[1] / z)
        x, y = rng.integers(SIZE[0] - w + 1), rng.integers(SIZE[1] - h + 1)
        p = cv2.resize(p[y:y + h, x:x + w], SIZE)
        if rng.random() < .5:
            p = p[:, ::-1]
        p = p.astype(np.float32) / 255 * rng.uniform(.6, 1.2) * rng.uniform(.85, 1.15, 3)
        return self._t(p.clip(0, 1)).reshape(-1, 3)

    def labels(self, people, info, f, Rc, C):
        owner, V, uv, z, off = info
        w, h = SIZE
        out = []
        for a, s in enumerate(people):
            kp = s[5].cpu().numpy()
            from core.body import pick
            X = pick(kp)
            cam = (X - C) @ Rc.T
            q = 960 * np.array([1, 0]) + 540 * np.array([0, 1]) + f * cam[:, :2] / cam[:, 2:]
            ij = np.round(q).astype(int)
            inside = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
            o = owner[torch.as_tensor(np.where(inside, ij[:, 1] * w + ij[:, 0], 0), device=self.dev)].cpu().numpy()
            seen = inside & ((o - 1) // 3 == a) & (o > 0)
            glove = []
            for k in (1, 2):                                                     # visible share of the glove's outline
                me = slice(int(off[a]), int(off[a + 1]))
                gv = uv[me][s[4] == k]
                n = max(1, int(((owner == 1 + 3 * a + k)).sum()))
                area = float(gv[:, 0].max() - gv[:, 0].min()) * float(gv[:, 1].max() - gv[:, 1].min()) * .7
                glove.append(min(1., n / area))
            seen[P["r_fist"]], seen[P["l_fist"]] = glove[0] > .25, glove[1] > .25
            uva = uv[int(off[a]):int(off[a + 1])]
            box = np.r_[uva.amin(0).cpu(), uva.amax(0).cpu()]
            out.append(dict(X=X, kp=kp, uv=q, depth=cam[:, 2] - cam[[9, 10], 2].mean(), seen=seen, glove=glove,
                            box=np.clip(box, 0, [w - 1, h - 1, w - 1, h - 1])))
        return dict(people=out, f=f, R=Rc, C=C)

    def film(self, picture, rng):
        """Blur, noise, contrast and compression of old and new video."""
        w, h = SIZE
        p = picture.reshape(h, w, 3).permute(2, 0, 1)[None]
        scale = torch.nn.functional.interpolate
        k = rng.uniform(1.2, 3.2) if rng.random() < .6 else 1.15                 # low resolution source
        p = scale(scale(p, size=(int(h / k), int(w / k)), mode="bilinear", antialias=True), size=(h, w), mode="bicubic")
        if rng.random() < .25:
            grey = (p * self._t([.114, .587, .299])[:, None, None]).sum(1, keepdim=True)
            p = p + (grey - p) * rng.uniform(.3, 1)
        p = p.clamp(0, 1) ** rng.uniform(.75, 1.35) * self._t(rng.uniform(.85, 1.1, 3))[:, None, None]
        noise = torch.randn(1, 1, h // 2, w // 2, device=self.dev) * rng.uniform(1, 9) / 255
        p = p + scale(noise, size=(h, w), mode="bilinear")
        p = (p[0].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()
        q = int(rng.integers(35, 95))
        return cv2.imdecode(cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)

    @property
    def sizes(self):
        return torch.cat([p["size"] for p in self.poses])
