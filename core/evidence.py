"""From pictures to evidence for the fit: runs core.detect on every picture and follows each limb through time.

    maps = look(shot, uv, net, backbone)      probability maps of both fighters' points, around the rough points uv
    found = follow(shot, maps, ref, mpp)      the evidence for the fit
    report = check(shot, maps, uv, mpp, ...)  does the fitted body agree with the picture? limb by limb, picture by picture

Every glove is seen twice: as the own glove in the fighter's cut-out and as the opponent's glove in the other cut-out.
"""
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from core.body import P, ROOT
from core.detect import GRID, HALVES, HINTS, MIDDLES, SIDE, at, cut, frame, from_cut, peaks, to_cut

OTHER = {P["r_fist"]: 25, P["l_fist"]: 26}                      # channel of this glove in the opponent's cut-out
CHECKED = [f"{s}_{j}" for j in ("fist", "elbow", "upper", "fore", "knee", "ankle") for s in "rl"]
ARM = ("fist", "elbow", "upper", "fore")                        # glove, elbow, middle of the upper arm, of the forearm
TOP = 4                                                         # peaks kept per map


def look(shot, uv, net, backbone, batch=8, reduce=None):
    """uv (A,T,25,2): rough points in pixels (from SAM or an earlier fit)."""
    T, A, n = len(shot.frames), len(uv), net.out[1].out_channels
    todo = {int(f): i for i, f in enumerate(shot.frames)}
    pictures = getattr(shot, "pictures", None)
    video = None if pictures else cv2.VideoCapture(str(ROOT / "out" / shot.clip / "video.mp4"))
    if video:
        video.set(cv2.CAP_PROP_POS_FRAMES, int(shot.frames[0]))
    C, S = np.zeros((A, T, 2)), np.zeros((A, T))
    place, share = np.zeros((A, T, n, TOP, 2)), np.zeros((A, T, n, TOP))
    seen, depth = np.zeros((A, T, n)), np.zeros((A, T, n, TOP))
    keep = np.zeros((A, T, n, GRID // 2, GRID // 2), np.float16)            # coarse maps, to score any place later
    wait = []

    def flush():
        im = torch.as_tensor(np.stack([w[2] for w in wait])).cuda().permute(0, 3, 1, 2).float() / 255
        f = torch.einsum("bchw,cd->bdhw", backbone(im) - reduce["mean"].cuda()[:, None, None], reduce["comp"].cuda())
        hints = [torch.as_tensor(np.stack([w[k] for w in wait]), dtype=torch.float32).cuda() for k in (3, 4)]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            lp, sv, dp = net(im, f, *hints)
        lp = lp.float()
        q, p = peaks(lp.flatten(0, 1), TOP)
        q, p = q.view(len(wait), n, TOP, 2), p.view(len(wait), n, TOP)
        v = at(sv.float(), q[:, :, 0]).sigmoid()
        d = torch.stack([at(dp.float(), q[:, :, k]) for k in range(TOP)], -1)
        m = torch.nn.functional.avg_pool2d(lp.exp(), 2) * 4
        for i, w in enumerate(wait):
            a, t = w[:2]
            place[a, t] = from_cut(q[i].cpu().numpy(), C[a, t], S[a, t])
            share[a, t], seen[a, t] = p[i].cpu().numpy(), v[i].cpu().numpy()
            depth[a, t], keep[a, t] = d[i].cpu().numpy(), m[i].half().cpu().numpy()
        wait.clear()

    f = int(shot.frames[0]) - 1
    for t in range(T):
        if pictures and pictures[t] is None:                                       # no picture here: nothing seen
            C[:, t], S[:, t] = zip(*(frame(uv[a, t]) for a in range(A)))
            if t == T - 1 and wait:
                flush()
            continue
        if pictures:
            im = cv2.imdecode(pictures[t]["image"], 1)
        else:
            while f < shot.frames[t]:
                _, im = video.read()
                f += 1
        for a in range(A):
            C[a, t], S[a, t] = frame(uv[a, t])
            hints = [to_cut(uv[b, t][HINTS], C[a, t], S[a, t]) for b in (a, 1 - a)]
            wait.append((a, t, cut(im, C[a, t], S[a, t]), *hints))
        if len(wait) >= batch or t == T - 1:
            flush()
    return SimpleNamespace(centre=C, side=S, place=place, share=share, seen=seen, depth=depth, maps=keep)


class Cover:
    """The skin of both fighters in the picture: what lies in front of a place? Something that is clearly visible cannot be
    behind the other fighter's body."""

    def __init__(self, V, view, mpp, device="cpu", every=3):
        """V: per fighter (T,V,3) vertices in ring metres (every third one is enough)."""
        self.view, self.mpp, self.device = view, mpp, device
        C = torch.as_tensor(view.C, dtype=torch.float32, device=device)
        R = torch.as_tensor(view.R, dtype=torch.float32, device=device)
        self.uv, self.z = [], []
        for v in V:
            v = v[:, ::every]
            self.uv.append(torch.as_tensor(view.project(v), dtype=torch.float32, device=device))
            self.z.append(((torch.as_tensor(v, dtype=torch.float32, device=device) - C) @ R.mT)[..., 2])

    def front(self, a, uv, radius=.03):
        """Depth of the skin of fighter a nearest to the camera within 3 cm of the places uv (T,n,2); inf: nothing there."""
        q = torch.as_tensor(uv, dtype=torch.float32, device=self.device)
        r = torch.as_tensor(radius / self.mpp[a], dtype=torch.float32, device=self.device)[:, None, None]
        out = [torch.where(torch.cdist(q[i:i + 64], self.uv[a][i:i + 64]) < r[i:i + 64], self.z[a][i:i + 64, None], torch.inf)
               .amin(-1) for i in range(0, len(q), 64)]
        return torch.cat(out).cpu().numpy()

    def depth(self, X):
        """Distance along the viewing direction of ring points (T,n,3)."""
        return np.einsum("tk,tnk->tn", self.view.R[:, 2], X - self.view.C)


def in_picture(shot, uv):
    w, h = shot.view.size
    return ((uv > 0) & (uv < (w, h))).all(-1)


def mass(maps, a, channel, uv, radius):
    """Probability within `radius` (T) pixels of uv (T,...,2) in the map `channel` of fighter a's cut-out."""
    T = len(uv)
    q = to_cut(uv.reshape(T, -1, 2), maps.centre[a][:, None], maps.side[a][:, None, None])
    r = (np.asarray(radius) / maps.side[a] * SIDE)[:, None, None, None]
    g = (np.arange(GRID // 2) + .5) * SIDE / (GRID // 2)
    d2 = (g[None, None, None, :] - q[..., :1, None]) ** 2 + (g[None, None, :, None] - q[..., 1:, None]) ** 2
    w = np.exp(-.5 * d2 / (r / 1.5) ** 2)
    return np.einsum("tnij,tij->tn", w, maps.maps[a][:, channel].astype(np.float32)).reshape(uv.shape[:-1])


def glove_score(maps, a, fist, uv, mpp, radius=.09):
    """How well the two cut-outs support a glove of fighter a at uv: mean probability within 9 cm, and own/other."""
    own = mass(maps, a, fist, uv, radius / mpp[a])
    other = mass(maps, 1 - a, OTHER[fist], uv, radius / mpp[1 - a])
    return np.stack([own, other], -1)


# ------------------------------------------------------------------------------------------------ limbs through time
SET = dict(none=3.0, floor=.02, fast=14.0, fast_cap=6.0, same=5.0, touch=5.0, behind=3.0, near=.8, near_cap=1.5, reach=.72, wrist=.13, elbow=.33, upper=.36,
           other_view=.35)


def _paths(U, pos, mpp, dt, S=SET, owner=None):
    """Best paths of several hands (or wrists ...) at once. U: per hand a cost array (T,n), last state = not visible;
    pos: per hand (T,n-1,2). One thing in the picture cannot be two of them: near places cost extra. Exact over all
    combinations (owner: fighter of each hand; gloves of two fighters may touch, so that costs `touch`): n^hands states, but the cost of moving is a sum over the hands, so each hand is minimised in turn."""
    H, (T, n) = len(U), U[0].shape
    same = {}
    for h in range(H):
        for g in range(h):
            gap = np.linalg.norm(pos[g][:, :, None] - pos[h][:, None], axis=-1) * mpp[:, None, None]
            c = np.zeros((T, n, n))
            c[:, :-1, :-1] = S["same" if owner is None or owner[g] == owner[h] else "touch"] * np.exp(-.5 * (gap / .06) ** 2)
            same[g, h] = c

    def shaped(v, *axes):
        shape = [1] * H
        for a, k in zip(axes, v.shape):
            shape[a] = k
        return v.reshape(shape)

    def here(t):
        return sum(shaped(U[h][t], h) for h in range(H)) + sum(shaped(c[t], *k) for k, c in same.items())

    def move(h, t):
        d = np.linalg.norm(pos[h][t][None] - pos[h][t - 1][:, None], axis=-1) * mpp[t] / dt[t - 1] / S["fast"]
        m = np.zeros((n, n))
        m[:-1, :-1] = S["fast_cap"] * d ** 2 / (S["fast_cap"] / 4 + d ** 2)
        m[-1, :-1] = m[:-1, -1] = .7
        return m

    cost, back = here(0), []
    for t in range(1, T):
        steps = []
        for h in range(H):                                                          # old state of hand h -> new state
            total = np.moveaxis(cost, h, -1)[..., None] + move(h, t)
            k = total.argmin(-2)
            cost = np.moveaxis(np.take_along_axis(total, k[..., None, :], -2)[..., 0, :], -1, h)
            steps.append(np.moveaxis(k, -1, h))
        back.append(steps)
        cost = cost + here(t)
    state = list(np.unravel_index(cost.argmin(), cost.shape))
    out = np.zeros((H, T), int)
    out[:, -1] = state
    for t in range(T - 1, 0, -1):
        for h in reversed(range(H)):
            state[h] = back[t - 1][h][tuple(state)]
        out[:, t - 1] = state
    return out


def follow(shot, maps, ref, mpp, avoid=(), cover=None, near=None, S=SET):
    """ref (A,T,25,2): where the present 3D body puts the points; mpp (A,T) metres per pixel.
    avoid: [(fighter, joint, t0, t1, uv (n,2))] places that a previous try used there and that failed the check.
    cover: the bodies as they are now; near (A,T,25): depth of the points nearest to the camera that the arm can reach.
    -> per fighter {uv, w, z, trust}: (T,25,..) evidence for the fit (z = depth behind the pelvis, m), chosen states
    (-1: not visible, or its place belongs to another hand). The gloves of both fighters are given out together."""
    dt, A, T = np.diff(shot.time), len(ref), len(ref[0])
    rows, middles = np.arange(T), maps.maps.shape[2] > 27
    out = []
    for a in range(A):
        uv, w = maps.place[a, :, :25, 0].copy(), maps.share[a, :, :25, 0] * (.3 + .7 * maps.seen[a, :, :25])
        w[maps.share[a, :, :25, 0] < .25] = 0
        w[~in_picture(shot, ref[a]) | ~in_picture(shot, uv)] = 0                  # below the edge there is nothing to see
        out.append(dict(uv=uv, w=w, z=maps.depth[a, :, :25, 0].copy(), states={}))

    def finish(u, q, a, joint):
        """Common costs: far from the present body, on a place that failed before."""
        d = np.linalg.norm(q - ref[a][:, P[joint]][:, None], axis=-1) * mpp[a][:, None]
        if cover is not None:                                 # seen on the other's body, but the arm is too short to be in front
            short = near[a][:, P[joint]][:, None] - cover.front(1 - a, q)
            u = u + S["behind"] * maps.seen[a, :, P[joint]][:, None] * np.clip(short / .15, 0, 1)
        u = u + np.minimum((d / .35) ** 2, S["near_cap"]) * S["near"]
        for b, name, t0, t1, bad in avoid:
            if b == a and name == joint:
                t = slice(t0, t1 + 1)
                u[t] += 8 * (np.linalg.norm(q[t] - bad[:, None], axis=-1) * mpp[a][t, None] < .10)
        return np.c_[u, np.full(T, S["none"])]

    def keep(a, joint, k, q, p, e):
        """Writes the chosen places into the evidence."""
        on, k0, i = k < q.shape[1], np.minimum(k, q.shape[1] - 1), P[joint]
        out[a]["uv"][:, i], out[a]["z"][:, i] = q[rows, k0], e[rows, k0]
        out[a]["w"][:, i] = np.where(on, p[rows, k0], 0)
        out[a]["states"][joint] = np.where(on, k, -1)

    # gloves: all hands of both fighters together
    hands, U, pos, more = [(a, s) for a in range(A) for s in "rl"], [], [], []
    for a, s in hands:
        k, m = P[s + "_fist"], mpp[a]
        q = np.concatenate([maps.place[a, :, k], maps.place[1 - a, :, OTHER[k], :2]], 1)
        e = np.concatenate([maps.depth[a, :, k], maps.depth[1 - a, :, OTHER[k], :2]], 1)
        g = glove_score(maps, a, k, q, mpp)
        inside = (np.abs(to_cut(q, maps.centre[1 - a][:, None], maps.side[1 - a][:, None, None]) - SIDE / 2) < SIDE / 2 - 8).all(-1)
        b = S["other_view"] * inside
        p = (1 - b) * g[..., 0] + b * g[..., 1]
        for x in range(q.shape[1]):                                              # the same place twice
            for y in range(x):
                p[np.linalg.norm(q[:, x] - q[:, y], axis=-1) * m < .05, x] = 0
        far = np.linalg.norm(q - ref[a][:, P[s + "_shoulder"]][:, None], axis=-1) * m[:, None]
        u = 8 * np.maximum(far - S["reach"], 0) / .1 - np.log(np.clip(p, 0, 1) + S["floor"])
        U.append(finish(u, q, a, s + "_fist")), pos.append(q), more.append((p, e))
    for (a, s), k, q, (p, e) in zip(hands, _paths(U, pos, mpp.mean(0), dt, S, [a for a, _ in hands]), pos, more):
        keep(a, s + "_fist", k, q, p, e)

    # wrists, then elbows: fit to the glove, and the middles of upper arm and forearm must lie on such pixels
    for a in range(A):
        m, one = mpp[a], out[a]
        there = lambda joint: (one["uv"][:, P[joint]], one["states"][joint] >= 0)
        for joint, link, limit in (("wrist", "fist", S["wrist"]), ("elbow", "wrist", S["elbow"])):
            U, pos, more = [], [], []
            for s in "rl":
                k, (c, on) = P[f"{s}_{joint}"], there(f"{s}_{link}")
                q, p, e = maps.place[a, :, k], maps.share[a, :, k], maps.depth[a, :, k]
                if joint == "elbow" and middles:
                    i = P[s + "_shoulder"]
                    S0 = np.where((maps.share[a, :, i, 0] > .5)[:, None], maps.place[a, :, i, 0], ref[a][:, i])
                    q, e = [q], [e]
                    for part, end, z in (("upper", S0, maps.depth[a, :, i, 0]), ("fore", c, one["z"][:, P[f"{s}_{link}"]])):
                        n = MIDDLES[f"{s}_{part}"]                               # the elbow is as far behind the middle again
                        q.append(2 * maps.place[a, :, n, :2] - end[:, None]), e.append(2 * maps.depth[a, :, n, :2] - z[:, None])
                    q, e = np.concatenate(q, 1), np.concatenate(e, 1)
                    pe = mass(maps, a, k, q, .09 / m)
                    pu = mass(maps, a, MIDDLES[s + "_upper"], (q + S0[:, None]) / 2, .09 / m)
                    pf = mass(maps, a, MIDDLES[s + "_fore"], (q + c[:, None]) / 2, .09 / m)
                    pf = np.where(on[:, None], pf, pe)
                    p = np.clip((pe * pu * pf), 1e-9, 1) ** (1 / 3)
                    u = 8 * np.maximum(np.linalg.norm(q - S0[:, None], axis=-1) * m[:, None] - S["upper"], 0) / .1
                else:
                    u = 0
                far = np.linalg.norm(q - c[:, None], axis=-1) * m[:, None]
                u = u + np.where(on[:, None], 3 * np.maximum(far - limit, 0) / .05, 0) - np.log(np.clip(p, 0, 1) + S["floor"])
                U.append(finish(u, q, a, f"{s}_{joint}")), pos.append(q), more.append((p, e))
            for s, k, q, (p, e) in zip("rl", _paths(U, pos, m, dt, S), pos, more):
                keep(a, f"{s}_{joint}", k, q, p, e)
        sam = shot.people[a]["seen"]["sam"][0]
        d = np.linalg.norm(sam - one["uv"], axis=-1) * m[:, None]
        one["trust"] = 1 - one["w"] * (1 - 1 / (1 + (d / .12) ** 2) ** 2)        # does the network's own body agree?
    return out


# ------------------------------------------------------------------------------------------------ the check
def channel(name):
    return MIDDLES.get(name, P.get(name))


def spot(uv, name):
    """Place of a point or of the middle of an arm part, from the 25 points (...,25,n)."""
    return uv[..., HALVES[name], :].mean(-2) if name in HALVES else uv[..., P[name], :]


def support(maps, a, name, uv, mpp):
    """How well the picture supports `name` of fighter a at uv (T,2) or (T,n,2). Gloves are seen in both cut-outs."""
    if name.endswith("fist"):
        g = glove_score(maps, a, P[name], uv, mpp)
        return np.maximum(g[..., 0], .8 * g[..., 1])
    return mass(maps, a, channel(name), uv, .09 / mpp[a])


def too_fast(shot, X, turn=30.0, speed=16.0):
    """X (A,T,25,3) metres -> per fighter and side: pictures where the elbow opens or closes faster than `turn` rad/s or
    the glove flies faster than `speed` m/s against the body: nobody can do that."""
    dt, out = np.diff(shot.time), []
    for x in X:
        one = {}
        for s in "rl":
            S, E, W, H = (x[:, P[f"{s}_{j}"]] for j in ("shoulder", "elbow", "wrist", "fist"))
            u, v = S - E, W - E
            bend = np.arccos(np.clip((u * v).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1), -1, 1))
            fast = (np.abs(np.diff(bend)) / dt > turn) | (np.linalg.norm(np.diff(H - S, axis=0), axis=-1) / dt > speed)
            one[s] = np.r_[fast, False] | np.r_[False, fast]
        out.append(one)
    return out


def check(shot, maps, uv, mpp, found, X, cover=None, good=.25, strong=.45, apart=.12, deep=.18):
    """uv (A,T,25,2), X (A,T,25,3): the fitted body in the picture and in metres; found: from `follow`.
    For every point of CHECKED: `fits` probability that this point of this fighter is there, `best` the strongest place more
    than `apart` metres away, and a verdict per picture:
    0 agrees, 1 not visible or its place belongs to another hand (carried by motion and body),
    2 CONFLICT: the picture shows it somewhere else, or it is seen although the other's body would hide it, 3 unclear: visible, but nothing clear at the fitted place, or moving
    faster than a human can. `r_arm`, `l_arm`: the whole arm, the worst of its parts."""
    out, fast = [], too_fast(shot, X)
    for a in range(len(uv)):
        one = {}
        for name in CHECKED:
            k = channel(name)
            if k >= maps.maps.shape[2]:                                              # older weights without arm middles
                continue
            here_uv = spot(uv[a], name)
            here = support(maps, a, name, here_uv, mpp)
            q = maps.place[a, :, k]
            if k in OTHER:
                q = np.concatenate([q, maps.place[1 - a, :, OTHER[k], :2]], 1)
            sc = support(maps, a, name, q, mpp)
            far = np.linalg.norm(q - here_uv[:, None], axis=-1) * mpp[a][:, None]
            sc = np.where(far > apart, sc, 0)
            best, inside = sc.max(1), in_picture(shot, here_uv)
            visible = np.where(inside, maps.seen[a, :, k], 0)
            v = np.where(here >= good, 0, np.where(visible < .4, 1, 3))
            v = np.where((best > strong) & (best > 2 * here) & (inside | name.endswith("fist")), 2, v)
            if cover is not None and (name in P or name in HALVES) and name[2:] in ARM:      # visible, yet behind the other
                behind = cover.depth(spot(X[a], name)[:, None]) - cover.front(1 - a, here_uv[:, None])
                v = np.where((v == 0) & (behind[:, 0] > deep) & (visible > .6), 2, v)
            if name.endswith("fist"):
                v = np.where((v == 0) & (found[a]["states"][name] < 0), 1, v)          # that glove is another hand's
            one[name] = dict(fits=here, best=best, place=q[np.arange(len(q)), sc.argmax(1)], seen=visible, verdict=v)
        for s in "rl":
            parts = np.stack([one[f"{s}_{j}"]["verdict"] for j in ARM if f"{s}_{j}" in one])
            v = np.where((parts == 2).any(0), 2, np.where((parts == 3).any(0) | fast[a][s], 3, parts.max(0)))
            one[s + "_arm"] = dict(verdict=v)
        out.append(one)
    return out


def intervals(bad, join=4, least=1):
    """Runs of True, joined over short breaks: [(first, last)]."""
    i = np.nonzero(bad)[0]
    if not len(i):
        return []
    cut_ = np.nonzero(np.diff(i) > join)[0]
    return [(int(x), int(y)) for x, y in zip(i[np.r_[0, cut_ + 1]], i[np.r_[cut_, len(i) - 1]]) if y - x + 1 >= least]
