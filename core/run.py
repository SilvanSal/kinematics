"""One clip from pictures to 3D:   python -m core.fit <clip>   (this module is called by core.fit)

1. rough fit with the network's own points      2. look for gloves and body points around it (core.detect)
3. follow every limb, fit again                 4. check every glove against the picture; where it does not fit, try other
explanations over the whole stretch and keep the one that explains picture, body and motion best; flag the rest
"""
import contextlib
import io
import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d

from core import evidence as ev
from core.body import P
from core.detect import WEIGHTS, Backbone, load_net
from core.fit import ShotFit

NEAR = 10       # pictures: so far from the last sight of a fighter his place is still known well enough to look for him
ARMS = {f"{s}_{j}": [P[f"{s}_{k}"] for k in ("elbow", "wrist", "fist")] for s in "rl" for j in ev.ARM}


def load_eyes(path=WEIGHTS):
    net, reduce, _ = load_net(path)
    return SimpleNamespace(net=net, backbone=Backbone(), reduce=reduce)


class Pipeline:
    def __init__(self, shot, model, eyes=None, maps=None, log=print, **settings):
        self.shot, self.model, self.eyes, self.maps, self.log = shot, model, eyes, maps, log
        self.settings, self.seconds = settings, {}
        view = shot.view
        z = np.stack([np.einsum("tj,tj->t", view.R[:, 2], p["T0"] + p["R0"] @ np.array([0, 1., 0]) - view.C) for p in shot.people])
        self.mpp = z / view.f

    def _clock(self, name, start):
        self.seconds[name] = round(self.seconds.get(name, 0) + time.time() - start, 1)

    def picture(self, fit):
        """The fitted points in the picture (A,T,K,2)."""
        X = fit.points(fit.x, fit.s).view(fit.T, fit.A, -1, 3).cpu().numpy()
        return fit.view().project(X).transpose(1, 0, 2, 3)

    def run(self):
        start = time.time()
        self.fit = fit = ShotFit(self.shot, self.model, **self.settings)
        fit.run(tol=5e-3)
        self._clock("rough fit", start)
        self.first = self.picture(fit)
        self.present = np.stack([maximum_filter1d(p["valid"] > 0, 2 * NEAR + 1) for p in self.shot.people])
        if self.maps is None:
            start = time.time()
            self.maps = ev.look(self.shot, self.first, self.eyes.net, self.eyes.backbone, reduce=self.eyes.reduce)
            self._clock("looking", start)
        for a, here in enumerate(self.present):                       # nobody to see: neither in the own nor the other cut-out
            for m, k in ((a, slice(0, 25)), (1 - a, slice(25, 27))):
                for v in (self.maps.share, self.maps.seen, self.maps.maps):
                    v[m, ~here, k] = 0
        start = time.time()
        self.avoid = []
        self.use(self.follow(self.first))
        fit.run()
        self._clock("fit", start)
        start = time.time()
        self.report = self.judge()
        self.count0 = self.count()
        self.repair()
        self._clock("check and repair", start)
        return self

    def use(self, found, firm=()):
        """Evidence into the fit. firm: stretches (fighter, joint, t0, t1, ...) where the picture of that arm is taken
        at its word: strong evidence, and the network's own arm is ignored."""
        self.found, self.firm = found, list(firm)
        for a, p in enumerate(self.shot.people):
            w, trust = found[a]["w"].copy(), found[a]["trust"].copy()
            w = w / (w + .15)
            strong = np.ones_like(w)
            for b, joint, t0, t1, *_ in firm:
                if b == a:
                    limb = ARMS[joint]
                    strong[t0:t1 + 1, limb] = 6
                    trust[t0:t1 + 1, limb] = np.minimum(trust[t0:t1 + 1, limb], .02)
            p["seen"] = {**p["seen"], "net": (found[a]["uv"], w * strong)}
            self.trust = trust if a == 0 else np.stack([self.trust, trust])
        self.fit.seen = [p["seen"] for p in self.shot.people]
        self.fit.set_trust(self.trust)
        cover, _ = self.cover()
        sure = np.stack([f["w"] / (f["w"] + .15) * np.clip((self.maps.seen[a, :, :25] - .5) / .3, 0, 1)
                         for a, f in enumerate(found)])
        rest = [i for n, i in P.items() if n[2:] not in ("elbow", "wrist", "fist")]
        sure[:, :, rest] = 0
        self.fit.set_front(np.stack([cover.front(1 - a, f["uv"]) for a, f in enumerate(found)]), sure)
        self.fit.set_depth([f["z"] for f in found], [f["w"] / (f["w"] + .15) for f in found])

    def points(self):
        fit = self.fit
        return fit.points(fit.x, fit.s).view(fit.T, fit.A, -1, 3).transpose(0, 1).cpu().numpy()

    def cover(self):
        """The bodies as they are now, and how near to the camera each arm point could be: shoulder minus arm length."""
        cover = ev.Cover(self.fit.skin(), self.fit.view(), self.mpp, self.fit.device)
        X, near = self.points(), np.zeros((self.fit.A, self.fit.T, len(P)))
        for a in range(self.fit.A):
            z = cover.depth(X[a])
            for s in "rl":
                for j, reach in (("elbow", .31), ("wrist", .56), ("fist", .66)):
                    near[a][:, P[f"{s}_{j}"]] = z[:, P[s + "_shoulder"]] - reach
        return cover, near

    def follow(self, uv):
        cover, near = self.cover()
        return ev.follow(self.shot, self.maps, uv, self.mpp, self.avoid, cover, near)

    def judge(self):
        return ev.check(self.shot, self.maps, self.picture(self.fit), self.mpp, self.found, self.points(), self.cover()[0])

    def count(self):
        """Pictures per verdict (agrees, not visible, conflict, unclear) per fighter and joint."""
        return [{j: np.bincount(q["verdict"], minlength=4).tolist() for j, q in r.items()} for r in self.report]

    # ------------------------------------------------------------------------------------------------ other explanations
    def value(self, uv, a, joint, t0, t1):
        """How badly a fit explains the pictures of a limb over a stretch (-log probability of its joints there)."""
        total = 0
        for name, q in self.report[a].items():
            if name in ARMS and name[0] == joint[0]:
                g = ev.support(self.maps, a, name, ev.spot(uv[a], name), self.mpp)[t0:t1 + 1]
                total += float((q["seen"][t0:t1 + 1] * -np.log(g + .03)).sum())
        return total

    def repair(self, rounds=3):
        """Wherever the check finds a conflict, two explanations are tried: the path followed in the picture is right and
        the body must obey it, or the path itself was wrong and the next best one is taken. What explains the picture
        better over the whole stretch stays."""
        self.repairs = []
        firm = []
        for turn in range(rounds):
            uv = self.picture(self.fit)
            bad = []
            for a, r in enumerate(self.report):
                for joint, q in r.items():
                    if joint not in ARMS:                                             # legs are not followed: only reported
                        continue
                    for t0, t1 in ev.intervals(q["verdict"] == 2, least=2):
                        t0, t1 = max(0, t0 - 2), min(self.fit.T - 1, t1 + 2)
                        point = joint if joint.endswith("fist") else joint[0] + "_elbow"
                        if not any(b[:2] == (a, point) and b[2] <= t1 and b[3] >= t0 for b in bad):
                            bad.append((a, point, t0, t1, uv[a][t0:t1 + 1, P[point]]))
            if not bad:
                break
            state, old = (self.fit.x.clone(), self.fit.s.clone()), self.found
            obey = turn != 1
            if obey:
                self.use(old, firm + bad)
            else:
                kept, self.avoid = self.avoid, self.avoid + bad
                self.use(self.follow(uv), firm)
                self.avoid = kept
            self.fit.run(softness=(4.0, 1.0))
            new = self.picture(self.fit)
            better = [self.value(new, *b[:4]) < self.value(uv, *b[:4]) - 1 for b in bad]
            self.repairs += [(int(a), j, int(self.shot.frames[t0]), int(self.shot.frames[t1]), "obey" if obey else "other",
                              bool(ok)) for (a, j, t0, t1, _), ok in zip(bad, better)]
            good = [b for b, ok in zip(bad, better) if ok]
            if obey:
                firm += good
            else:
                self.avoid += good
            if not all(better):                                                    # only the useful changes
                self.fit.x, self.fit.s = state
                self.use(old if obey or not good else self.follow(uv), firm)
                if good:
                    self.fit.run(softness=(4.0, 1.0))
            self.report = self.judge()
