"""Exactness of the fit (CPU, double precision, about 30 s).   python -m core.tests.test_fit
A small artificial shot: gradient and matrix of the whole loss against finite differences."""
import sys

import numpy as np
import torch

from core.body import ROOT
sys.path.insert(0, str(ROOT / "third_party" / "sam-3d-body"))
from types import SimpleNamespace                                               # noqa: E402
from core.body import load_model                                                # noqa: E402
from core.fit import ShotFit                                                    # noqa: E402
from core.init import View                                                      # noqa: E402

F64 = torch.float64


def small_shot(T=7, seed=0):
    rng = np.random.default_rng(seed)
    pitch = np.radians(10)
    R = np.array([[1, 0, 0], [0, -np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), -np.cos(pitch)]])
    C = np.array([0, 3.2, 13.0])
    view = View(np.full(T, 4000.), np.repeat(R[None], T, 0), C, [960, 540], [1920, 1080], np.full(T, .02), np.full(T, 2.),
                .02, .02, modes=(rng.normal(0, .001, (T, 3, 2)), rng.normal(0, .02, (T, 2)), rng.normal(0, .3, (2, 3))))
    people = []
    for a in range(2):
        T0 = np.array([.25 - .5 * a, .9 - 1.0 * 1, 0]) + rng.normal(0, .02, (T, 3)) + [0, .95, 0]
        uv = view.project(T0[:, None] + rng.normal(0, .3, (T, 25, 3)))
        people.append(dict(R0=np.repeat(np.eye(3)[None], T, 0), pose0=rng.normal(0, .15, (T, 130)),
                           fingers=np.zeros((T, 54)), shape=np.zeros(45), bone=np.zeros(28), height=1.8 if a else None,
                           valid=np.ones(T), T0=T0,
                           seen=dict(sam=(uv, np.ones((T, 25))), yolo=(uv + 9, np.ones((T, 25))))))
    return SimpleNamespace(time=np.cumsum(rng.uniform(.01, .03, T)), view=view, people=people, sole=.015)


def test_derivatives():
    f = ShotFit(small_shot(), load_model(), "cpu", F64, pose_c=9.0)
    torch.manual_seed(0)
    x, s = f.x + .02 * torch.randn_like(f.x), f.s + .01 * torch.randn_like(f.s)
    _, parts, (D, E, F, C, S, g, gs) = f.system(x, s)
    print({k: round(float(v), 1) for k, v in parts.items()})
    worst = 0
    for _ in range(4):
        dx, ds, e = torch.randn_like(x), torch.randn_like(s), 1e-6
        num = (f.loss(x + e * dx, s + e * ds)[0] - f.loss(x - e * dx, s - e * ds)[0]) / (4 * e)
        ana = float((g.view_as(x) * dx).sum() + gs @ ds)
        worst = max(worst, abs(num / ana - 1))
    print(f"gradient: {worst:.1e}")
    assert worst < 1e-4
    # the matrix equals the sum over the terms' Jacobians: check it is symmetric, positive and block consistent
    T, p, b = D.shape[0], D.shape[1], len(S)
    H = torch.zeros(T * p + b, T * p + b, dtype=F64)
    for t in range(T):
        i = slice(t * p, (t + 1) * p)
        H[i, i], H[i, T * p:], H[T * p:, i] = D[t], C[t], C[t].T
        if t + 1 < T:
            H[i, slice((t + 1) * p, (t + 2) * p)], H[slice((t + 1) * p, (t + 2) * p), i] = E[t], E[t].T
        if t + 2 < T:
            H[i, slice((t + 2) * p, (t + 3) * p)], H[slice((t + 2) * p, (t + 3) * p), i] = F[t], F[t].T
    H[T * p:, T * p:] = S
    low = float(torch.linalg.eigvalsh((H + H.T) / 2)[0])
    print(f"matrix: asymmetry {float((H - H.T).abs().max() / H.abs().max()):.1e}, smallest eigenvalue {low:.2e}")
    assert low > -1e-6 * float(H.abs().max())
    return f


def test_matrix():
    """d1' H d2 of the assembled system = change of the points along d1 and d2, weighted with the point matrices."""
    f = ShotFit(small_shot(), load_model(), "cpu", F64, pose_c=9.0)
    x, s = f.x, f.s
    D, E, F, C, S = f.system(x, s)[2][:5]
    M0, M1, M2, _, Hh, Mh = f.point_terms(f.points(x, s), s, True)[3:]
    _, _, _, Dp, Ep, _, Sp, tilt = f.prior_terms(x, s, True)
    torch.manual_seed(1)
    T, d = f.T, []
    for _ in range(2):
        dx, ds, e = torch.randn_like(x), torch.randn_like(s), 1e-6
        dX = (f.points(x + e * dx, s + e * ds) - f.points(x - e * dx, s - e * ds)) / (2 * e)
        d.append((dx.view(T, -1), ds, dX.view(T, -1)))
    (x1, s1, X1), (x2, s2, X2) = d
    cross = lambda A, k: ((x1[:T - k, :, None] * A * x2[k:, None]).sum() + (x2[:T - k, :, None] * A * x1[k:, None]).sum())
    have = ((x1[:, None] @ D @ x2[..., None]).sum() + cross(E, 1) + cross(F, 2) + s1 @ S @ s2
            + (x1 * (C @ s2)).sum() + (x2 * (C @ s1)).sum())
    M1, M2, Mh, Ep = M1.view(T - 1, -1), M2.view(T - 2, -1), Mh.view(T, -1, 3), Ep.view(T - 1, -1)
    pair = lambda a, b, m, k: (a[:T - k] * m * b[k:]).sum() + (b[:T - k] * m * a[k:]).sum()
    want = ((X1[:, None] @ M0 @ X2[..., None]).sum() + pair(X1, X2, M1, 1) + pair(X1, X2, M2, 2)
            + torch.einsum("ti,tij->j", X1, Mh) @ s2[-3:] + torch.einsum("ti,tij->j", X2, Mh) @ s1[-3:]
            + s1[-3:] @ Hh @ s2[-3:]
            + (x1 * Dp.view(T, -1) * x2).sum() + pair(x1, x2, Ep, 1) + s1 @ Sp @ s2)
    for a in range(f.A):
        i, t = a * f.nb1 + 29, tilt.view(T, f.A, 3)[:, a]
        j = slice(a * f.p1, a * f.p1 + 3)
        want = want + (x1[:, j] * t).sum() * s2[i] + (x2[:, j] * t).sum() * s1[i]
    print(f"matrix: {abs(float(have / want) - 1):.1e}")
    assert abs(float(have / want) - 1) < 1e-6


if __name__ == "__main__":
    test_derivatives()
    test_matrix()
    print("passed")
