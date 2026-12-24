"""Exactness of the body model and the solver (CPU, double precision, about 20 s).   python -m core.tests.test_body_solve"""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "sam-3d-body"))
from core.body import Body, angles_xyz, euler_xyz, hand_angles, load_model, pick, sam_rotation    # noqa: E402
from core.solve import solve_shot                                                                  # noqa: E402

F64 = torch.float64


def test_body(clip="yt_0vnOfawuQF4_5-13", cache="cache_sam_raw_10_9.pkl"):
    raw = pickle.loads((ROOT / "out" / clip / cache).read_bytes())
    r = next(iter(raw.values()))
    model, n = load_model(), 6
    i = np.linspace(0, len(r["frames"]) - 1, n).astype(int)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=F64)
    body = Body(model, r["shape"][i], r["scale"][i], None, dtype=F64)
    who = torch.arange(n)
    pose, fingers, bone = t(r["body_pose"][i])[:, :130], hand_angles(model.head, t(r["hand_pose"][i])), t(r["scale"][i])
    X = body.points(body.parameters(pose, fingers, bone), who)

    # 1. the same points as the network itself returns, when turned by sam_rotation (camera: y down, z away)
    R = t(sam_rotation(r["global_rot"][i]))
    cam = torch.einsum("nij,nkj->nki", R, X) * t([1.0, -1, -1])
    ref = t(pick(r["kp3d"][i]))
    rel = lambda v: v - v[:, [9, 10]].mean(1, keepdim=True)
    err = float((rel(cam) - rel(ref)).norm(dim=-1).max()) * 1000
    print(f"points against SAM's own output: {err:.3f} mm")
    assert err < 0.5

    # 2. derivatives
    X, J = body.points(body.parameters(pose, fingers, bone), who, jacobian=True)
    torch.manual_seed(0)
    dp, db, e = torch.randn(n, body.n_pose, dtype=F64), torch.randn(n, 28, dtype=F64), 1e-6
    f = lambda s: body.points(body.parameters(pose.index_add(1, body.pose_cols, s * dp), fingers, bone + s * db), who)
    num = (f(e) - f(-e)) / (2 * e)
    err = float((num - torch.einsum("nq,nqkc->nkc", torch.cat([dp, db], 1), J)).abs().max())
    print(f"derivatives: {err:.1e}")
    assert err < 1e-6

    # 3. rotation outside the model = root angles inside the model
    full = body.parameters(pose, fingers, bone)
    inside = full.clone()
    inside[:, 3:6] = angles_xyz(R)
    a, b = body.points(inside, who), torch.einsum("nij,nkj->nki", R, body.points(full, who))
    assert float((rel(a) - rel(b)).abs().max()) < 1e-7
    assert float((euler_xyz(angles_xyz(R)) - R).abs().max()) < 1e-9


def test_solve(T=23, p=7, b=4):
    torch.manual_seed(1)
    n = T * p + b
    G = torch.randn(n, 3 * n, dtype=F64)
    H = torch.zeros(n, n, dtype=F64)
    for t in range(T):                                              # residuals that see three neighbouring frames + shared
        at = list(range(t * p, min((t + 3) * p, T * p))) + list(range(T * p, n))
        J = G[:4 * p, :len(at)]
        G = G.roll(1, 1)
        H[np.ix_(at, at)] += J.T @ J
    H += 0.1 * torch.eye(n, dtype=F64)
    g = torch.randn(n, dtype=F64)
    block = lambda i, j: H[i * p:(i + 1) * p, j * p:(j + 1) * p]
    D = torch.stack([block(t, t) for t in range(T)])
    E = torch.stack([block(t, t + 1) for t in range(T - 1)])
    F = torch.stack([block(t, t + 2) for t in range(T - 2)])
    dx, ds, V, Vs = solve_shot(D, E, F, H[:T * p, T * p:].reshape(T, p, b), H[T * p:, T * p:],
                               g[:T * p].reshape(T, p), g[T * p:], covariance=True)
    x, inv = -torch.linalg.solve(H, g), torch.linalg.inv(H)
    e1 = float((torch.cat([dx.flatten(), ds]) - x).abs().max())
    e2 = max(float((V[t] - inv[t * p:(t + 1) * p, t * p:(t + 1) * p]).abs().max()) for t in range(T))
    print(f"solver: step {e1:.1e}, covariance {e2:.1e}")
    assert max(e1, e2, float((Vs - inv[T * p:, T * p:]).abs().max())) < 1e-8


if __name__ == "__main__":
    test_body()
    test_solve()
    print("passed")
