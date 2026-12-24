"""Solver for one shot: unknowns per frame, coupled to the next two frames, plus a few unknowns shared by all frames.

        | H   C | |x|     |g |        H is block pentadiagonal (T blocks of size p), C is the border
        | C'  S | |s| = - |gs|        of the shared unknowns.

Two frames form one block, which leaves a block tridiagonal system. Cyclic reduction solves it in log2(T) steps, each a
batch of small Cholesky factorisations, so the graphics card works on all frames at once. The system is scaled to a unit
diagonal first, which makes single precision sufficient.
"""
import torch

solve_tri = torch.linalg.solve_triangular


def pair_up(D, E, F):
    """D (T,p,p) diagonal, E (T-1,p,p) = H[i,i+1], F (T-2,p,p) = H[i,i+2]  ->  blocks of two frames: diagonal, upper."""
    T, p = D.shape[:2]
    if T % 2:                                                       # one idle frame at the end
        D = torch.cat([D, torch.eye(p, device=D.device, dtype=D.dtype)[None]])
        o = torch.zeros_like(D[:1])
        E, F = torch.cat([E, o]), torch.cat([F, o])
    inner = E[0::2]
    A = torch.cat([torch.cat([D[0::2], inner], 2), torch.cat([inner.mT, D[1::2]], 2)], 1)
    f0, f1 = F[0::2], F[1::2]
    B = torch.cat([torch.cat([f0, torch.zeros_like(f0)], 2), torch.cat([E[1::2], f1], 2)], 1)
    return A, B


def cyclic_reduction(A, B, r, covariance=False):
    """Symmetric block tridiagonal system A (n,q,q), B (n-1,q,q) = upper blocks, r (n,q,m).
    covariance: also the diagonal blocks and the first upper blocks of the inverse."""
    n, q = A.shape[:2]
    if n == 1:
        L = torch.linalg.cholesky_ex(A)[0]
        x = torch.cholesky_solve(r, L)
        return (x, torch.cholesky_inverse(L), A[:0]) if covariance else x

    # eliminate the odd blocks; each has a left neighbour, all but possibly the last a right one
    n_odd = n // 2
    n_right = n_odd if n % 2 else n_odd - 1
    pad = lambda v: torch.cat([v, v.new_zeros(n_odd - n_right, *v.shape[1:])])
    L = torch.linalg.cholesky_ex(A[1::2])[0]
    Z = solve_tri(L, torch.cat([B[0::2].mT, pad(B[1::2]), r[1::2]], 2), upper=False)
    P, Q, y = Z[:, :, :q], Z[:, :, q:2 * q], Z[:, :, 2 * q:]
    Ae, re = A[0::2].clone(), r[0::2].clone()
    PZ = P.mT @ Z
    Ae[:n_odd] -= PZ[:, :, :q]
    re[:n_odd] -= PZ[:, :, 2 * q:]
    Be = -PZ[:n_right, :, q:2 * q]
    QZ = Q[:n_right].mT @ torch.cat([Q[:n_right], y[:n_right]], 2)
    Ae[1:1 + n_right] -= QZ[:, :, :q]
    re[1:1 + n_right] -= QZ[:, :, q:]

    out = cyclic_reduction(Ae, Be, re, covariance)
    xe = out[0] if covariance else out
    xo = solve_tri(L.mT, y - P @ xe[:n_odd] - Q @ pad(xe[1:1 + n_right]), upper=True)
    x = torch.empty_like(r)
    x[0::2], x[1::2] = xe, xo
    if not covariance:
        return x

    Se, Sx = out[1], out[2]                                         # inverse blocks of the even part
    K = solve_tri(L.mT, torch.cat([P, Q], 2), upper=True)
    KP, KQ = K[:, :, :q], K[:, :, q:]
    S1, S2, S12 = Se[:n_odd], pad(Se[1:1 + n_right]), pad(Sx[:n_right])
    left, right = -(KP @ S1 + KQ @ S12.mT), -(KP @ S12 + KQ @ S2)
    S, X = torch.empty_like(A), A.new_empty(n - 1, q, q)
    S[0::2], S[1::2] = Se, torch.cholesky_inverse(L) - left @ KP.mT - right @ KQ.mT
    X[0::2], X[1::2] = left.mT, right[:n_right]
    return x, S, X


def solve_shot(D, E, F, C, S, g, gs, damp=0.0, damp_x=None, damp_s=None, covariance=False):
    """The system in the header, with `damp` * diag(damp_x, damp_s) added.  C (T,p,b), S (b,b), g (T,p), gs (b).
    Returns the steps dx (T,p), ds (b); covariance: also (T,p,p) and (b,b)."""
    T, p = D.shape[:2]
    D = D.clone()
    if damp:
        D.diagonal(dim1=1, dim2=2).add_(damp * damp_x)
        S = S + torch.diag(damp * damp_s)
    j = D.diagonal(dim1=1, dim2=2).clamp_min(1e-12).rsqrt()                                   # unit diagonal
    D = D * j[:, :, None] * j[:, None]
    E = E * j[:-1, :, None] * j[1:, None]
    F = F * j[:-2, :, None] * j[2:, None]
    if D.dtype == torch.float32:
        D.diagonal(dim1=1, dim2=2).add_(2e-6)
    r = torch.cat([-g[..., None], C], 2) * j[..., None]
    A, B = pair_up(D, E, F)
    if T % 2:
        r = torch.cat([r, torch.zeros_like(r[:1])])
    out = cyclic_reduction(A, B, r.reshape(len(A), 2 * p, -1), covariance)
    x = (out[0] if covariance else out).reshape(-1, p, r.shape[2])[:T] * j[..., None]
    x0, Z = x[..., 0], x[..., 1:]
    schur = (S - torch.einsum("tpb,tpc->bc", C, Z)).double()
    ds = torch.linalg.solve(schur, (-gs - torch.einsum("tpb,tp->b", C, x0)).double()).to(g)
    dx = x0 - Z @ ds
    if not covariance:
        return dx, ds
    V = out[1]
    V = torch.stack([V[:, :p, :p], V[:, p:, p:]], 1).reshape(-1, p, p)[:T] * j[:, :, None] * j[:, None]
    Vs = torch.linalg.inv(schur).to(g)
    return dx, ds, V + Z @ Vs @ Z.mT, Vs
