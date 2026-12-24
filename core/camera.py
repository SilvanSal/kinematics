"""Camera of a boxing broadcast shot: one fixed camera position, and pan / tilt / roll / zoom for every frame.

    python -m core.camera <clip>            solve out/<clip> and write out/<clip>/camera_v2.npz
    python -m core.camera <clip> --overlay out.jpg --frames 90,210,420

Ring coordinates (metres): x right, y up, z toward the camera, ring centre = 0, canvas top = 0.
Pixel of a ring point X:   p = R[f] @ (X - C);  u = K[f,0,0] * p.x / p.z + K[f,0,2];  v likewise.

How it works
  1. Named rope corners in a few anchor frames (core/anchors/<clip>.json) give the camera position, the rope heights
     and a first camera for those frames.
  2. Background features followed over many frames, plus matches between distant frames, are fixed DIRECTIONS as seen
     from a camera that only turns and zooms. They tie all frames together (people and graphics are masked).
  3. The ropes are searched in every frame, across the predicted rope, by their own colour, at sub-pixel accuracy.
  4. Everything is solved together (`Problem.solve`): robust least squares, directions eliminated (Schur complement).
  5. Ring size : rope distance, with it focal and camera distance, is the weak direction of such a camera. What the
     picture says about it is combined with known sizes (`rope_span`); the rest is stored as one shared mode.
  6. The ropes do not show the canvas. Its height below them comes from marks and edges on the canvas (`canvas_height`).
  7. Every frame gets an uncertainty from the solve; frames without enough evidence are marked unknown.
Runs on the CPU. Only numpy, scipy and opencv.
"""
import argparse
import copy
import json
import os
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
SIDES = "FRNL"                                   # far, right, near, left
CORNERS = {"FL": (-1, -1), "FR": (1, -1), "NR": (1, 1), "NL": (-1, 1)}
ENDS = {"F": ("FL", "FR"), "R": ("FR", "NR"), "N": ("NL", "NR"), "L": ("FL", "NL")}   # rope from -> to
ROPES = [(s, i) for s in SIDES for i in range(4)]
GAUGE = 0.92                                     # mean rope height while solving; replaced by the canvas in the end
NG = 3 + 4 + 2 + 16 + 4                          # shared: position, rope heights, roll (2), rope sags, lens (4)


# ------------------------------------------------------------------------------------------------ small geometry
def expm(w):
    """Rotation matrices of rotation vectors (N,3)."""
    a = np.linalg.norm(w, axis=1)
    k = w / np.maximum(a, 1e-15)[:, None]
    O = np.zeros((len(w), 3, 3))
    O[:, 0, 1], O[:, 0, 2], O[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    O -= O.transpose(0, 2, 1)
    s, c = np.sin(a)[:, None, None], 1 - np.cos(a)[:, None, None]
    return np.eye(3) + s * O + c * (O @ O)


def look(pan, tilt, roll=0.0):
    """Ring -> camera rotation (camera: x right, y down, z forward); pan 0 = looking along -z."""
    cp, sp_, ct, st, cr, sr = np.cos(pan), np.sin(pan), np.cos(tilt), np.sin(tilt), np.cos(roll), np.sin(roll)
    base = np.diag([1.0, -1.0, -1.0])
    Ry = np.array([[cp, 0, -sp_], [0, 1, 0], [sp_, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry @ base


def pan_roll(R):
    """Pan of the optical axis and roll of the picture (radians) for (N,3,3) ring -> camera rotations."""
    return np.arctan2(R[:, 2, 0], -R[:, 2, 2]), np.arcsin(np.clip(R[:, 0, 1], -1, 1))


# ------------------------------------------------------------------------------------------------ the solver
class Problem:
    """Unknowns: per frame a rotation R[f] and log focal lf[f]; shared g = position, rope heights, roll law, sags;
    one direction per background track. Angles in radians, pixels of the full picture."""

    def __init__(self, n, w, h, half, roll_sd=0.03, sag_sd=0.02):
        self.n, self.w, self.h, self.half = n, w, h, half
        self.cc = np.array([w / 2, h / 2])
        self.R, self.lf = np.zeros((n, 3, 3)), np.full(n, np.nan)
        self.g = np.zeros(NG)
        self.roll_sd, self.sag_sd = np.radians(roll_sd), sag_sd
        self.tf = self.tj = np.zeros(0, int)
        self.tuv, self.D = np.zeros((0, 2)), np.zeros((0, 3))
        self.corner, self.rope = [], None            # corner: (frame, corner, rope index, u, v, sd)

    C = property(lambda s: s.g[:3])
    heights = property(lambda s: s.g[3:7])

    # -- 3D points and how they depend on the shared unknowns
    def rope_points(self, r, t, deriv=False):
        """Points on ropes r (index into ROPES) at t in 0..1, with sag (N,3) [, rope index, -d y / d sag]."""
        a = np.array([CORNERS[ENDS[s][0]] for s, _ in ROPES], float)[r]
        b = np.array([CORNERS[ENDS[s][1]] for s, _ in ROPES], float)[r]
        i = np.array([i for _, i in ROPES])[r]
        xz = (a + (b - a) * t[:, None]) * self.half
        k = 4 * t * (1 - t)
        X = np.stack([xz[:, 0], self.g[3 + i] - k * self.g[9 + r], xz[:, 1]], 1)
        return (X, i, k) if deriv else X

    # -- lens: optical centre (2) and radial distortion (2: at mean zoom, change per doubling of the zoom)
    def _k(self, f):
        return self.g[27] + self.g[28] * (self.lf[f] - self.lf_ref) / np.log(2)

    span = None                                  # distance top to lowest rope (metres), sd; None = free
    lf_ref = 0.0
    lens_sd = (1e-3, 1e-3, 1e-6, 1e-6)           # prior: optical centre px, distortion; tiny = switched off

    def image(self, f, p):
        q = np.exp(self.lf[f])[:, None] * p[:, :2] / p[:, 2:]
        return self.cc + self.g[25:27] + q * (1 + self._k(f) * (q ** 2).sum(1) / self.cc[0] ** 2)[:, None]

    def project(self, f, X):
        return self.image(f, np.einsum("nij,nj->ni", self.R[f], X - self.C))

    def flat(self, f, uv):
        """Pixels relative to the optical centre with the distortion removed."""
        q0 = uv - self.cc - self.g[25:27]
        q = q0
        for _ in range(4):
            q = q0 / (1 + self._k(f) * (q ** 2).sum(1) / self.cc[0] ** 2)[:, None]
        return q

    def rays(self, f, uv):
        d = np.c_[self.flat(f, uv) / np.exp(self.lf[f])[:, None], np.ones(len(uv))]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.einsum("nji,nj->ni", self.R[f], d)

    def _jac(self, f, p):
        """d(u,v) / d(p) (N,2,3); / d(frame: 3 rotations about the camera axes, log focal) (N,2,4); / d(lens) (N,2,4)."""
        F, z = np.exp(self.lf[f]), p[:, 2]
        J = np.zeros((len(p), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = F / z
        J[:, 0, 2], J[:, 1, 2] = -F * p[:, 0] / z ** 2, -F * p[:, 1] / z ** 2
        A = np.zeros((len(p), 2, 4))
        S = np.zeros((len(p), 3, 3))
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = p[:, 2], -p[:, 1], p[:, 0]
        S -= S.transpose(0, 2, 1)
        q = (F / z)[:, None] * p[:, :2]
        s2, k = self.cc[0] ** 2, self._k(f)
        rho = (q ** 2).sum(1) / s2
        M = (1 + k * rho)[:, None, None] * np.eye(2) + (2 * k / s2)[:, None, None] * q[:, :, None] * q[:, None]
        J = M @ J
        z2 = (self.lf[f] - self.lf_ref) / np.log(2)
        A[:, :, :3] = J @ S
        A[:, :, 3] = np.einsum("nij,nj->ni", M, q) + (self.g[28] / np.log(2) * rho)[:, None] * q
        E = np.zeros((len(p), 2, 4))
        E[:, 0, 0] = E[:, 1, 1] = 1
        E[:, :, 2], E[:, :, 3] = rho[:, None] * q, (rho * z2)[:, None] * q
        return J, A, E

    def _corners(self):
        c = self.corner
        f = np.array([x[0] for x in c], int)
        i = np.array([x[2] for x in c], int)
        xz = np.array([CORNERS[x[1]] for x in c]) * self.half
        X = np.stack([xz[:, 0], self.g[3 + i], xz[:, 1]], 1)
        return f, i, X, np.array([x[3:5] for x in c], float), np.array([x[5] for x in c], float)

    def _build(self, track_sd, c_track, rope_sd, c_rope, use_corners):
        """Normal equations at the present state: S x = -b for frames and shared unknowns, cost, and what is needed to
        update the track directions, which are eliminated (Schur complement)."""
        n, G = self.n, slice(4 * self.n, 4 * self.n + NG)
        N = 4 * n + NG
        back = None
        S, b, cost = np.zeros((N, N)), np.zeros(N), 0.0

        def frame_blocks(f, A, r, w):                       # A (N,m,4) r (N,m) w (N,)
            H = np.einsum("nmi,n,nmj->nij", A, w, A)
            v = np.einsum("nmi,n,nm->ni", A, w, r)
            for i in range(4):
                b[4 * np.arange(n) + i] += np.bincount(f, v[:, i], n)
                for j in range(4):
                    S[4 * np.arange(n) + i, 4 * np.arange(n) + j] += np.bincount(f, H[:, i, j], n)

        def shared_blocks(f, A, Bg, r, w):                  # Bg (N,m,NG): derivative by the shared unknowns
            frame_blocks(f, A, r, w)
            S[G, G] += np.einsum("nmi,n,nmj->ij", Bg, w, Bg)
            b[G] += np.einsum("nmi,n,nm->i", Bg, w, r)
            X = np.einsum("nmi,n,nmj->nij", A, w, Bg)
            M = np.zeros((n, 4, NG))
            np.add.at(M, f, X)
            S[:4 * n, G] += M.reshape(4 * n, NG)
            S[G, :4 * n] += M.reshape(4 * n, NG).T

        # background tracks: fixed directions
        if len(self.tf):
            f, j = self.tf, self.tj
            p = np.einsum("nij,nj->ni", self.R[f], self.D[j])
            J, A, E = self._jac(f, p)
            r = self.image(f, p) - self.tuv
            e2 = (r ** 2).sum(1) / track_sd ** 2
            w = 1 / (1 + e2 / c_track ** 2) ** 2 / track_sd ** 2
            self.track_err, self.track_w = np.sqrt((r ** 2).sum(1)), w * track_sd ** 2
            cost += (c_track ** 2 * e2 / (c_track ** 2 + e2)).sum()
            ref = np.where(np.abs(self.D[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
            t1 = np.cross(self.D, ref)
            t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
            T = np.stack([t1, np.cross(self.D, t1)], 2)                      # (T,3,2) tangent basis
            B = J @ self.R[f] @ T[j]                                         # (N,2,2)
            Bg = np.zeros((len(f), 2, NG))
            Bg[:, :, 25:29] = E
            shared_blocks(f, A, Bg, r, w)
            nt = len(self.D)
            V, gv = np.zeros((nt, 2, 2)), np.zeros((nt, 2))
            np.add.at(V, j, np.einsum("nmi,n,nmk->nik", B, w, B))
            np.add.at(gv, j, np.einsum("nmi,n,nm->ni", B, w, r))
            V[:, [0, 1], [0, 1]] += 1e-3
            L = np.linalg.cholesky(V)
            Li = np.linalg.inv(L)                                            # V^-1 = Li^T Li
            W = np.einsum("nmi,n,nmk->nik", A, w, B) @ Li[j].transpose(0, 2, 1)
            rows = (4 * f[:, None, None] + np.arange(4)[None, :, None]).repeat(2, 2).ravel()
            cols = (2 * j[:, None, None] + np.arange(2)[None, None, :]).repeat(4, 1).ravel()
            Wg = np.zeros((nt, 4, 2))
            np.add.at(Wg, j, np.einsum("nmi,n,nmk->nik", E, w, B))
            Wg = Wg @ Li.transpose(0, 2, 1)
            Y = sp.csr_matrix((np.r_[W.ravel(), Wg.ravel()],
                               (np.r_[rows, (4 * n + 25 + np.arange(4)[None, :, None] + np.zeros((nt, 1, 2), int)).ravel()],
                                np.r_[cols, (2 * np.arange(nt)[:, None, None] + np.arange(2)[None, None]).repeat(4, 1).ravel()])),
                              shape=(N, 2 * nt))
            y = np.einsum("nij,nj->ni", Li, gv).ravel()
            Q = (Y @ Y.T).tocsr()
            S[np.repeat(np.arange(N), np.diff(Q.indptr)), Q.indices] -= Q.data
            b -= Y @ y
            back = Y, y, Li, T
        # named corners
        if use_corners and self.corner:
            f, i, X, uv, sd = self._corners()
            p = np.einsum("nij,nj->ni", self.R[f], X - self.C)
            J, A, E = self._jac(f, p)
            r = self.image(f, p) - uv
            Bg = np.zeros((len(f), 2, NG))
            JR = J @ self.R[f]
            Bg[:, :, :3] = -JR
            Bg[np.arange(len(f)), :, 3 + i] = JR[:, :, 1]
            Bg[:, :, 25:29] = E
            e2 = (r ** 2).sum(1) / sd ** 2
            w = 1 / (1 + e2 / 100) ** 2 / sd ** 2                # clicks: only gross mistakes are cut
            cost += (100 * e2 / (100 + e2)).sum()
            shared_blocks(f, A, Bg, r, w)
        # ropes: distance across the rope only
        if self.rope is not None and len(self.rope["f"]):
            q = self.rope
            f = q["f"]
            X, i, k = self.rope_points(q["r"], q["t"], True)
            p = np.einsum("nij,nj->ni", self.R[f], X - self.C)
            J, A, E = self._jac(f, p)
            r = ((self.image(f, p) - q["uv"]) * q["nn"]).sum(1)
            JR = J @ self.R[f]
            Bg = np.zeros((len(f), 2, NG))
            Bg[:, :, :3] = -JR
            ix = np.arange(len(f))
            Bg[ix, :, 3 + i] = JR[:, :, 1]
            Bg[ix, :, 9 + q["r"]] = -k[:, None] * JR[:, :, 1]
            Bg[:, :, 25:29] = E
            nn = q["nn"][:, None]
            sd = rope_sd * q["sd"]
            e2 = (r / sd) ** 2
            w = 1 / (1 + e2 / c_rope ** 2) ** 2 / sd ** 2 * q["w"]
            self.rope_err, self.rope_w = r, w * sd ** 2
            cost += (q["w"] * c_rope ** 2 * e2 / (c_rope ** 2 + e2)).sum()
            shared_blocks(f, nn @ A, nn @ Bg, r[:, None], w)
        # roll follows one law for the whole shot (tripod): roll = a + b * pan
        pan, roll = pan_roll(self.R)
        r = (roll - self.g[7] - self.g[8] * pan)[:, None]
        A = np.zeros((n, 1, 4))
        Rn = self.R
        A[:, 0, 1], A[:, 0, 2] = Rn[:, 2, 1], -Rn[:, 1, 1]
        Bg = np.zeros((n, 1, NG))
        Bg[:, 0, 7], Bg[:, 0, 8] = -1, -pan
        shared_blocks(np.arange(n), A, Bg, r, np.full(n, self.roll_sd ** -2))
        cost += (r ** 2).sum() / self.roll_sd ** 2
        # weak priors: mean rope height (gauge), sag about zero, roll law small
        g = self.g
        a = np.zeros(NG)
        a[3:7] = 0.25
        S[G, G] += np.outer(a, a) / 1e-3 ** 2
        b[G] += a * (g[3:7].mean() - GAUGE) / 1e-3 ** 2
        pr = np.r_[np.zeros(7), 1 / np.radians(2) ** 2, 1 / 0.1 ** 2, np.full(16, self.sag_sd ** -2),
                   np.array(self.lens_sd, float) ** -2]
        S[G, G] += np.diag(pr)
        b[G] += pr * g
        cost += (pr * g * g).sum()
        if self.span is not None:                            # top to lowest rope: known distance, sd
            a = np.zeros(NG)
            a[3], a[6] = 1, -1
            S[G, G] += np.outer(a, a) / self.span[1] ** 2
            b[G] += a * (g[3] - g[6] - self.span[0]) / self.span[1] ** 2
            cost += (g[3] - g[6] - self.span[0]) ** 2 / self.span[1] ** 2
        return S, b, cost, back

    def solve(self, iters=40, track_sd=0.7, c_track=2.5, rope_sd=1.0, c_rope=2.5, use_corners=True, log=None, cov=False):
        """Levenberg-Marquardt with robust (Geman-McClure) weights. track_sd / rope_sd: pixels; c_*: how many sd are
        normal. Focal and distance can trade against ring size at almost no cost, so it only stops when focal and
        position stand still, not when the cost does."""
        how = (track_sd, c_track, rope_sd, c_rope, use_corners)
        n, N, G = self.n, 4 * self.n + NG, slice(4 * self.n, 4 * self.n + NG)
        dg, lam, swing, calm = np.arange(N), 1e-7, 0.0, 0
        S, b, cost, back = self._build(*how)
        self.converged = False
        for it in range(iters):
            H = S.copy()
            H[dg, dg] += lam * S[dg, dg] + 1e-9
            try:
                x = -sla.cho_solve(sla.cho_factor(H, lower=True, overwrite_a=True, check_finite=False), b, check_finite=False)
            except sla.LinAlgError:
                lam *= 10
                continue
            old = self.R, self.lf, self.g, self.D
            zoom = np.median(x[3:4 * n:4])
            if zoom * swing < 0:                                 # swings around the best focal: go half way
                x *= 0.5
            swing = zoom
            dx = x[:4 * n].reshape(n, 4)
            self.R = expm(dx[:, :3]) @ self.R
            self.lf = self.lf - np.log1p(-np.clip(dx[:, 3], -0.3, 0.3))
            self.g = self.g + x[G]
            if back:
                Y, y, Li, T = back
                dd = -np.einsum("nji,nj->ni", Li, (y + Y.T @ x).reshape(-1, 2))
                self.D = self.D + np.einsum("nij,nj->ni", T, dd)
                self.D /= np.linalg.norm(self.D, axis=1, keepdims=True)
            new = self._build(*how)
            if log:
                log(f"  it {it}: cost {new[2]:.1f} ({new[2] - cost:+.2f})  damping {lam:.0e}  position {self.C.round(3)}  span {self.g[3] - self.g[6]:.4f}")
            if not new[2] <= cost:                               # worse: back, smaller step
                self.R, self.lf, self.g, self.D = old
                lam = max(lam * 10, 1e-9)
                continue
            gain, cost = cost - new[2], new[2]
            S, b, _, back = new
            still = abs(np.median(dx[:, 3])) < 3e-4 and np.abs(x[G][:3]).max() < 0.01
            calm = calm + 1 if still and lam <= 1e-8 else 0
            if calm and (calm == 3 or gain < 1e-5 * cost):
                self.converged = True
                break
            lam = max(lam / 10, 1e-12)
        if cov:                                                  # frame blocks of the inverse, and with the shared part
            S[dg, dg] += 1e-9
            Z = sla.cho_solve(sla.cho_factor(S, lower=True, overwrite_a=True, check_finite=False), np.eye(N), check_finite=False)
            self.cov = np.stack([Z[4 * i:4 * i + 4, 4 * i:4 * i + 4] for i in range(n)])
            self.cov_fg = Z[:4 * n, 4 * n:].reshape(n, 4, NG)
            self.cov_g = Z[4 * n:, 4 * n:]
        return cost

    # -- solving on every k-th picture first is much faster and gives the same shared unknowns
    def thin(self, step):
        idx = np.unique(np.r_[np.arange(0, self.n, step), [c[0] for c in self.corner]]).astype(int)
        new = np.full(self.n, -1)
        new[idx] = np.arange(len(idx))
        Q = Problem(len(idx), self.w, self.h, self.half)
        for k in ("roll_sd", "sag_sd", "lens_sd", "lf_ref", "span"):
            setattr(Q, k, getattr(self, k))
        Q.R, Q.lf, Q.g = self.R[idx].copy(), self.lf[idx].copy(), self.g.copy()
        k = new[self.tf] >= 0
        k &= np.bincount(self.tj[k], minlength=len(self.D))[self.tj] >= 2
        Q.kept, j = np.unique(self.tj[k], return_inverse=True)
        Q.tf, Q.tj, Q.tuv, Q.D = new[self.tf[k]], j, self.tuv[k], self.D[Q.kept].copy()
        Q.corner = [(int(new[c[0]]),) + tuple(c[1:]) for c in self.corner]
        Q.idx = idx
        return Q

    def fill(self, Q):
        """Take over a thinned solution; the pictures in between are turned to fit the known directions."""
        self.g, self.R[Q.idx], self.lf[Q.idx] = Q.g.copy(), Q.R, Q.lf
        known = np.zeros(len(self.D), bool)
        self.D[Q.kept], known[Q.kept] = Q.D, True
        o = np.argsort(self.tf, kind="stable")
        cut = np.searchsorted(self.tf[o], np.arange(self.n + 1))
        have = np.zeros(self.n, bool)
        have[Q.idx] = True
        for i in np.flatnonzero(~have):
            k = o[cut[i]:cut[i + 1]]
            k = k[known[self.tj[k]]]
            a = Q.idx[min(np.searchsorted(Q.idx, i), len(Q.idx) - 1)]
            self.R[i], self.lf[i] = self.R[a], self.lf[a]
            if len(k) >= 8:
                uv = self.flat(np.full(len(k), i), self.tuv[k]) + self.cc
                self.R[i], self.lf[i], _ = turn_zoom(self.R[a], self.lf[a], self.D[self.tj[k]], uv, self.cc)
        k = ~known[self.tj]
        first = np.flatnonzero(k)[np.unique(self.tj[k], return_index=True)[1]]
        self.D[self.tj[first]] = self.rays(self.tf[first], self.tuv[first])


# ------------------------------------------------------------------------------------------------ one frame / start
def solve_anchor(pts, w, h, half):
    """Camera position, rope heights and camera of ONE frame from its named corners {(corner, rope): (u, v)}."""
    from scipy.optimize import least_squares
    k = list(pts)
    uv = np.array([pts[q] for q in k], float)
    ij = np.array([q[1] for q in k])
    xz = np.array([CORNERS[q[0]] for q in k], float) * half
    cc = np.array([w / 2, h / 2])

    def pred(q):
        X = np.stack([xz[:, 0], q[7 + ij], xz[:, 1]], 1)
        p = (X - q[:3]) @ look(*q[4:7]).T
        return cc + np.exp(q[3]) * p[:, :2] / p[:, 2:]

    def res(q):                                                  # heights near 12-inch spacing keep one side solvable
        return np.r_[(pred(q) - uv).ravel() / 4, (q[7:11].mean() - GAUGE) / 1e-3, q[6] / 0.02,
                     (np.diff(q[7:11]) + 0.31) / 0.06]
    best = None
    s0 = np.linalg.norm(uv[ij == 0].mean(0) - uv[ij == ij.max()].mean(0)) / (0.305 * max(ij.max(), 1))
    for d in (10, 22, 40):
        for y0 in (1.5, 3, 8):
            for x0 in (-3, 0, 3):
                F = s0 * d
                q0 = np.r_[x0, y0, d, np.log(F), np.arctan2(-x0, d), np.arctan2(y0 - 1, d), 0, 1.37, 1.07, .77, .47]
                m = pred(q0).mean(0) - uv.mean(0)                # turn so that the points are in view
                q0[4] += m[0] / F
                q0[5] += m[1] / F
                s = least_squares(res, q0, x_scale=np.r_[1, 1, 1, .1, .01, .01, .01, .1, .1, .1, .1], max_nfev=400)
                if best is None or s.cost < best.cost:
                    best = s
    q = best.x
    return dict(C=q[:3], lf=q[3], R=look(*q[4:7]), heights=q[7:11], rms=float(np.sqrt(((pred(q) - uv) ** 2).mean())))


def turn_zoom(R, lf, d, uv, cc, iters=15, c=3.0):
    """Rotation and focal of one frame from known directions d (robust); returns R, lf, error (px)."""
    for it in range(iters):
        p = d @ R.T
        F = np.exp(lf)
        r = cc + F * p[:, :2] / p[:, 2:] - uv
        s = max(c, 1.5 * np.median(np.linalg.norm(r, axis=1))) if it < iters - 4 else c
        w = 1 / (1 + (r ** 2).sum(1) / s ** 2) ** 2
        x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
        A = np.stack([np.stack([-F * x * y, F * (1 + x * x), -F * y, F * x], 1),
                      np.stack([-F * (1 + y * y), F * x * y, F * x, F * y], 1)], 1)
        H = np.einsum("nmi,n,nmj->ij", A, w, A)
        st = -np.linalg.solve(H + np.diag(np.diag(H)) * 1e-9 + 1e-12 * np.eye(4), np.einsum("nmi,n,nm->i", A, w, r))
        R, lf = expm(st[None, :3])[0] @ R, lf + st[3]
        if np.abs(st).max() < 1e-9:
            break
    p = d @ R.T
    return R, lf, np.linalg.norm(cc + np.exp(lf) * p[:, :2] / p[:, 2:] - uv, axis=1)


# ------------------------------------------------------------------------------------------------ picture evidence
class Clip:
    """Video, people boxes and masked graphics of one shot. frames: list of video frame numbers that are used."""

    def __init__(self, clip, spec):
        self.dir, self.spec = ROOT / "out" / clip, spec
        self.path = self.dir / "video.mp4"
        v = cv2.VideoCapture(str(self.path))
        self.w, self.h, self.fps = int(v.get(3)), int(v.get(4)), v.get(5)
        self.total = int(v.get(7))
        a, b = spec["shot"]
        self.a, self.b = a, min(b, self.total - 1)
        self.boxes = {}
        for t in pickle.loads((self.dir / "cache_tracks.pkl").read_bytes()).values():
            for f, bx in zip(t["frames"], t["boxes"]):
                self.boxes.setdefault(int(f), []).append(np.asarray(bx[:4], float))

    def read(self):
        v = cv2.VideoCapture(str(self.path))
        v.set(cv2.CAP_PROP_POS_FRAMES, self.a)
        for f in range(self.a, self.b + 1):
            ok, im = v.read()
            if not ok:
                break
            yield f, im

    def graphics(self, f):
        return [np.array(g["box"], float) for g in self.spec.get("graphics", []) if g["from"] <= f <= g["to"]]

    def mask(self, f, s, people=True):
        m = np.full((round(self.h * s), round(self.w * s)), 255, np.uint8)
        e = 6
        m[:e] = m[-e:] = 0
        m[:, :e] = m[:, -e:] = 0
        for bx in (self.boxes.get(f, []) if people else []):
            x1, y1, x2, y2 = (bx * s).astype(int)
            m[max(0, y1 - 5):y2 + 5, max(0, x1 - 10):x2 + 10] = 0
        for x1, y1, x2, y2 in self.graphics(f):
            m[int(y1 * s):int(np.ceil(y2 * s)), int(x1 * s):int(np.ceil(x2 * s))] = 0
        return m


def same_picture(a, b):
    return b is not None and np.abs(a[::4, ::4].astype(np.int16) - b[::4, ::4]).mean() < 0.35


def follow(clip, s=0.5, want=180, max_len=90, log=print):
    """Background features over time. Returns used frames, duplicates {frame: frame shown again}, and observations
    (frame index, track, uv); also small grey pictures of the used frames for matching distant frames."""
    frames, dup, grey = [], {}, []
    F, J, UV, prev, p, ids, age, nt = [], [], [], None, np.zeros((0, 1, 2), np.float32), np.zeros(0, int), np.zeros(0, int), 0
    lk = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 30, 0.01))
    for f, im in clip.read():
        g = cv2.cvtColor(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if same_picture(g, prev):
            dup[f] = frames[-1]
            continue
        m = clip.mask(f, s)
        if prev is not None and len(p):
            q, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, q, None, **lk)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - p)[:, 0], axis=1) < 0.4)
            xy = np.round(q[:, 0]).astype(int)
            ok &= (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < g.shape[1]) & (xy[:, 1] < g.shape[0])
            ok[ok] &= m[xy[ok, 1], xy[ok, 0]] > 0
            if ok.sum() >= 8:                                     # drop what does not move with the rest
                M, inl = cv2.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=1.5)
                if M is not None:
                    ok[np.flatnonzero(ok)[inl.ravel() == 0]] = False
            ok &= age < max_len
            p, ids, age = q[ok], ids[ok], age[ok] + 1
        i = len(frames)
        if len(p) < want:
            mk = m.copy()
            for x, y in p[:, 0]:
                cv2.circle(mk, (int(x), int(y)), 14, 0, -1)
            new = []
            gh, gw = g.shape[0] // 3, g.shape[1] // 4              # spread over the picture
            for a in range(3):
                for b in range(4):
                    sl = np.s_[a * gh:(a + 1) * gh, b * gw:(b + 1) * gw]
                    c = cv2.goodFeaturesToTrack(g[sl], max(4, (want * 5 // 4 - len(p)) // 10), 0.02, 14, mask=mk[sl])
                    if c is not None:
                        new.append(c + np.array([[[b * gw, a * gh]]], np.float32))
            if new:
                new = np.concatenate(new)
                p = np.concatenate([p, new])
                ids, age = np.r_[ids, nt + np.arange(len(new))], np.r_[age, np.zeros(len(new), int)]
                nt += len(new)
        F.append(np.full(len(p), i))
        J.append(ids.copy())
        UV.append((p[:, 0] + 0.5) / s - 0.5)
        frames.append(f)
        grey.append(g)
        prev = g
    F, J, UV = np.concatenate(F), np.concatenate(J), np.concatenate(UV).astype(float)
    n = np.bincount(J)
    keep = n[J] >= 4
    _, J2 = np.unique(J[keep], return_inverse=True)
    log(f"  background: {len(frames)} pictures ({len(dup)} repeated), {J2.max() + 1} tracks, {keep.sum()} sightings")
    return frames, dup, (F[keep], J2, UV[keep]), grey


def start(P, spec, frames, obs):
    """First camera for every frame: anchors, then outward along the tracks."""
    idx = {f: i for i, f in enumerate(frames)}
    anchors = {idx[int(f)]: {(k[:2], int(k[2])): v for k, v in pts.items()} for f, pts in spec["anchors"].items()
               if int(f) in idx}
    best = max(anchors, key=lambda i: len({k[0] for k in anchors[i]}) * 100 + len(anchors[i]))
    a = solve_anchor(anchors[best], P.w, P.h, P.half)
    P.g[:3], P.g[3:7] = a["C"], a["heights"]
    P.R[best], P.lf[best] = a["R"], a["lf"]
    F, J, UV = obs
    order = np.argsort(F, kind="stable")
    cut = np.searchsorted(F[order], np.arange(P.n + 1))
    D, known = np.zeros((J.max() + 1, 3)), np.zeros(J.max() + 1, bool)

    def learn(i):
        o = order[cut[i]:cut[i + 1]]
        o = o[~known[J[o]]]
        if len(o):
            D[J[o]] = P.rays(np.full(len(o), i), UV[o])
            known[J[o]] = True
    learn(best)
    for seq in (range(best + 1, P.n), range(best - 1, -1, -1)):
        R, lf = P.R[best], P.lf[best]
        for i in seq:
            o = order[cut[i]:cut[i + 1]]
            o = o[known[J[o]]]
            if len(o) >= 8:
                R, lf, e = turn_zoom(R, lf, D[J[o]], UV[o], P.cc)
                known[J[o][e > 12]] = False
            P.R[i], P.lf[i] = R, lf
            learn(i)
    P.tf, P.tj, P.tuv = F, J, UV
    P.D = D
    for i, pts in anchors.items():
        s = np.exp(P.lf[i]) / np.linalg.norm(P.C)
        for (c, k), (u, v) in pts.items():
            P.corner.append((i, c, k, u, v, max(4.0, 0.015 * s)))
    return a, best


def distant_matches(P, grey, clip, frames, s=0.5, every=24, log=print):
    """'Star map': match every ~24th picture with others that show the same part of the hall -> long-range ties."""
    sift = cv2.SIFT_create(1500, contrastThreshold=0.02)
    keys = list(range(0, P.n, every))
    feat = {}
    for i in keys:
        k, d = sift.detectAndCompute(grey[i], clip.mask(frames[i], s))
        if d is not None and len(k) > 20:
            feat[i] = ((np.array([q.pt for q in k]) + 0.5) / s - 0.5, d)
    bf = cv2.BFMatcher()
    F, J, UV, nt, pairs = [], [], [], P.tj.max() + 1, 0
    ks = sorted(feat)
    for a_, i in enumerate(ks):
        for b_ in range(a_ + 3, len(ks)):                          # neighbours are tied by the tracks already
            j = ks[b_]
            if (b_ - a_) % 3 and b_ - a_ > 6:
                continue
            c = P.R[j] @ P.rays(np.array([i]), P.cc[None])[0]       # centre of i seen in j
            uv = P.cc + np.exp(P.lf[j]) * c[:2] / c[2]
            if abs(uv[0] - P.cc[0]) > 0.6 * P.w or abs(uv[1] - P.cc[1]) > 0.6 * P.h or abs(P.lf[i] - P.lf[j]) > 1.1:
                continue
            m = [x for x, y in (z for z in bf.knnMatch(feat[i][1], feat[j][1], k=2) if len(z) == 2)
                 if x.distance < 0.75 * y.distance]
            if len(m) < 12:
                continue
            A, B = feat[i][0][[x.queryIdx for x in m]], feat[j][0][[x.trainIdx for x in m]]
            H, inl = cv2.findHomography(A, B, cv2.RANSAC, 4.0)
            if H is None or inl.sum() < 12:
                continue
            k = np.flatnonzero(inl.ravel())[:60]
            F += [np.full(len(k), i), np.full(len(k), j)]
            J += [nt + np.arange(len(k))] * 2
            UV += [A[k], B[k]]
            nt += len(k)
            pairs += 1
    if pairs:
        F, J, UV = np.concatenate(F), np.concatenate(J), np.concatenate(UV)
        D = np.zeros((nt, 3))
        D[:len(P.D)] = P.D
        first = np.unique(J, return_index=True)[1]
        D[J[first]] = P.rays(F[first], UV[first])
        P.tf, P.tj, P.tuv, P.D = np.r_[P.tf, F], np.r_[P.tj, J], np.r_[P.tuv, UV], D
    log(f"  distant frames: {pairs} pairs tied together")
    return pairs


# ------------------------------------------------------------------------------------------------ ropes
def _mid(uv):
    return uv[len(uv) // 2]


class RopeFinder:
    """Finds the ropes near where the present camera predicts them, by their colour and thickness. A rope is lit from
    above, so it has two colours, lit and in shadow; everything on the line between the two counts as rope. Both are
    given in the anchor file: "rope_colours": per side (or "all"), top to bottom, "lit shadow" as "#rrggbb #rrggbb"."""

    def __init__(self, spec):
        self.radius = spec["rope_radius"]                         # metres, half the thickness
        self.colour = {}
        for r, (side, i) in enumerate(ROPES):
            c = [x.lstrip("#") for x in (spec["rope_colours"].get(side) or spec["rope_colours"]["all"])[i].split()]
            c = np.uint8([[[int(x[4:6], 16), int(x[2:4], 16), int(x[:2], 16)] for x in c]])
            self.colour[r] = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)[0].astype(float) * self.weight

    weight = np.array([0.4, 1.3, 1.3])                            # Lab: brightness counts less than hue

    def likeness(self, r, pic):
        """1 = the colour of rope r, 0 = something else."""
        a, b = self.colour[r]
        q = pic * self.weight - a
        t = np.clip(q @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        return np.exp(-0.5 * ((q - t[..., None] * (b - a)) ** 2).sum(-1) / 9.0 ** 2)

    def samples(self, P, i, f, clip, step=14.0, margin=30):
        """Visible, unmasked sample points of all 16 ropes in picture i: rope, t, uv, normal, half width (px)."""
        t = np.linspace(0.02, 0.98, 241)
        out = []
        # all ropes as seen now: a piece is only used where no other rope runs through its neighbourhood
        ar = np.repeat(np.arange(16), 97)
        pa = (P.rope_points(ar, np.tile(np.linspace(0, 1, 97), 16)) - P.C) @ P.R[i].T
        ua, ha = P.image(np.full(len(pa), i), pa), self.radius * np.exp(P.lf[i]) / pa[:, 2]
        m_people, m_free = clip.mask(f, 0.25), clip.mask(f, 0.25, people=False)
        for r, (side, _) in enumerate(ROPES):
            X = P.rope_points(np.full(len(t), r), t)
            p = (X - P.C) @ P.R[i].T
            uv = P.image(np.full(len(p), i), p)
            in_ = (uv[:, 0] > margin) & (uv[:, 0] < P.w - margin) & (uv[:, 1] > margin) & (uv[:, 1] < P.h - margin)
            if in_.sum() < 2:
                continue
            a, b = np.flatnonzero(in_)[[0, -1]]
            L = np.linalg.norm(uv[b] - uv[a])
            if L < 60:
                continue
            tt = np.linspace(t[a], t[b], max(6, int(L / step)))
            X = P.rope_points(np.full(len(tt), r), tt)
            p = (X - P.C) @ P.R[i].T
            uv = P.image(np.full(len(p), i), p)
            d = np.gradient(uv, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            m = m_free if side == "N" else m_people               # the near ropes hang in front of the fighters
            q = np.clip((uv * 0.25).astype(int), 0, [m.shape[1] - 1, m.shape[0] - 1])
            k = m[q[:, 1], q[:, 0]] > 0
            hw = self.radius * np.exp(P.lf[i]) / p[:, 2]
            near = (ar != r) & (np.abs(ua[:, 0] - _mid(uv)[0]) < 1.2 * P.w) & (np.abs(ua[:, 1] - _mid(uv)[1]) < P.h)
            if near.any() and k.any():
                d2 = np.abs(np.einsum("nmk,nk->nm", ua[near][None] - uv[k][:, None], np.c_[-d[k, 1], d[k, 0]]))
                al = np.abs(np.einsum("nmk,nk->nm", ua[near][None] - uv[k][:, None], d[k]))
                k[k] = ~((d2 < 2.2 * hw[k][:, None] + 1.3 * ha[near][None]) & (al < 14)).any(1)
            if not k.any():
                continue
            out.append((np.full(k.sum(), r), tt[k], uv[k], np.c_[-d[k, 1], d[k, 0]],
                        self.radius * np.exp(P.lf[i]) / p[k, 2]))
        if not out:
            return None
        return [np.concatenate(z) for z in zip(*out)]

    @staticmethod
    def profile(lab, uv, nn, o):
        q = uv[:, None] + nn[:, None] * o[:, :, None] if o.ndim == 2 else uv[:, None] + nn[:, None] * o[None, :, None]
        return cv2.remap(lab, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR)

    def find(self, P, i, f, lab, clip, win):
        """Sub-pixel offsets of the ropes in one picture. win: how far (metres) the prediction may be off."""
        s = self.samples(P, i, f, clip)
        if s is None:
            return None
        r, t, uv, nn, hw = s
        # one resolution for all: offsets in steps of 1/6 of the half width
        half = int(np.ceil(win / self.radius * 6))
        core, flank = 6, 15                                       # +-1 half width = rope, 1.6-2.5 = its surroundings
        o = np.arange(-half - flank, half + flank + 1) / 6.0
        I = self.profile(lab, uv, nn, o[None] * hw[:, None])
        out = []
        for q in np.unique(r):
            k = np.flatnonzero(r == q)
            if len(k) < 4:
                continue
            # pieces of ~5 neighbouring samples: enough to beat noise, short enough to notice people and labels
            for z in np.array_split(k, max(1, len(k) // 5)):
                if len(z) < 3:
                    continue
                pic = np.median(I[z], 0)                          # (offset, Lab) straightened along the rope
                like = self.likeness(q, pic)
                cs = np.r_[0, np.cumsum(like)]
                j = np.arange(flank, len(o) - flank)
                inner = (cs[j + core + 1] - cs[j - core]) / (2 * core + 1)
                left = (cs[j - 9] - cs[j - flank]) / (flank - 9)
                right = (cs[j + flank + 1] - cs[j + 10]) / (flank - 9)
                sc = inner - np.maximum(left, right)              # must stand out on BOTH sides
                b = int(np.argmax(sc))
                if sc[b] < 0.25 or b == 0 or b == len(sc) - 1:
                    continue
                rival = np.delete(sc, np.s_[max(0, b - 9):b + 10])
                conf = sc[b] - (max(0.0, rival.max()) if len(rival) else 0)
                if conf < 0.1:
                    continue
                # centre between the two flanks of the likelihood (half height), more exact than the peak itself
                a0 = j[b]
                lev = 0.5 * (inner[b] + max(left[b], right[b]))
                e = []
                for sg in (-1, 1):
                    x = a0
                    while 0 < x < len(o) - 1 and abs(x - a0) < 12 and like[x] > lev:
                        x += sg
                    y0, y1 = like[x - sg], like[x]
                    e.append(x - sg + sg * np.clip((y0 - lev) / max(y0 - y1, 1e-6), 0, 1))
                if not 0.65 < (e[1] - e[0]) / (2 * core) < 1.4:   # not as thick as a rope
                    continue
                off = np.interp((e[0] + e[1]) / 2, np.arange(len(o)), o)
                m = z[len(z) // 2]
                h = hw[m]
                out.append((i, q, t[m], *(uv[m] + nn[m] * off * h), *nn[m], min(1.0, conf / 0.4), h, off * h))
        return np.array(out) if out else None


def _find_job(job):
    """Rope search in a run of pictures (own process)."""
    P, clip, finder, win, todo = job                             # todo: [(picture, video frame)] in order
    cv2.setNumThreads(1)
    v = cv2.VideoCapture(str(clip.path))
    v.set(cv2.CAP_PROP_POS_FRAMES, todo[0][1])
    at, acc = todo[0][1], []
    for i, f in todo:
        while at < f:
            v.grab()
            at += 1
        ok, im = v.read()
        at += 1
        if ok:
            lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
            q = finder.find(P, i, f, lab, clip, win)
            if q is not None:
                acc.append(q)
    return acc


def find_ropes(P, clip, frames, finder, win, pool=None):
    """All ropes in the pictures `frames` (video frame of every picture of P); win = search distance in metres."""
    L = Problem(P.n, P.w, P.h, P.half)                           # the camera without the tracks
    L.R, L.lf, L.g, L.lf_ref = P.R, P.lf, P.g, P.lf_ref
    parts = np.array_split(np.arange(P.n), pool._max_workers * 2 if pool else 1)
    jobs = [(L, clip, finder, win, [(int(i), frames[i]) for i in q]) for q in parts if len(q)]
    acc = [q for part in (pool.map if pool else map)(_find_job, jobs) for q in part]
    a = np.concatenate(acc)
    f, r = a[:, 0].astype(int), a[:, 1].astype(int)
    # a real rope is not a perfect line: its error (8 mm assumed) is shared by all its pieces in a picture, so one rope
    # in one picture never counts for more than 4 independent measurements
    k = np.bincount(16 * f + r, minlength=16 * P.n)[16 * f + r]
    return dict(f=f, r=r, t=a[:, 2], uv=a[:, 3:5], nn=a[:, 5:7], w=a[:, 7] * np.minimum(1, 4 / k),
                sd=np.maximum(1.5, 0.008 / finder.radius * a[:, 8]), hw=a[:, 8], off=a[:, 9])


# ------------------------------------------------------------------------------------------------ canvas
SCALE_SD = 0.04                                                   # how well "half" is known when the clip file gives no scale_sd
RULE = np.array([1.372, 1.067, 0.762, 0.457])                     # four ropes 54, 42, 30, 18 inches above the canvas


def canvas_height(P, spec, at):
    """Height of the canvas in the solver's heights (mean rope height = GAUGE), its sd, and what each clue says.

    The ropes do not show the canvas, so it needs one assumption per clue, and the sd says how far to trust it:
      ropes   hung as the rules say (sd 5 cm)
      edge    points on the far edge of the canvas; it lies `apron` (metres, sd) outside the ropes
      marks   painted marks that lie in the middle between far and near ropes (sd 0.3 m)
      heads   top of the head of an upright man of known height; only sharp when the camera is about as high as the
              head, because his depth in the ring is not known (sd: posture 5 cm, size of the ring, depth 1.5 m)"""
    clues = {"ropes": (float(np.mean(P.heights - RULE)), 0.05)}

    def height(i, uv, z):                                         # where the rays reach depth z
        d = P.rays(np.full(len(uv), i), np.array(uv, float))
        s = (z - P.C[2]) / d[:, 2]
        return float(np.mean(P.C[1] + s * d[:, 1])), float(np.mean(np.abs(d[:, 1] / d[:, 2])))
    apron, apron_sd = spec.get("apron", [0.61, 0.15])
    for name, z, zsd in (("edge", -P.half - apron, apron_sd), ("marks", 0.0, 0.3)):
        got = [height(at[int(f)], uv, z) for f, uv in spec.get("canvas", {}).get(name, {}).items() if int(f) in at]
        if got:
            h, slope = np.array(got).T
            clues[name] = (float(h.mean()), float(np.hypot(slope.mean() * zsd, max(0.01, h.std()))))
    got = [(height(at[int(f)], [q[:2]], 0.0), q[2]) for f, q in spec.get("canvas", {}).get("heads", {}).items()
           if int(f) in at]
    if got:
        h = np.array([a - m for (a, _), m in got])
        clues["heads"] = (float(h.mean()), float(np.sqrt(0.05 ** 2 + (spec.get("scale_sd", SCALE_SD) * got[0][1]) ** 2
                                                         + (1.5 * np.mean([b for (_, b), _ in got])) ** 2)))
    h, sd = np.array(list(clues.values())).T
    w = sd ** -2.0
    m = (h * w).sum() / w.sum()
    return float(m), float(max(w.sum() ** -0.5, abs(h - m).max() / 2)), clues


# ------------------------------------------------------------------------------------------------ the whole clip
ROPE_SPAN = 0.914, 0.04                                           # top to lowest rope: 3 x 12 inches; sd


def _span_job(job):
    """Top-to-lowest rope distance and camera distance the picture alone asks for; block: eighth of the shot left out."""
    Q, block = job
    if block is not None:
        keep = np.arange(Q.n) * 8 // Q.n != block
        k = keep[Q.tf]
        k &= np.bincount(Q.tj[k], minlength=len(Q.D))[Q.tj] >= 2
        u, j = np.unique(Q.tj[k], return_inverse=True)
        Q.tf, Q.tuv, Q.tj, Q.D = Q.tf[k], Q.tuv[k], j, Q.D[u]
        Q.rope = {a: b[keep[Q.rope["f"]]] for a, b in Q.rope.items()}
    Q.solve(iters=30, c_track=3)
    return Q.heights[0] - Q.heights[3], Q.C[2]


def jackknife(x):
    return float(np.sqrt((len(x) - 1) / len(x) * ((x - x.mean()) ** 2).sum()))


def rope_span(Q, spec, pool, log):
    """Ring size : rope distance is the weak spot of a camera that only turns: focal and distance follow it at almost
    no cost. So: what the picture alone says (with its true error, from leaving out each eighth of the shot in turn;
    the solver's own error is several times too small because errors of neighbouring frames are alike), combined with
    what is known about ropes and ring size. Returns span, sd, what the picture says, its sd, and the eight tries."""
    known, sd = spec.get("rope_span", ROPE_SPAN)
    sd = float(np.hypot(sd, known * spec.get("scale_sd", SCALE_SD)))
    Q.span = None
    got = np.array(list(pool.map(_span_job, [(Q, b) for b in [None, *range(8)]])))
    free, part = got[0, 0], got[1:]
    err = max(jackknife(part[:, 0]), 0.002)
    w = np.array([sd, err]) ** -2.0
    span = (known * w[0] + free * w[1]) / w.sum()
    log(f"top to lowest rope: known {known:.3f} +- {sd:.3f} m, picture {free:.3f} +- {err:.3f}, used {span:.3f} +- {w.sum() ** -0.5:.3f}")
    return float(span), float(w.sum() ** -0.5), float(free), err, part


def solve_clip(clip, spec, hold=(), workers=7, log=print):
    """Camera of every frame of one shot. hold: video frames whose ropes are left out (to measure the error there).
    Returns the solved Problem, its frames, {repeated frame: frame it repeats}."""
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()

    def say(text):
        log(f"[{time.time() - t0:5.0f} s] {text}")
    c = Clip(clip, spec)
    frames, dup, obs, grey = follow(c, log=say)
    P = Problem(len(frames), c.w, c.h, spec["half"])
    start(P, spec, frames, obs)
    P.lf_ref = float(np.median(P.lf))
    P.span = spec.get("rope_span", ROPE_SPAN)[0], 1e-4            # held at what is known until rope_span() below
    step = max(1, round(P.n / 300))                               # shared unknowns: about 300 pictures are enough
    Q = P.thin(step)
    Q.solve(iters=10, track_sd=3, c_track=3)
    P.fill(Q)
    distant_matches(P, grey, c, frames, log=say)
    del grey
    P.lens_sd = (1e-3, 1e-3, 0.05, 0.05)                          # radial distortion is needed, the centre is not
    for sd in (2, 1, 0.7):
        Q = P.thin(step)
        Q.solve(iters=12, track_sd=sd, c_track=3)
        P.fill(Q)
    say(f"tracks solved: position {P.C.round(2)}")
    finder = RopeFinder(spec)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")            # for the helper processes started now
    with ProcessPoolExecutor(workers) as pool:
        for win in (0.05, 0.035):
            Q = P.thin(step)
            Q.rope = drop(find_ropes(Q, c, [frames[i] for i in Q.idx], finder, win, pool), Q.idx, frames, hold)
            Q.solve(c_track=3)
            P.fill(Q)
            say(f"ropes within {win * 100:.1f} cm: position {P.C.round(2)}")
        P.span_found = rope_span(Q, spec, pool, say)
        Q.span = P.span = P.span_found[0], 1e-4
        Q.solve(c_track=3)
        P.fill(Q)
        P.rope = drop(find_ropes(P, c, frames, finder, 0.025, pool), np.arange(P.n), frames, hold)
    P.solve(iters=20, c_track=3, cov=True)
    say(f"all pictures solved{'' if P.converged else ' (NOT CONVERGED)'}: position {P.C.round(2)}, rope heights {P.heights.round(3)}")
    return P, frames, dup


def weak_modes(P):
    """The two ways the whole camera can move while the pictures hardly change, each for 1 sd:
      0  rope distance larger (ring size : rope distance)
      1  camera farther away and focal longer, at the same rope distance
    Per frame (2, n, 4): turn about the camera axes, focal; and shared unknowns (2, NG)."""
    _, sd, _, _, part = P.span_found
    s = 1 / P.span[1] ** 2                                        # answer of the solution to a shift of the held value
    f0, g0 = s * (P.cov_fg[:, :, 3] - P.cov_fg[:, :, 6]), s * (P.cov_g[:, 3] - P.cov_g[:, 6])
    far = jackknife(part[:, 1] - g0[2] * part[:, 0])              # what is not explained by the rope distance
    f1, g1 = P.cov_fg[:, :, 2] / P.cov_g[2, 2], P.cov_g[:, 2] / P.cov_g[2, 2]
    return np.stack([sd * f0, far * f1]), np.stack([sd * g0, far * g1])


def drop(q, idx, frames, hold):
    """Leave out the ropes of some video frames."""
    if not len(hold):
        return q
    k = ~np.isin(np.array(frames)[idx][q["f"]], list(hold))
    return {a: b[k] for a, b in q.items()}


def frame_sd(P):
    """Error (px, 1 sd) of a point in the ring seen in the middle of the picture, per picture."""
    f = np.arange(P.n)
    p = np.tile([0.0, 0.0, np.linalg.norm(P.C)], (P.n, 1))
    J, A, _ = P._jac(f, p)
    B = -J @ P.R
    V = (A @ P.cov @ A.transpose(0, 2, 1) + B @ P.cov_g[:3, :3] @ B.transpose(0, 2, 1)
         + A @ P.cov_fg[:, :, :3] @ B.transpose(0, 2, 1) + (A @ P.cov_fg[:, :, :3] @ B.transpose(0, 2, 1)).transpose(0, 2, 1))
    return np.sqrt(np.trace(V, axis1=1, axis2=2) / 2)


SD_SCALE, SD_FLOOR, SD_MAX = 2.0, 1.5, 12.0                       # see README: from ropes left out of the solve


def save(clip, spec, P, frames, dup, log=print):
    at = {f: i for i, f in enumerate(frames)}
    at.update({f: at[g] for f, g in dup.items()})
    y0, y_sd, clues = canvas_height(P, spec, at)
    c = Clip(clip, spec)
    N = c.total
    src = np.full(N, -1)
    src[list(at)] = list(at.values())
    sd = np.hypot(SD_SCALE * frame_sd(P), SD_FLOOR)
    ok = src >= 0
    ok[ok] = sd[src[ok]] < SD_MAX
    K, R = np.full((N, 3, 3), np.nan), np.full((N, 3, 3), np.nan)
    k, e = np.full(N, np.nan), np.full(N, np.nan)
    i = src[ok]
    K[ok] = np.eye(3)
    K[ok, 0, 0] = K[ok, 1, 1] = np.exp(P.lf[i])
    K[ok, 0, 2], K[ok, 1, 2] = P.cc + P.g[25:27]
    R[ok], k[ok], e[ok] = P.R[i], P._k(i), sd[i]
    C = P.C - [0, y0, 0]
    mf, mg = weak_modes(P)
    m0 = mg[:, 3:7].mean(1)                                       # the canvas stays 0
    mode_turn, mode_focal, mode_k = np.full((2, N, 3), np.nan), np.full((2, N), np.nan), np.full((2, N), np.nan)
    mode_turn[:, ok], mode_focal[:, ok] = mf[:, i, :3], mf[:, i, 3]
    mode_k[:, ok] = mg[:, 27:28] + (mg[:, 28:29] * (P.lf[i] - P.lf_ref) + P.g[28] * mf[:, i, 3]) / np.log(2)
    mode_C = mg[:, :3] - m0[:, None] * [0, 1, 0]
    out = c.dir / "camera_v2.npz"
    tmp = out.with_name("camera_v2.tmp.npz")                      # others may be reading the old file
    np.savez_compressed(tmp, valid=ok, K=K, R=R, C=C, k=k, sd_px=e, sd_cm=100 * e / K[:, 0, 0] * np.linalg.norm(C),
                        repeats=np.array([dup.get(f, f) for f in range(N)]), half=P.half, rope_heights=P.heights - y0,
                        rope_sag=P.g[9:25], canvas_sd=y_sd, scale_sd=spec.get("scale_sd", SCALE_SD),
                        size=np.array([P.w, P.h]), fps=c.fps,
                        span=np.array(P.span_found[:4]), mode_turn=mode_turn, mode_focal=mode_focal, mode_k=mode_k,
                        mode_C=mode_C, mode_rope_heights=mg[:, 3:7] - m0[:, None], mode_rope_sag=mg[:, 9:25])
    os.replace(tmp, out)
    for m, name in enumerate(("rope distance", "camera distance")):
        log(f"free direction {name}, 1 sd: focal {np.nanmedian(mode_focal[m]) * 100:+.1f} %, position {mode_C[m].round(3)} m")
    log(f"canvas {y0 * 100:+.1f} cm +- {y_sd * 100:.1f} ("
        + ", ".join(f"{a} {b * 100:+.1f} +- {s * 100:.1f}" for a, (b, s) in clues.items()) + ")")
    log(f"{ok.sum()} of {N} frames known -> {out}")
    return out


class Camera:
    """The saved camera of a clip. cam = Camera(clip); cam.project(frame, X (N,3) metres) -> pixels (N,2)."""

    def __init__(self, clip):
        z = np.load(ROOT / "out" / clip / "camera_v2.npz")
        self.__dict__.update({a: z[a] for a in z.files})

    def moved(self, a, b=0.0):
        """The same camera moved by a and b sd along its two free directions (`weak_modes`)."""
        c, ok = copy.copy(self), self.valid
        w = np.array([a, b], float)
        c.R, c.K = self.R.copy(), self.K.copy()
        c.R[ok] = expm(np.einsum("m,mni->ni", w, self.mode_turn[:, ok])) @ self.R[ok]
        c.K[ok, :2, :2] /= (1 - w @ self.mode_focal[:, ok])[:, None, None]
        c.k, c.C = self.k + w @ self.mode_k, self.C + w @ self.mode_C
        c.rope_heights, c.rope_sag = self.rope_heights + w @ self.mode_rope_heights, self.rope_sag + w @ self.mode_rope_sag
        return c

    def project(self, f, X):
        p = (np.asarray(X, float) - self.C) @ self.R[f].T
        q = self.K[f, 0, 0] * p[:, :2] / p[:, 2:]
        r2 = (q ** 2).sum(1, keepdims=True) / (self.size[0] / 2) ** 2
        return self.K[f, :2, 2] + q * (1 + self.k[f] * r2)

    def rays(self, f, uv):
        """Unit directions in ring coordinates of pixels (N,2); a point on the ray is C + s * direction."""
        q0 = np.asarray(uv, float) - self.K[f, :2, 2]
        q = q0
        for _ in range(5):
            q = q0 / (1 + self.k[f] * (q ** 2).sum(1, keepdims=True) / (self.size[0] / 2) ** 2)
        d = np.c_[q / self.K[f, 0, 0], np.ones(len(q))] @ self.R[f]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def rope(self, side, i, n=200):
        """Points along rope i (0 = top) of side F, R, N or L, with its sag."""
        a, b = (np.array(CORNERS[c], float) * self.half for c in ENDS[side])
        t = np.linspace(0, 1, n)[:, None]
        xz = a + (b - a) * t
        y = self.rope_heights[i] - 4 * t * (1 - t) * self.rope_sag[ROPES.index((side, i))]
        return np.c_[xz[:, 0], y, xz[:, 1]]

    def draw(self, f, im):
        """Ropes and the canvas square between them, over a picture."""
        colour = {"F": (0, 255, 0), "R": (0, 200, 255), "N": (0, 255, 255), "L": (255, 0, 255)}
        h = self.half
        sq = np.array([[-h, 0, -h], [h, 0, -h], [h, 0, h], [-h, 0, h], [-h, 0, -h]])
        lines = [(self.rope(s, i), colour[s]) for s, i in ROPES]
        lines += [(np.linspace(a, b, 100), (255, 255, 0)) for a, b in zip(sq, sq[1:])]
        for X, c in lines:
            uv = np.clip(self.project(f, X), -9999, 9999)
            cv2.polylines(im, [np.round(uv * 16).astype(np.int32)], False, c, 1, cv2.LINE_AA, 4)
        return im


def overlay(clip, frames, path):
    cam, v, pics = Camera(clip), cv2.VideoCapture(str(ROOT / "out" / clip / "video.mp4")), []
    for f in frames:
        v.set(cv2.CAP_PROP_POS_FRAMES, f)
        im = v.read()[1]
        known = cam.valid[f]
        if known:
            cam.draw(f, im)
        cv2.putText(im, f"frame {f}  " + (f"+-{cam.sd_px[f]:.1f} px" if known else "unknown"), (20, 50), 0, 1.4,
                    (0, 255, 0), 3)
        pics.append(cv2.resize(im, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    pics += [np.zeros_like(pics[0])] * (len(pics) % 2)
    cv2.imwrite(str(path), np.vstack([np.hstack(pics[i:i + 2]) for i in range(0, len(pics), 2)]))


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("clip")
    a.add_argument("--overlay", help="only draw the saved camera over some frames into this picture")
    a.add_argument("--frames", default="", help="frames for --overlay, e.g. 90,210,420")
    a = a.parse_args()
    if a.overlay:
        return overlay(a.clip, [int(f) for f in a.frames.split(",")], a.overlay)
    spec = json.loads((ROOT / "core" / "anchors" / f"{a.clip}.json").read_text(encoding="utf-8"))
    save(a.clip, spec, *solve_clip(a.clip, spec))


if __name__ == "__main__":
    main()
