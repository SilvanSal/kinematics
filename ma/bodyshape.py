"""Body shape from the fighter's published measurements (tale of the tape), not from the picture.

SAM 3D Body guesses the build from pixels; on broadcast footage (baggy trunks, blur, arms in front of the torso)
it guesses soft, untrained bodies. Boxing publishes the real numbers before big fights: weight, chest, waist,
biceps, forearm, thigh, calf, neck. We fit MHR's 45 identity (soft-tissue) coefficients so that the body, at the
fighter's real height, has those girths and that weight. Bone lengths stay with the skeleton fitted to the video.

Girths are measured on the mesh like a tape: the convex outline (a tape spans hollows) of a thin slice across the
body part - chest at nipple height, waist = narrowest torso slice, biceps / forearm / thigh / calf = widest slice
across the bone, neck = middle of the neck. Weight = mesh volume x body density.

Where a fight only published weight (older fights), the girths are estimated as ratio x sqrt(weight / height)
(cross-section scales with weight per height), with the ratios taken from the fighters in data/tale_of_tape.json
that have full measurements.
"""
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TAPE = ROOT / "data" / "tale_of_tape.json"
MHR_PY = ROOT / ".venv-mhr" / "Scripts" / "python.exe"
IN, LB = 2.54, 0.45359237
DENSITY = 1.04          # kg/L, whole body incl. lung air (lean athlete ~1.07 tissue)
GIRTHS = ("chest", "waist", "biceps", "forearm", "thigh", "calf", "neck")
WEIGHTS = {"chest": 1.0, "waist": 1.5, "biceps": 0.7, "forearm": 0.5, "thigh": 0.8, "calf": 0.5, "neck": 0.5}
BICEPS_RELAXED = 0.94  # relaxed / flexed upper-arm girth (trained men: flexed ~2-3 cm larger)
REG = 0.02              # pull toward the average body (keeps the shape plausible)


# ---------------------------------------------------------------- published numbers
def _key(name):
    return (name or "").strip().lower()


def _metric(d):
    out = {}
    for k, v in d.items():
        if v is None:
            continue
        if k.endswith("_in"):
            out[k[:-3] + "_cm"] = v * IN
        elif k == "weight_lb":
            out["weight_kg"] = v * LB
        else:
            out[k] = v
    return out


def _fights():
    return json.loads(TAPE.read_text(encoding="utf-8"))["fights"] if TAPE.exists() else []


def tape_for(name, clip=None, other=None):
    """Published measurements of one fighter: the fight tied to this clip, else a fight against `other`, else the
    latest fight with his weight. Returns (dict in cm / kg, fight entry) or (None, None)."""
    k, o = _key(name), _key(other)
    fights = [f for f in _fights() if k in f["fighters"]]
    pick = next((f for f in fights if clip and clip in f.get("clips", [])), None)
    pick = pick or next((f for f in sorted(fights, key=lambda f: f.get("date", ""), reverse=True)
                         if o and o in f["fighters"]), None)
    pick = pick or next(iter(sorted(fights, key=lambda f: f.get("date", ""), reverse=True)), None)
    if not pick:
        return None, None
    return _metric(pick["fighters"][k]), pick


def girth_ratios():
    """girth / sqrt(weight_kg / height_m) of every fighter with full published measurements."""
    rows = {g: [] for g in GIRTHS}
    for f in _fights():
        for d in f["fighters"].values():
            m = _metric(d)
            if "weight_kg" not in m or "height_cm" not in m:
                continue
            q = np.sqrt(m["weight_kg"] / (m["height_cm"] / 100))
            for g in GIRTHS:
                if f"{g}_cm" in m:
                    rows[g].append(m[f"{g}_cm"] / q)
    return {g: float(np.mean(v)) for g, v in rows.items() if v}


def targets(height_m, tape):
    """Girth (cm) and weight (kg) targets; missing girths from the ratios."""
    t = {"weight_kg": tape.get("weight_kg")}
    if t["weight_kg"] is None:
        return None
    q = np.sqrt(t["weight_kg"] / height_m)
    r = girth_ratios()
    for g in GIRTHS:
        t[g] = tape.get(f"{g}_cm") or (r[g] * q if g in r else None)
    if t.get("biceps"):
        t["biceps"] *= BICEPS_RELAXED      # the tape is taken flexed, the dummy's arm is relaxed
    t["measured"] = [g for g in GIRTHS if tape.get(f"{g}_cm")]
    return t


# ---------------------------------------------------------------- measuring the mesh
def _perimeter(p2):
    """Perimeter of the convex outline (a tape spans hollows); monotone-chain hull."""
    if len(p2) < 4:
        return 0.0
    pts = p2[np.lexsort((p2[:, 1], p2[:, 0]))].tolist()

    def half(ps):
        h = []
        for p in ps:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]

    q = np.array(half(pts) + half(pts[::-1]))
    return float(np.linalg.norm(q - np.roll(q, 1, 0), axis=1).sum())


def _frame(axis):
    a = axis / np.linalg.norm(axis)
    u = np.cross(a, [0, 0, 1.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(a, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    return a, u, np.cross(a, u)


class Tape:
    """Fixed vertex slices on one person's basis (same topology for every shape)."""

    def __init__(self, basis):
        self.b = basis
        names = [str(n) for n in basis["joint_names"]]
        J = basis["joints"]
        jid = {n: i for i, n in enumerate(names)}
        dom = basis["dominant"]
        V = basis["base"]
        self.height0 = float(np.ptp(V[:, 1]))
        arm = {i for i, n in enumerate(names) if any(k in n for k in ("uparm", "lowarm", "wrist", "index", "middle",
                                                                     "ring", "pinky", "thumb"))}
        leg = {i for i, n in enumerate(names) if any(k in n for k in ("upleg", "lowleg", "foot", "talo", "subtalar",
                                                                     "tarsal", "ball", "toe"))}
        torso = np.array([d not in arm and d not in leg for d in dom])
        ymin = V[:, 1].min()
        H = self.height0
        self.slices = {}

        f = basis["faces"]
        e = np.unique(np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1), axis=0)
        self.edges = e

        def band(mask, origin, axis, fracs, length, mode):
            a, u, w = _frame(axis)
            ek = mask[e[:, 0]] | mask[e[:, 1]]
            return {"edges": e[ek], "planes": [(origin + a * fr * length, a) for fr in fracs], "u": u, "w": w,
                    "mode": mode}

        up = np.array([0, 1.0, 0])
        bottom = np.array([0, ymin, 0])
        self.slices["chest"] = band(torso, bottom, up, [0.72], H, "max")
        self.slices["waist"] = band(torso, bottom, up, np.linspace(0.58, 0.63, 6), H, "min")
        self.slices["neck"] = band(np.isin(dom, [i for i, n in enumerate(names) if n.startswith("c_neck")]), J[jid["c_neck"]], J[jid["c_head"]] - J[jid["c_neck"]],
                                   np.linspace(0.3, 0.8, 6),
                                   float(np.linalg.norm(J[jid["c_head"]] - J[jid["c_neck"]])), "min")
        for side in "lr":
            for g, j0, j1, fr in (("biceps", "uparm", "lowarm", np.linspace(0.45, 0.6, 4)),
                                  ("forearm", "lowarm", "wrist", np.linspace(0.1, 0.45, 5)),
                                  ("thigh", "upleg", "lowleg", np.linspace(0.15, 0.35, 5)),
                                  ("calf", "lowleg", "foot", np.linspace(0.15, 0.5, 6))):
                a0, a1 = J[jid[f"{side}_{j0}"]], J[jid[f"{side}_{j1}"]]
                limb = np.isin(dom, [i for i, n in enumerate(names) if n.startswith(f"{side}_{j0}")])
                self.slices[f"{g}_{side}"] = band(limb, a0, a1 - a0, fr, float(np.linalg.norm(a1 - a0)), "max")

    def mesh(self, c):
        if not hasattr(self, "_M"):
            self._M = self.b["vecs"].reshape(len(self.b["vecs"]), -1)
        return self.b["base"] + (np.asarray(c, float) @ self._M).reshape(-1, 3)

    def measure(self, c):
        V = self.mesh(c)
        out = {"height": float(np.ptp(V[:, 1]))}
        f = self.b["faces"]
        a, b_, c_ = V[f[:, 0]], V[f[:, 1]], V[f[:, 2]]
        out["volume_l"] = abs(np.einsum("ij,ij->i", a, np.cross(b_, c_)).sum() / 6.0) / 1000.0
        for name, s in self.slices.items():
            ps, ns = [], []
            for c0, a in s["planes"]:
                e = s["edges"]
                d0, d1 = (V[e[:, 0]] - c0) @ a, (V[e[:, 1]] - c0) @ a
                x = d0 * d1 < 0
                if x.sum() < 6:
                    continue
                t = (d0[x] / (d0[x] - d1[x]))[:, None]
                P = V[e[x, 0]] + t * (V[e[x, 1]] - V[e[x, 0]])
                ps.append(_perimeter(np.c_[P @ s["u"], P @ s["w"]]))
                ns.append(int(x.sum()))
            ps = [p for p, n in zip(ps, ns) if n >= 0.6 * max(ns)]    # drop slices that only graze the part
            out[name] = (max if s["mode"] == "max" else min)(ps) if ps else np.nan
        for g in ("biceps", "forearm", "thigh", "calf"):
            out[g] = 0.5 * (out.pop(f"{g}_l") + out.pop(f"{g}_r"))
        return out

    def real(self, c, height_m):
        """Measurements scaled to the fighter's real height (cm, kg)."""
        m = self.measure(c)
        k = height_m * 100 / m["height"]
        r = {g: m[g] * k for g in GIRTHS}
        r["weight_kg"] = m["volume_l"] * k ** 3 * DENSITY
        return r


def fit(basis, height_m, tgt, start=None):
    """45 identity coefficients matching the targets; returns (coeffs, before, after)."""
    from scipy.optimize import least_squares
    tp = Tape(basis)
    gs = [g for g in GIRTHS if tgt.get(g)]

    def res(c):
        r = tp.real(c, height_m)
        e = [WEIGHTS[g] * (r[g] - tgt[g]) / tgt[g] for g in gs]
        e.append(2.0 * (r["weight_kg"] - tgt["weight_kg"]) / tgt["weight_kg"])
        return np.r_[e, REG * c]

    c0 = np.zeros(45) if start is None else np.clip(np.asarray(start, float), -2.5, 2.5)
    sol = least_squares(res, c0, bounds=(-3, 3), diff_step=1e-3, max_nfev=60)
    return sol.x, tp.real(c0, height_m), tp.real(sol.x, height_m)


def basis_for(mhr_params, work):
    """Run tools/mhr_basis.py (MHR env) for this person's bone scales."""
    work = Path(work)
    src = work.with_name(work.stem + "_in.npz")
    np.savez(src, model_parameters=np.asarray(mhr_params, np.float32))
    r = subprocess.run([str(MHR_PY), str(ROOT / "tools" / "mhr_basis.py"), str(src), str(work)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])
    return dict(np.load(work))


def identity_for(person_sk, name, height_m, clip=None, other=None, work=None):
    """Fitted identity coefficients for one fighter, or None (no published weight) -> caller keeps SAM's."""
    if not name:
        return None, None
    tape, fight = tape_for(name, clip, other)
    if not tape:
        return None, None
    height_m = height_m or (tape.get("height_cm", 0) / 100) or None
    if not height_m:
        return None, None
    tgt = targets(height_m, tape)
    if not tgt:
        return None, None
    basis = basis_for(person_sk["mhr_params"], work)
    c, _, after = fit(basis, height_m, tgt)
    before = Tape(basis).real(np.asarray(person_sk["shape"], float).reshape(-1)[:45], height_m)
    info = {"fight": fight["fight"], "source": fight["source"], "measured": tgt["measured"],
            "target": {k: round(float(v), 1) for k, v in tgt.items() if isinstance(v, (int, float)) and v},
            "sam": {k: round(float(v), 1) for k, v in before.items()},
            "fitted": {k: round(float(v), 1) for k, v in after.items()}}
    return c.astype(np.float32), info
