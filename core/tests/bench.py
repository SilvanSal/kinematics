"""The fit against known truth: pictures of two rendered fighters, with the real errors of SAM 3D Body and YOLO on them.

    python -m core.tests.bench [1 2 A B C D E G] [--set '{"pose": 2}'] [--cpu]

Clips 1 (from Tyson) and 2 (from Ali) are the old ones, A, C (Tyson) and B (Ali) the new ones of core.tests.make_clips. Errors in cm as "beside the view / along the view".
Settings may be chosen on clip 1 only. Caution with 1 and 2: their true poses come from an earlier fit with a rotation mistake, their
feet hang up to 10 cm above the canvas; do not judge foot and tilt terms here.
"""
import argparse
import json
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import torch

from core.body import HIPS, P, ROOT, load_model, pick
sys.path.insert(0, str(ROOT / "third_party" / "sam-3d-body"))
from core.fit import ShotFit                                                    # noqa: E402
from core.init import View, fighter_from_sam                                    # noqa: E402
from core.run import Pipeline, load_eyes                                        # noqa: E402

GROUPS = {k: [P[i] for i in v.split()] for k, v in dict(
    pelvis="l_hip r_hip", head="nose l_ear r_ear", shoulder="l_shoulder r_shoulder", elbow="l_elbow r_elbow",
    wrist="l_wrist r_wrist", fist="l_fist r_fist", knee="l_knee r_knee",
    foot="l_big_toe l_heel r_big_toe r_heel").items()}
HEIGHT = {1: (1.816, 1.88), 2: (1.816, 1.88)}


def load(number, model):
    z = pickle.loads((ROOT / "out/bench/prototype" / ("syn_in.pkl" if number == 1 else "syn2_in.pkl")).read_bytes())
    grid = np.asarray(z["grid"])
    view = View(z["f"], z["R"], z["C"], (960, 540), (1920, 1080))
    people = [fighter_from_sam(z["raw"]["B", t], z["kp"][t], grid, view, h, model) for t, h in zip((10, 9), HEIGHT[number])]
    known = np.array([int(f) in z["truth"][10] for f in grid])
    truth = np.stack([[pick(z["truth"][t][int(f)]) if o else np.zeros((25, 3)) for f, o in zip(grid, known)]
                      for t in (10, 9)])
    drawn = pickle.loads((ROOT / "out/bench" / ("synth.pkl" if number == 1 else "synth2.pkl")).read_bytes())
    pictures = [dict(image=drawn[int(f)]["img"]) if int(f) in drawn else None for f in grid]
    return SimpleNamespace(time=grid / 60, view=view, people=people, sole=-0.015, truth=truth, known=known, pictures=pictures,
                           frames=grid, fps=60.)


def load_new(name, model):
    z = pickle.loads((ROOT / "out/bench" / f"clip_{name}.pkl").read_bytes())
    cam = np.load(ROOT / "out" / z["clip"] / "camera_v2.npz")
    f = z["frames"]
    modes = (cam["mode_turn"][:, f].transpose(1, 2, 0), cam["mode_focal"][:, f].T, cam["mode_C"])
    view = View(z["f"], z["R"], z["C"], z["c"], (1920, 1080), sd=np.full(len(f), 1.5), canvas_sd=cam["canvas_sd"],
                scale_sd=cam["scale_sd"], half=z["half"], modes=modes)
    people = [fighter_from_sam(z["raw"][a], z["kp"][a], f, view, z["height"][a], model) for a in (0, 1)]
    truth = np.stack([[p["people"][a]["X"] for p in z["pictures"]] for a in (0, 1)])
    glove = np.stack([[p["people"][a]["glove"] for p in z["pictures"]] for a in (0, 1)])
    return SimpleNamespace(time=np.arange(len(f)) / 60 * (1.25 if name in "BDG" else 1), view=view, people=people, sole=.015,
                           truth=truth, known=np.ones(len(f), bool), glove=glove, pictures=z["pictures"],
                           frames=np.arange(len(f)), hits=z["hits"], clip=z["clip"], fps=60.)


def with_prior(shot, other):
    """Error of SAM's joint angles as measured on the OTHER rendered clip, so that no clip judges itself."""
    e = np.load(ROOT / "research/scale/newcore/pose_err.npy")[(0, 1) if other == 1 else (2, 3), :]
    for p in shot.people:
        p["prior"] = dict(pose_sd=np.sqrt(e[0] ** 2 + .03 ** 2), pose_mean=e[1])
    return shot


def errors(shot, X, relative=True, mask=None):
    """(A,T,K,3) cm in camera axes at the pictures with truth."""
    m = shot.known if mask is None else shot.known & mask
    rel = (lambda v: v - v[:, :, HIPS].mean(2, keepdims=True)) if relative else (lambda v: v)
    return np.einsum("tij,atkj->atki", shot.view.R, rel(X) - rel(shot.truth))[:, m] * 100


def table(shot, X, relative=True, mask=None):
    E = errors(shot, X, relative, mask)
    line, mean = [], []
    for name, k in GROUPS.items():
        e = E[:, :, k]
        line.append(f"{name} {np.linalg.norm(e[..., :2], axis=-1).mean():.1f}/{np.abs(e[..., 2]).mean():.1f}")
        mean.append(np.linalg.norm(e, axis=-1).mean())
    return f"{np.mean(mean[1:] if relative else mean):5.1f} | " + " ".join(line)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("clips", nargs="*", default=["1", "2"])
    a.add_argument("--set", action="append", default=[])
    a.add_argument("--prior", action="store_true")
    a.add_argument("--cpu", action="store_true")
    a.add_argument("--full", action="store_true", help="with the detector and the self-check, as in core.fit")
    a = a.parse_args()
    model, eyes = load_model(), load_eyes() if a.full else None
    for n in a.clips:
        shot = load(int(n), model) if n in "12" else load_new(n, model)
        if a.prior:
            with_prior(shot, 3 - int(n) if n in "12" else 2)
        if a.full:
            pipe = Pipeline(shot, model, eyes).run()
            X = pipe.fit.points(pipe.fit.x, pipe.fit.s).view(pipe.fit.T, 2, -1, 3).transpose(0, 1).cpu().numpy()
            print(f"clip {n} full, relative {table(shot, X)}\n        in the ring  {table(shot, X, False)}\n        {pipe.seconds}", flush=True)
            continue
        for i, text in enumerate(a.set or ["{}"]):
            fit = ShotFit(shot, model, "cpu" if a.cpu else "cuda", **json.loads(text))
            X = lambda: fit.points(fit.x, fit.s).view(fit.T, fit.A, -1, 3).transpose(0, 1).cpu().numpy()
            if not i:
                print(f"clip {n} start      ", table(shot, X()))
            fit.run()
            print(f"clip {n} {text} {fit.seconds:.1f} s\n   body relative ", table(shot, X()), "\n   in the ring   ",
                  table(shot, X(), False), "\n   size", fit.s[:-3].view(2, -1)[:, 28].tolist(), "canvas, camera", fit.s[-3:].tolist(),
                  flush=True)


if __name__ == "__main__":
    main()
