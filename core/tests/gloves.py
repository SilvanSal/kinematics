"""Glove error on the rendered test clips, and whether the automatic check finds the errors.

    python -m core.tests.gloves [A B C] [--net file]        error beside the view, cm; clear / partly covered / hidden gloves
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from core.body import P, ROOT, load_model
sys.path.insert(0, str(ROOT / "third_party" / "sam-3d-body"))
from core.detect import WEIGHTS                                                 # noqa: E402
from core import evidence as ev                                                   # noqa: E402
from core.run import Pipeline, load_eyes                                        # noqa: E402
from core.tests.bench import load_new, table                                    # noqa: E402

FISTS = [P["r_fist"], P["l_fist"]]


def line(name, e, share):
    """e (A,T,2) cm, share (A,T,2) visible part of the glove."""
    out = [f"{name:22s}"]
    for lo, hi, n in ((.7, 2, "clear"), (.25, .7, "partly"), (-1, .25, "hidden")):
        m = (share > lo) & (share <= hi)
        if m.any():
            v = e[m]
            out.append(f"{n} n={m.sum()} median {np.median(v):.1f} mean {v.mean():.1f} >12cm {100 * (v > 12).mean():.0f}%")
    return " | ".join(out)


def arms(shot, pipe, full, now, sam, share, out):
    """Collects per arm and picture: is it covered by or crossing the other fighter, the errors of elbow and glove, the
    verdict on the whole arm; and per pair of hands whether both were put on one glove."""
    hands = [(a, s) for a in (0, 1) for s in "rl"]
    err = lambda uv, a, j: np.linalg.norm(uv[a][:, P[j]] - full[a][:, P[j]], axis=-1) * pipe.mpp[a] * 100
    for a, s in hands:
        i = "rl".index(s)
        line = np.concatenate([np.linspace(full[a][:, P[s + "_elbow"]], full[a][:, P[s + "_fist"]], 5)])        # forearm + glove
        other = np.concatenate([full[1 - a][:, None, [P["nose"]]], np.stack([np.linspace(
            full[1 - a][:, P[f"{b}_{x}"]], full[1 - a][:, P[f"{b}_{y}"]], 5, axis=1) for b in "rl"
            for x, y in (("shoulder", "elbow"), ("elbow", "fist"), ("shoulder", "hip"))], 1)[:, :].reshape(len(full[a]), 1, -1, 2)], 2)
        gap = np.linalg.norm(line.transpose(1, 0, 2)[:, :, None] - other, axis=-1).min((1, 2)) * pipe.mpp[a] * 100
        out["arm"].append(np.stack([(gap < 12) | (share[a, :, i] < .7), err(sam, a, s + "_elbow"), err(now, a, s + "_elbow"),
                                    err(sam, a, s + "_fist"), err(now, a, s + "_fist"), pipe.report[a][s + "_arm"]["verdict"]], 1))
    for x in range(4):
        for y in range(x):
            (a, s), (b, t) = hands[x], hands[y]
            gap = lambda uv: np.linalg.norm(uv[a][:, P[s + "_fist"]] - uv[b][:, P[t + "_fist"]], axis=-1) * pipe.mpp[a] * 100
            sure = (pipe.report[a][s + "_fist"]["verdict"] == 0) & (pipe.report[b][t + "_fist"]["verdict"] == 0)
            out["pair"].append(np.stack([gap(full) > 20, gap(sam) < 10, gap(now) < 10, sure], 1))


def arms_text(out):
    q, pair = np.concatenate(out["arm"]), np.concatenate(out["pair"]).astype(bool)
    lines = []
    for name, m in (("free arms", q[:, 0] == 0), ("overlapped arms", q[:, 0] == 1)):
        x = q[m]
        t = lambda k: f"{np.median(x[:, k]):.1f}/{x[:, k].mean():.1f} cm, >12 cm {100 * (x[:, k] > 12).mean():.0f}%"
        wrong = np.maximum(x[:, 2], x[:, 4]) > 12
        v = x[:, 5]
        lines.append(f"{name} n={len(x)}: elbow SAM {t(1)} -> new {t(2)} | glove SAM {t(3)} -> new {t(4)}\n    whole arm wrong {wrong.sum()}, "
                     f"of these found by the check {(wrong & (v > 0)).sum()} (conflict {(wrong & (v == 2)).sum()}, unclear "
                     f"{(wrong & (v == 3)).sum()}, hidden {(wrong & (v == 1)).sum()}); right arms flagged {(~wrong & (v > 0)).sum()} of {(~wrong).sum()}")
    apart = pair[:, 0]
    lines.append(f"two hands put on one glove (truth > 20 cm apart): SAM {pair[apart, 1].sum()}, new {pair[apart, 2].sum()}, of these "
                 f"both called ok {(pair[:, 2] & pair[:, 3] & apart).sum()}, of {apart.sum()} pairs")
    return "\n".join(lines)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("clips", nargs="*", default=["A", "C"])
    a.add_argument("--net", default=str(WEIGHTS))
    a.add_argument("--maps", help="folder that keeps the maps, so that later runs need no graphics card")
    a.add_argument("--set", default="{}")
    a.add_argument("--cpu", action="store_true")
    a = a.parse_args()
    model, eyes = load_model(), None
    settings = dict(json.loads(a.set), **(dict(device="cpu") if a.cpu else {}))
    whole = dict(arm=[], pair=[])
    everything, limbs = [], {"elbow": [], "knee": [], "ankle": []}
    for n in a.clips:
        shot = load_new(n, model)
        kept = Path(a.maps or ".") / f"maps_{Path(a.net).stem}_{n}.pkl"
        maps = pickle.loads(kept.read_bytes()) if a.maps and kept.exists() else None
        if maps is None and eyes is None:
            eyes = load_eyes(a.net)
        pipe = Pipeline(shot, model, eyes, maps, **settings).run()
        if a.maps and maps is None:
            kept.write_bytes(pickle.dumps(pipe.maps))
        true = shot.view.project(shot.truth.transpose(1, 0, 2, 3)).transpose(1, 0, 2, 3)[:, :, FISTS]
        err = lambda uv: np.linalg.norm(uv - true, axis=-1) * pipe.mpp[:, :, None] * 100
        sam = np.stack([p["seen"]["sam"][0][:, FISTS] for p in shot.people])
        rows = {"SAM": err(sam), "first fit (SAM+YOLO)": err(pipe.first[:, :, FISTS]),
                "net, best peak": err(pipe.maps.place[:, :, FISTS, 0]),
                "net, best of 4": np.min([err(pipe.maps.place[:, :, FISTS, k]) for k in range(4)], 0),
                "followed": err(np.stack([f["uv"][:, FISTS] for f in pipe.found])),
                "new fit": err(pipe.picture(pipe.fit)[:, :, FISTS])}
        share = shot.glove
        print(f"--- clip {n}: {pipe.seconds} s, verdicts [ok hidden conflict unclear] {pipe.count0} -> {pipe.count()}"
              f"\n    repairs {pipe.repairs}")
        for k, e in rows.items():
            print(line(k, e, share))
        full = shot.view.project(shot.truth.transpose(1, 0, 2, 3)).transpose(1, 0, 2, 3)
        far = lambda uv, j: np.linalg.norm(uv[:, :, j] - full[:, :, j], axis=-1) * pipe.mpp * 100
        now, sam = pipe.picture(pipe.fit), np.stack([p["seen"]["sam"][0] for p in shot.people])
        arms(shot, pipe, full, now, sam, share, whole)
        for j in [s + "_" + n for n in limbs for s in "rl"]:
            e0, e = far(sam, P[j]), far(now, P[j])
            v = np.stack([r[j]["verdict"] for r in pipe.report])
            limbs[j[2:]].append((e0, e, v))
        X = lambda f: f.points(f.x, f.s).view(f.T, f.A, -1, 3).transpose(0, 1).cpu().numpy()
        print("3D body relative", table(shot, X(pipe.fit)), "\n3D in the ring  ", table(shot, X(pipe.fit), False), flush=True)
        v = np.stack([np.stack([r[s + "_fist"]["verdict"] for s in "rl"], -1) for r in pipe.report])
        everything.append((rows["new fit"], v, share))
    print(arms_text(whole))
    for j, x in limbs.items():
        e0, e, v = (np.concatenate([y[i].reshape(-1) for y in x]) for i in range(3))
        print(f"{j:6s} SAM median {np.median(e0):.1f} mean {e0.mean():.1f} >12cm {100 * (e0 > 12).mean():.0f}% -> new {np.median(e):.1f}"
              f" {e.mean():.1f} {100 * (e > 12).mean():.0f}% | wrong >12 cm flagged (conflict, unclear, hidden) "
              f"{[int(((e > 12) & (v == k)).sum()) for k in (2, 3, 1)]} of {(e > 12).sum()}, right ones "
              f"{[int(((e <= 12) & (v == k)).sum()) for k in (2, 3, 1)]} of {(e <= 12).sum()}")
    e, v, share = (np.concatenate([x[i].reshape(-1) for x in everything]) for i in range(3))
    wrong, seen = e > 12, share > .25
    print("check: of the visible gloves that are wrong by more than 12 cm,", int((wrong & seen & (v >= 1)).sum()), "of",
          int((wrong & seen).sum()), "are flagged; of the right ones", int((~wrong & seen & (v >= 1)).sum()), "of",
          int((~wrong & seen).sum()), "are flagged")


if __name__ == "__main__":
    main()
