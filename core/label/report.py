"""How exact are human clicks, and how far off are our system, SAM and YOLO on the blind test frames?

    python -m core.label.report [--fit clip=other.npz ...] [--list 10]

Free and overlapped arms separately. Overlapped: the person said the arm is in front of or behind the other man; without
that answer, an arm whose glove, wrist or elbow lies inside the other man's box. Only places marked "seen" are judged; places
a person guessed behind something are shown in their own line. The medians per clip count: frames of one clip are alike.
"""
import argparse

import numpy as np

from core.body import P
from core.label import clips as C
from core.label.store import POINTS, Store, load

JOINTS = dict(glove="fist", wrist="wrist", elbow="elbow")
SHOWN = dict(system="our system", network="own network", sam="SAM", yolo="YOLO")
FAR = 12                                                         # cm: that is beside the glove


def overlapped(q, a, side, box):
    answer = q.arms[a].get(side, {}).get("side")
    if answer:
        return answer != "free"
    uv = q.uv[a, [P[f"{side}_{j}"] for j in JOINTS.values()]]
    b = box[1 - a, q.frame]
    return bool(((uv > b[:2]) & (uv < b[2:])).all(-1).any())


def line(name, e):
    cm = np.array([v[1] for v in e])
    if not len(cm):
        return f"  {name:<13}   no data"
    px = np.array([v[0] for v in e])
    return (f"  {name:<13}{len(cm):4d} arms   median {np.median(px):5.1f} px {np.median(cm):5.1f} cm   "
            f"90 % below {np.percentile(cm, 90):5.1f} cm   more than {FAR} cm off: {100 * (cm > FAR).mean():3.0f} %")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(POINTS))
    p.add_argument("--fit", nargs="*", default=[], help="clip=file.npz: judge this 3D fit instead of the saved one")
    p.add_argument("--list", type=int, default=0, help="also list the worst cases of our system")
    a = p.parse_args()
    fits, store = dict(f.split("=", 1) for f in a.fit), Store(a.data)
    test = load("test", a.data)
    if not test:
        raise SystemExit("no finished test frames yet: python -m core.label")
    for clip in fits.keys() - {q.clip for q in test}:
        print(f"note: no test frames of {clip}")
    ways, box, mpp = {}, {}, {}
    for clip in sorted({q.clip for q in test}):
        info = store.clips[clip]
        tracks = [f["tracks"] for f in info["fighters"]]
        ways[clip] = C.methods(clip, tracks, info["n"], fits.get(clip))
        box[clip], _ = C.boxes(clip, tracks, info["n"], ways[clip])
        mpp[clip], source = C.scale(clip, box[clip], [f["height_m"] for f in info["fighters"]], fits.get(clip))
        print(f"{clip}: {sum(q.clip == clip and q.pass_ == 1 for q in test)} frames, methods: {', '.join(ways[clip])}; "
              f"cm from {source}")

    # ---------------------------------------------------------------- the same frame twice
    first = {(q.clip, q.frame): q for q in test if q.pass_ == 1}
    pairs = [(first[q.clip, q.frame], q) for q in test if q.pass_ == 2 and (q.clip, q.frame) in first]
    print(f"\nHUMAN, the same frame clicked twice ({len(pairs)} frames); distance between the two clicks")
    for name, j in JOINTS.items():
        both, guess, state = [], [], []
        for x, y in pairs:
            for i in range(2):
                for s in "rl":
                    k = P[f"{s}_{j}"]
                    state.append(x.state[i, k] == y.state[i, k])
                    d = np.linalg.norm(x.uv[i, k] - y.uv[i, k])
                    if np.isfinite(d):
                        (both if x.sure[i, k] == y.sure[i, k] == 1 else guess).append((d, 100 * d * mpp[x.clip][i, x.frame]))
        print(line(name, both))
        if guess:
            print(line("  guessed", guess))
        if state:
            print(f"    same answer (seen, hidden, ...) both times: {100 * np.mean(state):.0f} %")

    # ---------------------------------------------------------------- the methods
    rows, missing, listed = {}, {}, []
    for q in first.values():
        for i in range(2):
            for s in "rl":
                over = "overlapped arms" if overlapped(q, i, s, box[q.clip]) else "free arms"
                for name, j in JOINTS.items():
                    k = P[f"{s}_{j}"]
                    if not q.sure[i, k]:
                        continue
                    kind = over if q.sure[i, k] == 1 else "guessed by the person"
                    for way, (uv, w) in ways[q.clip].items():
                        if way == "yolo" and j == "fist":
                            continue
                        key = kind, name, way
                        if w[i, q.frame, k] <= (.05 if way in ("yolo", "network") else 0) or not np.isfinite(uv[i, q.frame, k]).all():
                            missing[key] = missing.get(key, 0) + 1
                            continue
                        d = float(np.linalg.norm(uv[i, q.frame, k] - q.uv[i, k]))
                        cm = 100 * d * mpp[q.clip][i, q.frame]
                        rows.setdefault(key, []).append((d, cm, q.clip))
                        if way == "system" and q.sure[i, k] == 1:
                            listed.append((cm, f"{q.clip} f{q.frame} {store.clips[q.clip]['fighters'][i]['name']}, {s} {name}, {over}"))
    print("\nMETHODS against the person's clicks (blind test frames)")
    for kind in ("free arms", "overlapped arms", "guessed by the person"):
        for name in JOINTS:
            have = [w for w in SHOWN if rows.get((kind, name, w)) or missing.get((kind, name, w))]
            if have:
                print(f"\n {kind}, {name}")
            for w in have:
                e, lost = rows.get((kind, name, w), []), missing.get((kind, name, w), 0)
                clip = {c: np.median([v[1] for v in e if v[2] == c]) for c in sorted({v[2] for v in e})}
                print(line(SHOWN[w], e) + (f"   no answer: {lost}" if lost else "") + (
                    "\n" + " " * 17 + "per clip: " + ", ".join(f"{c[3:9]} {v:.1f}" for c, v in clip.items()) if len(clip) > 1 else ""))
    if a.list:
        print("\nWorst of our system")
        for cm, text in sorted(listed, reverse=True)[:a.list]:
            print(f"  {cm:5.0f} cm  {text}")
    t = [q.seconds for q in test]
    print(f"\nTime: median {np.median(t):.0f} s a frame, together {sum(t) / 60:.0f} min")


if __name__ == "__main__":
    main()
