"""Chooses the frames worth a person's time and writes them as a new package in data/points/packages/.

    python -m core.label.choose <clip> --test 10 --train 20                     a clip that is known already: more frames
    python -m core.label.choose <clip> --names "A;B" --look "red shorts;black shorts" --test 10 --train 20      a new clip

Options for a new clip:  --tracks "10;9,948" numbers in cache_tracks.pkl    --use 30-1035 only this part of the clip
    --hold 380-430,52-110 stretches that belong to the test in any case     --share 0.2 part of the exchanges for the test
    --whole test|train the whole clip goes to one side                      --fight name (clips of one fight share it)

TEST: whole stretches of time, drawn at random; inside them the frames are drawn at random, evenly spread, among those where
the two are within reach. Nothing our system thinks about a frame plays a part. TRAINING: at least half a second away from
every test stretch; frames where SAM, YOLO, our network and the 3D fit disagree most or the fit doubts itself, spread over time. All times are real time: in slow motion they are more frames.
"""
import argparse
import re
import time

import numpy as np

from core.body import P
from core.label import clips as C
from core.label.store import ARM, EXTRA, POINTS, in_test, read, write

PART, SHORT = .45, 45   # length of one test stretch: seconds, and frames at least
APART = .15             # seconds between two chosen frames at least
SPREAD = .5             # seconds; a frame this near to a chosen one is worth clearly less
STRIP = 10              # pictures before and after that can be played


def spans(text):
    return [[int(v) for v in s.split("-")] for s in (text or "").split(",") if s.strip()]


def new_clip(clip, a):
    info = C.video_info(clip)
    tracks = [[int(v) for v in g.split(",")] for g in a.tracks.split(";")] if a.tracks else C.guess_tracks(clip)
    people = read(C.ROOT / "out" / clip / "people.json", {}).get("fighters", {})
    names = a.names.split(";") if a.names else [people.get(str(t[0]), {}).get("name", f"Fighter {i + 1}") for i, t in enumerate(tracks)]
    looks = a.look.split(";") if a.look else ["", ""]
    heights = [people.get(str(t[0]), {}).get("height_m") for t in tracks]
    if None in heights and list((C.ROOT / "out" / clip).glob("cache_sam_raw_*.pkl")):
        from core.init import heights as published
        heights = published(clip)
    use, slow = spans(a.use) or [[0, info["n"] - 1]], 1.0
    if (C.ROOT / "out" / clip / "timebase.json").exists():
        from core.init import slow_factor
        slow = float(np.median(slow_factor(C.ROOT / "out" / clip, np.concatenate([np.arange(x, y + 1) for x, y in use]))))
    return dict(fight=a.fight or clip, **info, slow=round(slow, 2), margin=int(np.ceil(.5 * info["fps"] * slow)), use=use,
                fighters=[dict(name=n.strip(), look=l.strip(), tracks=t, height_m=h and round(h, 3))
                          for n, l, t, h in zip(names, looks, tracks, heights)],
                test=[[0, info["n"] - 1]] if a.whole == "test" else spans(a.hold), whole=a.whole)


def add_test_stretches(info, good, share, rng):
    """Random stretches until `share` of the usable frames belongs to the test."""
    m, n, held = info["margin"], info["n"], [list(s) for s in info["test"]]
    length = max(SHORT, round(PART * info["fps"] * info["slow"]))
    for _ in range(3000):
        part = sum(good[a:b + 1].sum() for a, b in info["test"]) / max(good.sum(), 1)
        if part >= share:
            break
        a = int(rng.integers(0, n - length))
        b = a + length - 1
        if good[a:b + 1].mean() > .8 and all(b + 2 * m < x or a - 2 * m > y for x, y in info["test"]):
            info["test"].append([a, b])
    info["test"].sort()
    info["how"] = f"given: {held}; the others drawn at random among the exchanges"


def draw_even(frames, count, gap, rng):
    """`count` random frames, one from each of `count` equal parts, not closer than `gap`."""
    frames = np.sort(frames)
    count = min(count, len(frames))
    for g in np.linspace(gap, 0, 6):
        for _ in range(60):
            q = [int(rng.choice(part)) for part in np.array_split(frames, count)] if count else []
            if len(q) < 2 or np.diff(q).min() >= g:
                return q
    return q


def doubt(clip, info, B, points):
    """How unsure the system is about the arms of a frame (n), and the reasons as numbers."""
    n = info["n"]
    mpp, _ = C.scale(clip, B, [f["height_m"] for f in info["fighters"]])
    if "system" in points:
        z = np.load(C.fit_file(clip))
        flag = np.isin(z["arm"][:, :n], (2, 3)).astype(float)                      # (2,n,2) right, left
        spread = np.zeros((2, n, 2, 3))
        for k, joint in enumerate(("fist", "wrist", "elbow")):
            names = ("sam", "system", "network") + (() if joint == "fist" else ("yolo",))
            for i, s in enumerate("rl"):
                q = [points[m] for m in names if m in points]
                uv = np.stack([np.where((w[:, :, P[f"{s}_{joint}"]] > .3)[..., None], u[:, :, P[f"{s}_{joint}"]], np.nan) for u, w in q])
                d = np.linalg.norm(uv[:, None] - uv[None], axis=-1)
                spread[:, :, i, k] = np.nan_to_num(np.nanmax(np.where(np.isfinite(d), d, 0), (0, 1))) * mpp
        arm = np.minimum(spread, .4).mean(-1) / .4 + .5 * flag
        worst = np.sort(arm.transpose(1, 0, 2).reshape(n, 4))
        why = [dict(spread_cm=[[round(100 * float(v), 1) for v in spread[a, f, i].tolist()] for a in range(2) for i in range(2)],
                    flags=flag[:, f].ravel().astype(int).tolist()) for f in range(n)]
        return worst[:, -1] + .7 * worst[:, -2] + .4 * worst[:, 0], why
    # no 3D yet: overlap of the boxes, speed of the wrists, how unsure the 2D detector is about the arms
    uv, w = points["yolo"]
    arms = [P[f"{s}_{j}"] for s in "rl" for j in ("wrist", "elbow")]
    over = np.prod(np.clip(np.minimum(B[0, :, 2:], B[1, :, 2:]) - np.maximum(B[0, :, :2], B[1, :, :2]), 0, None), -1)
    over = over / np.nanmin(np.prod(B[..., 2:] - B[..., :2], -1), 0)
    rel = uv[:, :, arms] - (B[..., :2] + B[..., 2:])[:, :, None] / 2
    speed = np.zeros((2, n, 4))
    speed[:, 1:-1] = np.linalg.norm(rel[:, 2:] - rel[:, :-2], axis=-1) / 2 * mpp[:, 1:-1, None] * info["fps"] * info["slow"]
    speed = np.nan_to_num(speed).max((0, 2))
    unsure = 1 - np.sort(w[:, :, arms].transpose(1, 0, 2).reshape(n, 8))[:, :3].mean(1)
    why = [dict(overlap=round(float(a), 2), wrist_m_s=round(float(b), 1), unsure=round(float(c), 2)) for a, b, c in
           zip(np.nan_to_num(over), speed, unsure)]
    return np.nan_to_num(over).clip(0, 1) + np.minimum(speed, 10) / 10 + unsure, why


def draw_unsure(score, good, count, fps, taken):
    out, taken = [], list(taken)
    s = np.where(good, score + .05, 0)
    t = np.arange(len(s))
    while len(out) < count:
        v = s.copy()
        for q in taken:
            d = np.abs(t - q) / fps
            v *= np.where(d < APART, 0, 1 - np.exp(-(d / SPREAD) ** 2))
        if v.max() <= 0:
            break
        out.append(int(v.argmax()))
        taken.append(out[-1])
    return out


def item(clip, info, frame, kind, new, B, points, why, again=1):
    size = np.array(info["size"])
    box = np.r_[np.nanmin(B[:, frame, :2], 0), np.nanmax(B[:, frame, 2:], 0)]
    room = .15 * (box[2:] - box[:2]).max()
    lo, hi = np.clip(box[:2] - room, 0, size), np.clip(box[2:] + room, 0, size)
    pictures = np.nonzero(new)[0]
    k = int(np.searchsorted(pictures, frame))
    strip = [int(f) for f in pictures[max(0, k - STRIP):k + STRIP + 1] if abs(f - frame) <= .6 * info["fps"]]
    out = dict(id=f"{clip}:{frame}" + (f":{again}" if again > 1 else ""), clip=clip, frame=int(frame), set=kind)
    out |= {"pass": again, "view": [round(float(v)) for v in (*lo, *hi)], "strip": strip, "why": why}
    if kind == "train":
        name = "system" if "system" in points and np.isfinite(points["system"][0][:, frame]).all() else "yolo"
        uv, w = points[name]
        out["suggestion"] = dict(source=name, points=[
            {j: [round(float(v), 1) for v in uv[a, frame, P[j]]] for j in ARM + EXTRA if w[a, frame, P[j]] > .3
             and (uv[a, frame, P[j]] >= 0).all() and (uv[a, frame, P[j]] < size).all()} for a in range(2)])
    return out


def order(test, train, again, rng, run=5):
    """Mixed so that both sets grow together whenever one stops; runs of one clip, because changing fights costs thought."""
    def runs(items):
        groups = {}
        for i in rng.permutation(len(items)):
            groups.setdefault(items[i]["clip"], []).append(items[i])
        parts = [g[k:k + run] for g in groups.values() for k in range(0, len(g), run)]
        return [parts[i] for i in rng.permutation(len(parts))]

    parts = [((i + .5) / len(r), p) for r in (runs(test), runs(train)) for i, p in enumerate(r)]
    out = [i for _, p in sorted(parts, key=lambda q: q[0]) for i in p]
    first = [i for i in out if i["set"] == "test"][:max(len(again), int(.6 * len(test)))]        # these come again
    for i in rng.permutation(len(first))[:len(again)]:
        q = first[i]
        at = out.index(q)
        lo = min(max(at + 25, int(.65 * len(out))), len(out))
        out.insert(int(rng.integers(lo, len(out) + 1)), {**q, "id": f"{q['id']}:2", "pass": 2})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip", nargs="*")
    p.add_argument("--test", type=int, default=0)
    p.add_argument("--train", type=int, default=0)
    for k in ("tracks", "names", "look", "use", "hold", "fight"):
        p.add_argument("--" + k)
    p.add_argument("--whole", choices=("test", "train"))
    p.add_argument("--share", type=float, default=.2)
    p.add_argument("--repeat", type=float, default=.2, help="part of the test frames that comes a second time")
    p.add_argument("--plan", help="json list of such calls, written as ONE package")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default=str(POINTS))
    a = p.parse_args()
    folder = type(POINTS)(a.data)
    jobs = [a]
    if a.plan:
        jobs = [argparse.Namespace(**{**vars(a), **q}) for q in read(a.plan)]
    known = read(folder / "clips.json", {})
    packages = sorted((folder / "packages").glob("*.json"))
    old = [i for q in packages for i in read(q)["items"]]
    test, train = [], []
    for j in jobs:
        for clip in j.clip if isinstance(j.clip, list) else [j.clip]:
            if not re.fullmatch(r"[\w.-]+", clip):
                raise SystemExit(f"bad clip name {clip}")
            rng = np.random.default_rng([a.seed, len(packages), *clip.encode()])
            fresh = clip not in known
            info = known[clip] = known.get(clip) or new_clip(clip, j)
            points = C.methods(clip, [f["tracks"] for f in info["fighters"]], info["n"])
            B, _ = C.boxes(clip, [f["tracks"] for f in info["fighters"]], info["n"], points)
            new, t = C.new_pictures(clip, info["n"]), np.arange(info["n"])
            good = C.exchange(B) & np.any([(t >= x) & (t <= y) for x, y in info["use"]], 0)
            if fresh and not info["whole"]:
                add_test_stretches(info, good, j.share, rng)
            good &= new
            inside, near = (np.array([in_test(info, f, m) for f in t]) for m in (False, True))
            have = {k: [i["frame"] for i in old if i["clip"] == clip and i["set"] == k] for k in ("test", "train")}
            away = np.abs(t[:, None] - np.array(have["test"] or [-9999])[None]).min(1) >= 3
            real = info["fps"] * info["slow"]                                          # frames in one real second
            q = draw_even(t[good & inside & away], j.test, .08 * real, rng)
            test += [item(clip, info, f, "test", new, B, points, "drawn at random") for f in q]
            score, why = doubt(clip, info, B, points)
            r = draw_unsure(score, good & ~near, j.train, real, have["train"])
            train += [item(clip, info, f, "train", new, B, points, why[f]) for f in r]
            print(f"{clip}: test stretches {info['test']}, exchanges {int(good.sum())} pictures ({int((good & inside).sum())} test, "
                  f"{int((good & ~near).sum())} training)\n  test  {sorted(q)}\n  train {sorted(r)}")
    fights = {}
    for clip, info in known.items():
        fights.setdefault(info["fight"], []).append(info["whole"])
    for f, w in fights.items():
        if "test" in w and set(w) != {"test"}:
            print(f"WARNING: fight {f}: one clip is test only, but another clip of it gives training frames")
    rng = np.random.default_rng([a.seed, len(packages)])
    items = order(test, train, range(round(a.repeat * len(test))), rng)
    if not items:
        raise SystemExit("nothing chosen")
    write(folder / "clips.json", known)
    path = folder / "packages" / f"{len(packages) + 1:03d}.json"
    write(path, dict(made=time.strftime("%Y-%m-%d %H:%M"), seed=a.seed, items=items), None)
    print(f"{path}: {len(test)} test + {len(items) - len(test) - len(train)} of them a second time + {len(train)} training")


if __name__ == "__main__":
    main()
