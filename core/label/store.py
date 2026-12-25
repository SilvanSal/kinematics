"""Where the human answers live, how they are kept safe, and how to read them. The format is described in README.md.

    from core.label.store import load
    for q in load("train"):  q.clip, q.frame, q.uv (2,25,2), q.state (2,25), q.sure (2,25), q.arms [{r:{..}, l:{..}}, ..]

`load("train")` never returns a frame of a test stretch or near one; `load("test")` is for measuring only.
"""
import json
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POINTS = ROOT / "data" / "points"
FRAMES = ROOT / "out" / "label_frames"                          # enlarged-ready pictures; may be deleted at any time

STATES = ("seen", "hidden", "outside", "unknown")               # keys 1-4
ARM = tuple(f"{s}_{j}" for s in "rl" for j in ("fist", "wrist", "elbow"))
EXTRA = tuple(f"{s}_{j}" for s in "rl" for j in ("shoulder", "knee", "ankle"))
ANSWERS = dict(bend=("bent", "half", "straight"), side=("front", "behind", "free"), touch=("none", "guard", "head", "body"))
NAMES = ("nose l_eye r_eye l_ear r_ear l_shoulder r_shoulder l_elbow r_elbow l_hip r_hip l_knee r_knee l_ankle r_ankle "
         "l_big_toe l_small_toe l_heel r_big_toe r_small_toe r_heel r_wrist l_wrist r_fist l_fist").split()   # = core.body.NAMES
_lock = threading.RLock()


def read(path, default=None):
    return json.loads(Path(path).read_text(encoding="utf8")) if Path(path).exists() else default


def write(path, data, indent=1):
    """Whole or not at all: a crash in the middle leaves the old file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    for wait in (0, .05, .2, .5, 1):                             # a virus scanner may hold the file for a moment
        time.sleep(wait)
        try:
            return os.replace(tmp, path)
        except PermissionError as e:
            error = e
    raise error


class Store:
    """All answers under one folder. Every save also goes to history/ (only ever appended), so nothing can get lost."""

    def __init__(self, folder=POINTS):
        self.folder = Path(folder)
        self.clips = read(self.folder / "clips.json", {})
        self.items = [i for p in sorted((self.folder / "packages").glob("*.json")) for i in read(p)["items"]]
        self.by_id = {i["id"]: i for i in self.items}
        self.files = {}

    def path(self, kind, clip):
        return self.folder / kind / f"{clip}.json"

    def file(self, kind, clip):
        key = kind, clip
        if key not in self.files:
            info = self.clips[clip]
            self.files[key] = read(self.path(kind, clip)) or dict(
                clip=clip, fight=info["fight"], set=kind, size=info["size"], fps=info["fps"],
                fighters=[f["name"] for f in info["fighters"]], note="see core/label/README.md", frames={})
        return self.files[key]

    def record(self, item):
        return self.file(item["set"], item["clip"])["frames"].get(item["id"])

    def save(self, item, record):
        """record: checked by `check`. Raises ValueError if another window has saved something newer."""
        with _lock:
            data = self.file(item["set"], item["clip"])
            old = data["frames"].get(item["id"])
            if old and record["rev"] <= old["rev"]:
                raise ValueError("this frame was changed in another window")
            history = self.folder / "history" / f"{item['set']}_{item['clip']}.jsonl"
            history.parent.mkdir(parents=True, exist_ok=True)
            with open(history, "a", encoding="utf8") as f:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            data["frames"][item["id"]] = record
            data["saved"] = record["saved"]
            write(self.path(item["set"], item["clip"]), data)

    def backup(self, keep=40):
        """Copy of all answers, made at every start of the tool if anything changed since the last one."""
        files = [p for k in ("test", "train") for p in (self.folder / k).glob("*.json")]
        root = self.folder / "backup"
        old = sorted(root.glob("*")) if root.exists() else []
        if not files or (old and max(p.stat().st_mtime for p in files) < old[-1].stat().st_mtime):
            return None
        new = root / time.strftime("%Y-%m-%d_%H%M%S")
        for p in files:
            (new / p.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, new / p.parent.name / p.name)
        for p in old[:max(0, len(old) + 1 - keep)]:
            shutil.rmtree(p)
        return new


def check(item, body, size):
    """The answer of the page -> a clean record, or ValueError."""
    def number(v, lo, hi):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"bad number {v!r}")
        return round(float(v), 2)

    fighters = []
    for one in body["fighters"]:
        points, arms = {}, {}
        for name, p in one["points"].items():
            if name not in ARM + EXTRA or p["state"] not in STATES:
                raise ValueError(f"bad point {name}")
            q = dict(state=p["state"])
            if p.get("uv") is not None:
                if p["state"] not in ("seen", "hidden"):
                    raise ValueError("a place without a visible or hidden point")
                q["uv"] = [number(p["uv"][0], -.5, size[0] - .5), number(p["uv"][1], -.5, size[1] - .5)]
            elif p["state"] == "seen":
                raise ValueError("a seen point needs a place")
            q["time"], q["ms"] = str(p["time"])[:30], int(number(p["ms"], 0, 1e8))
            q["zoom"] = number(p.get("zoom") or 0, 0, 1000)
            if p.get("suggested") in ("accepted", "moved"):
                q["suggested"] = p["suggested"]
            points[name] = q
        for side, answers in one["arms"].items():
            if side not in "rl" or any(k not in ANSWERS or v not in ANSWERS[k] for k, v in answers.items()):
                raise ValueError("bad arm answer")
            if answers:
                arms[side] = dict(answers)
        fighters.append(dict(points=points, arms=arms))
    if len(fighters) != 2 or body["status"] not in ("open", "done", "skipped"):
        raise ValueError("bad record")
    blind = item["set"] == "test"
    if blind and (body.get("suggestions_shown") or any("suggested" in p for f in fighters for p in f["points"].values())):
        raise ValueError("test frames are answered blind")
    from core.label import VERSION
    return dict(id=item["id"], frame=item["frame"], **{"pass": item["pass"]}, status=body["status"], fighters=fighters,
                suggestions_shown=bool(body.get("suggestions_shown")), seconds=number(body.get("seconds", 0), 0, 1e6),
                saved=time.strftime("%Y-%m-%dT%H:%M:%S"), tool=VERSION, rev=int(number(body["rev"], 1, 1e9)))


# ------------------------------------------------------------------------------------------------ reading
def in_test(clip_info, frame, margin=True):
    m = clip_info["margin"] if margin else 0
    return any(a - m <= frame <= b + m for a, b in clip_info["test"])


def load(kind, folder=POINTS, clips=None, unfinished=False):
    """kind: "train" or "test". Finished frames only, unless `unfinished`.
    uv: nan where no place was given. sure: 1 seen, 0.5 hidden (a human guess), 0 no place.
    state (25 names of core.body.NAMES): "" not asked, or one of STATES. pass_: 2 = the repeat of the same frame."""
    if kind not in ("train", "test"):
        raise ValueError('say "train" or "test"')
    s, out = Store(folder), []
    for path in sorted((s.folder / kind).glob("*.json")):
        data = read(path)
        clip, info = data["clip"], s.clips[data["clip"]]
        if clips and clip not in clips:
            continue
        for r in data["frames"].values():
            if r["status"] != "done" and not (unfinished and r["status"] == "open"):
                continue
            if in_test(info, r["frame"], kind == "train") != (kind == "test"):
                raise RuntimeError(f"{clip} f{r['frame']} is stored as {kind} but lies in the other part: do not use this data")
            uv, state = np.full((2, 25, 2), np.nan), np.full((2, 25), "", object)
            for a, f in enumerate(r["fighters"]):
                for name, p in f["points"].items():
                    state[a, NAMES.index(name)] = p["state"]
                    if "uv" in p:
                        uv[a, NAMES.index(name)] = p["uv"]
            sure = np.where(state == "seen", 1., np.where((state == "hidden") & np.isfinite(uv[..., 0]), .5, 0.))
            out.append(SimpleNamespace(id=r["id"], clip=clip, fight=info["fight"], frame=r["frame"], pass_=r["pass"], uv=uv, state=state,
                                       sure=sure, arms=[f["arms"] for f in r["fighters"]], suggestions_shown=r["suggestions_shown"],
                                       seconds=r["seconds"], raw=r))
    return out
