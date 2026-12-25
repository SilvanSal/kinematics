"""What is already known about a clip from saved results in out/ (nothing is computed on the graphics card here).

    boxes(clip, tracks)     per fighter the box of every frame            (2,n,4), and where it was really found (2,n)
    methods(clip, tracks)   the points of every method in the picture     {name: (uv (2,n,25,2), sure (2,n,25))}
    scale(clip, ...)        metres per picture pixel at each fighter      (2,n), and where the number comes from
    exchange(box)           frames in which the two are within reach      (n)
Point order everywhere: core.body.NAMES. Order of the fighters: data/points/clips.json.
"""
import json
import pickle

import cv2
import numpy as np

from core.assoc import one_body_each, pixels
from core.body import COCO, NAMES, ROOT, pick

REACH = .35             # the boxes are closer than this part of the body height: within reach of each other


def video_path(clip):
    return ROOT / "out" / clip / "video.mp4"


def video_info(clip):
    v = cv2.VideoCapture(str(video_path(clip)))
    get = lambda k: v.get(k)
    out = dict(n=int(get(cv2.CAP_PROP_FRAME_COUNT)), fps=round(get(cv2.CAP_PROP_FPS), 3),
               size=[int(get(cv2.CAP_PROP_FRAME_WIDTH)), int(get(cv2.CAP_PROP_FRAME_HEIGHT))])
    v.release()
    if not out["n"]:
        raise SystemExit(f"cannot read {video_path(clip)}")
    return out


def new_pictures(clip, n):
    """True where a frame shows a new picture (videos converted between frame rates repeat some)."""
    path = ROOT / "out" / clip / "camera_v2.npz"
    if path.exists():
        return np.load(path)["repeats"][:n] == np.arange(n)
    v, last, out = cv2.VideoCapture(str(video_path(clip))), None, np.ones(n, bool)
    for f in range(n):
        ok, im = v.read()
        if not ok:
            break
        g = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA).astype(np.int16)
        out[f] = last is None or np.abs(g - last).mean() > .35
        last = g
    return out


def guess_tracks(clip):
    """Track numbers of the two fighters: from out/<clip>/people.json, or from the name of the SAM file."""
    out = ROOT / "out" / clip
    if (out / "people.json").exists():
        return [[int(k)] for k in json.loads((out / "people.json").read_text(encoding="utf8"))["fighters"]][:2]
    if list(out.glob("cache_sam_raw_*.pkl")):
        from core.init import raw_file
        return raw_file(out)[1]
    raise SystemExit(f"{clip}: which two are the fighters? Give --tracks A,B (numbers of cache_tracks.pkl)")


def _tracks(clip, tracks, key):
    data = pickle.loads((ROOT / "out" / clip / "cache_tracks.pkl").read_bytes())
    out = []
    for group in tracks:
        one = {}
        for i in reversed(group):
            if i in data:
                one.update({int(f): v for f, v in zip(data[i]["frames"], data[i][key])})
        out.append(one)
    return out


def boxes(clip, tracks, n, points=None):
    """points (from `methods`): where the detector lost a fighter, his box comes from SAM or the 3D fit; without them, or
    if they do not know him either, gaps are bridged. A fighter who is hard to find must not drop out of the choice."""
    B, found = np.full((2, n, 4), np.nan), np.zeros((2, n), bool)
    for a, one in enumerate(_tracks(clip, tracks, "boxes")):
        f = np.array(sorted(k for k in one if k < n))
        B[a, f], found[a, f] = [one[i] for i in f], True
        for name in ("sam", "system"):
            if points and name in points:
                uv = points[name][0][a]
                lo, hi = uv.min(1), uv.max(1)                                      # nan if any point is missing
                new = np.c_[lo, hi] + .06 * (hi[:, 1:] - lo[:, 1:]) * np.array([-1, -1, 1, 1])
                B[a] = np.where(np.isfinite(B[a]).all(-1)[:, None], B[a], new)
        f = np.nonzero(np.isfinite(B[a]).all(-1))[0]
        near = np.abs(np.arange(n)[:, None] - f[None]).min(1) <= 15
        for k in range(4):
            B[a, :, k] = np.where(near, np.interp(np.arange(n), f, B[a, f, k]), np.nan)
    return B, found


def exchange(B):
    h = B[..., 3] - B[..., 1]
    gap = np.maximum(B[0, :, 0], B[1, :, 0]) - np.minimum(B[0, :, 2], B[1, :, 2])
    lying = ((B[..., 2] - B[..., 0]) > 1.15 * h).any(0) | (h.min(0) < .45 * h.max(0))
    with np.errstate(invalid="ignore"):
        return np.isfinite(gap) & (gap < REACH * h.max(0)) & ~lying


def methods(clip, tracks, n, fit=None):
    """fit: another file than the newest saved fit."""
    out, folder, state = {}, ROOT / "out" / clip, ROOT / "out/bench/state"
    kp = _tracks(clip, tracks, "kp")
    if list(folder.glob("cache_sam_raw_*.pkl")):
        from core.init import raw_file
        path, groups = raw_file(folder)
        raw = pickle.loads(path.read_bytes())
        raws = [raw[g[0]] for g in groups]
        size = video_info(clip)["size"]
        centre = np.array(size) / 2
        raws, kp, _ = one_body_each(raws, kp, centre)
        uv, w = np.full((2, n, 25, 2), np.nan), np.zeros((2, n, 25))
        for a, r in enumerate(raws):
            for f, p in pixels(r, centre).items():
                uv[a, f], w[a, f] = pick(p), 1
        out["sam"] = uv, w
    uv, w = np.full((2, n, 25, 2), np.nan), np.zeros((2, n, 25))
    for a, one in enumerate(kp):
        for f, k in one.items():
            if f < n:
                uv[a, f, COCO], w[a, f, COCO] = k[:, :2], k[:, 2]
    out["yolo"] = uv, w
    path = fit or fit_file(clip)
    if path:
        z = np.load(path)
        uv = z["joints_px"][:, :n]
        out["system"] = uv, np.isfinite(uv).all(-1).astype(float)
        path = state / f"ev_c_{clip}.pkl"
        if path.exists() and not fit:
            found, frames = pickle.loads(path.read_bytes())["found"], z["picture_frames"]
            uv, w = np.full((2, n, 25, 2), np.nan), np.zeros((2, n, 25))
            if len(found[0]["uv"]) == len(frames):
                for a in range(2):
                    uv[a, frames], w[a, frames] = found[a]["uv"], found[a]["w"]
                out["network"] = uv, w
    return out


def fit_file(clip):
    for path in (ROOT / "out" / clip / "fit_v2.npz", ROOT / "out/bench/state" / f"fit_c_{clip}.npz"):
        if path.exists():
            return path


def scale(clip, B, heights, fit=None):
    n = B.shape[1]
    path = fit or fit_file(clip)
    h = B[..., 3] - B[..., 1]
    out = np.stack([(q or 1.83) / np.maximum(np.nanpercentile(h[a], 80), 1) * np.ones(n) for a, q in enumerate(heights)])
    source = "body height / box height, rough"
    if path:
        z, cam = np.load(path), np.load(ROOT / "out" / clip / "camera_v2.npz")
        X = z["joints"][:, :n, [NAMES.index("l_hip"), NAMES.index("r_hip")]].mean(2)
        C = cam["C_t"][:n] if "C_t" in cam else np.broadcast_to(cam["C"], (n, 3))
        depth = np.einsum("nk,ank->an", cam["R"][:n, 2], X - C)
        good = np.isfinite(depth) & (depth > 1)
        out = np.where(good, depth / cam["K"][:n, 0, 0], out)
        source = "distance of the pelvis in the 3D fit"
    return out, source
