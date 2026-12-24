"""Everything the fit needs to know about one shot, on one common list of pictures.

    shot = load_shot(clip)          reads out/<clip>: raw SAM 3D Body output, YOLO points, camera_v2.npz, video.mp4

Pictures that are shown twice are used once. The time between pictures is NOT taken from the frame numbers alone: videos
that were converted between frame rates repeat and drop pictures, so the true step is found from how far things move.
"""
import copy
import json
import pickle
import re
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

from core.assoc import one_body_each
from core.body import COCO, FEET, HIPS, POINTS, ROOT, Body, hand_angles, pick, sam_rotation

SIDES = np.array([1.0, -1.0, -1.0])                 # SAM's body frame (y up, z to the camera) -> camera (y down, z away)
PRIOR = Path(__file__).with_name("prior.npz")                 # measured errors of SAM 3D Body, see core.fit
SOLE = 0.015                                        # thickness of a boxing boot's sole, m


# ------------------------------------------------------------------------------------------------ camera
class View:
    """Camera of the T pictures as arrays: f, k (T), R (T,3,3) ring -> camera, C (3), c (2), size (2), sd (T) pixels."""

    def __init__(self, f, R, C, c, size, k=None, sd=None, canvas_sd=0.0, scale_sd=0.0, half=3.05,
                 modes=None):
        n = len(f)
        self.f, self.R, self.C = np.asarray(f, float), np.asarray(R, float), np.asarray(C, float)
        self.c, self.size = np.asarray(c, float), np.asarray(size, float)
        self.k = np.zeros(n) if k is None else np.asarray(k, float)
        self.sd = np.zeros(n) if sd is None else np.asarray(sd, float)
        self.canvas_sd, self.scale_sd, self.half = float(canvas_sd), float(scale_sd), float(half)
        # two directions the ring lines leave open: turn (T,3,2) rad, relative focal length (T,2), position (2,3) m per sd
        self.mode_turn, self.mode_focal, self.mode_C = modes or (np.zeros((n, 3, 2)), np.zeros((n, 2)), np.zeros((2, 3)))

    def moved(self, m):
        """The camera moved by m[0], m[1] standard deviations along its two free directions."""
        out = copy.copy(self)
        out.R = Rotation.from_rotvec(self.mode_turn @ m).as_matrix() @ self.R
        out.f, out.C = self.f / (1 - self.mode_focal @ m), self.C + m @ self.mode_C
        return out

    def slopes(self, uv):
        """Pixels (T,...,2) -> x/z, y/z of the viewing ray, lens distortion removed."""
        at = (slice(None),) + (None,) * (uv.ndim - 1)
        q0 = np.asarray(uv, float) - self.c
        q = q0
        for _ in range(6):
            q = q0 / (1 + self.k[at] * (q ** 2).sum(-1, keepdims=True) / (self.size[0] / 2) ** 2)
        return q / self.f[at]

    def project(self, X):
        """Ring points (T,...,3) -> pixels."""
        T = len(self.f)
        p = np.einsum("tij,tnj->tni", self.R, (np.asarray(X, float) - self.C).reshape(T, -1, 3))
        q = self.f[:, None, None] * p[..., :2] / p[..., 2:]
        q = self.c + q * (1 + self.k[:, None, None] * (q ** 2).sum(-1, keepdims=True) / (self.size[0] / 2) ** 2)
        return q.reshape(*np.shape(X)[:-1], 2)


# ------------------------------------------------------------------------------------------------ time
def picture_times(steps, moved):
    """steps (n): frame numbers between unique pictures; moved (n, m): how far things moved in the picture, m measures.
    -> true steps in frames. Motion is smooth, so a doubled jump means doubled time. The sum may differ from the frame
    numbers by at most 1.25 frames at any moment; without evidence the frame numbers (or their local mean) win."""
    n, quarter = len(steps), 0.25
    if n < 3 or (steps == 1).all():
        return steps.astype(float)
    win = 12
    mean = np.array([steps[max(0, i - win):i + win + 1].mean() for i in range(n)])
    busy = np.array([(steps[max(0, i - 3):i + 4] > 1).any() for i in range(n)])
    offsets = np.arange(-5, 6)                                           # quarters of a frame
    choice = np.array([1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
    log_m = np.log(moved + 0.3)
    # states: (choice, offset); pairwise cost = change of the logarithm of speed
    S = [(a, o) for a in range(len(choice)) for o in range(len(offsets))]
    A, O = np.array(S).T

    def own(i):
        c = 0.6 * (np.abs(choice[A] - steps[i]) > 0.01) * (np.abs(choice[A] - round(mean[i] * 4) / 4) > 0.01)
        c = c + 0.02 * np.abs(offsets[O])
        c[choice[A] > steps[i] + 1] = 1e6
        if not busy[i]:
            c[np.abs(choice[A] - steps[i]) > 0.01] = 1e6
        return c

    def after(i):                                                        # offset change made by step i
        return np.round((choice[A] - steps[i]) / quarter).astype(int)

    cost = own(0) + 1e6 * (offsets[O] != after(0))
    back = np.zeros((n, len(S)), int)
    for i in range(1, n):
        speed = (log_m[i] - log_m[i - 1]).mean() - np.log(choice)[A][None] + np.log(choice)[A][:, None]
        link = np.minimum((speed / 0.25) ** 2, 6.0) + 1e6 * (offsets[O][:, None] + after(i)[None] != offsets[O][None])
        total = cost[:, None] + link
        back[i] = total.argmin(0)
        cost = total.min(0) + own(i)
    at = [int(cost.argmin())]
    for i in range(n - 1, 0, -1):
        at.append(int(back[i][at[-1]]))
    return choice[A[at[::-1]]]


def motion_in_picture(video, frames, scale=0.5):
    """Median and 85 % quantile of the optical flow between consecutive frames of the list."""
    v = cv2.VideoCapture(str(video))
    v.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
    want, last, out = set(int(f) for f in frames), None, []
    for f in range(int(frames[0]), int(frames[-1]) + 1):
        ok, im = v.read()
        if f not in want:
            continue
        g = cv2.cvtColor(cv2.resize(im, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        if last is not None:
            p = cv2.goodFeaturesToTrack(last, 500, 0.005, 8)
            q, st, _ = cv2.calcOpticalFlowPyrLK(last, g, p, None)
            d = np.linalg.norm((q - p)[st[:, 0] == 1][:, 0], axis=1)
            out.append((np.median(d), np.percentile(d, 85)) if len(d) else (0, 0))
        last = g
    return np.array(out)


# ------------------------------------------------------------------------------------------------ one fighter
def between(a, b):
    """Smallest rotations that turn the directions a (N,3) to b (N,3)."""
    a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
    v = np.cross(a, b)
    V = np.zeros((len(a), 3, 3))
    V[:, 0, 1], V[:, 0, 2], V[:, 1, 0], V[:, 1, 2], V[:, 2, 0], V[:, 2, 1] = (-v[:, 2], v[:, 1], v[:, 2], -v[:, 0],
                                                                              -v[:, 1], v[:, 0])
    return np.eye(3) + V + V @ V / (1 + (a * b).sum(1))[:, None, None]


def detector_weights(kp, size):
    """Confidence -> weight: below 0.35 ignored, points at the edge of the picture ignored."""
    c = np.clip(kp[..., 2], 0, 1)
    inside = (kp[..., 1] < size[1] - 12) & (kp[..., 0] > 5) & (kp[..., 0] < size[0] - 5)
    return np.where(c > 0.35, c ** 2, 0) * inside


def fighter_from_sam(raw, keypoints, frames, view, height, model):
    """raw: SAM output of one fighter; keypoints {frame: (17,3)} of YOLO; frames (T) picture numbers.
    Pictures without SAM output get interpolated start values and the weight 0."""
    T, t = len(frames), np.arange(len(frames))
    at = {int(f): i for i, f in enumerate(raw["frames"])}
    k = np.array([i for i, f in enumerate(frames) if int(f) in at])
    s = np.array([at[int(frames[i])] for i in k])
    focal = np.ravel(raw["focal"])[s].astype(float)
    in_cam = raw["kp3d"][s].astype(float) + raw["cam_t"][s][:, None]
    see = lambda v: view.c + focal.reshape(-1, *[1] * (v.ndim - 1)) * v[..., :2] / v[..., 2:]

    def fill(v):                                                          # linear over the gaps
        v = np.asarray(v, float)
        flat = v.reshape(len(k), -1)
        return np.stack([np.interp(t, k, c) for c in flat.T], 1).reshape(T, *v.shape[1:])

    # the network assumes its own focal length: turn the body so that it is seen from the same side
    pelvis = in_cam[:, HIPS].mean(1)
    pelvis_uv = fill(see(pelvis))
    slope = view.slopes(pelvis_uv)[k]
    turn = between(np.c_[(see(pelvis) - view.c) / focal[:, None], np.ones(len(k))], np.c_[slope, np.ones(len(k))])
    # the network draws bodies too upright IN THE PICTURE: part of the camera's downward tilt is missing (measured)
    z = np.load(PRIOR) if PRIOR.exists() else {}
    if "tilt" in z:
        pitch = np.arcsin(-view.R[k][:, 2, 1])
        lean = -(z["tilt"][0] * pitch + z["tilt"][1])
        turn = Rotation.from_rotvec(np.c_[lean, np.zeros((len(k), 2))]).as_matrix() @ turn
    R = np.einsum("nji,njk,k,nkl->nil", view.R[k], turn, SIDES, sam_rotation(raw["global_rot"][s]))
    R0 = Slerp(k, Rotation.from_matrix(R))(t.clip(k[0], k[-1])).as_matrix()
    d = dict(R0=R0, pose0=fill(np.unwrap(raw["body_pose"][s].astype(float), axis=0))[:, :130],
             fingers=hand_angles(model.head, torch.as_tensor(fill(raw["hand_pose"][s]))).numpy(),
             shape=np.median(raw["shape"], 0), bone=np.median(raw["scale"], 0), height=height,
             valid=np.isin(t, k).astype(float))

    # place it: pelvis on its viewing ray, lowest sole on the canvas
    f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    body = Body(model, d["shape"][None], d["bone"][None], [height or 1.8])
    params = body.parameters(f32(d["pose0"]), f32(d["fingers"]), body.bone0.expand(T, -1))
    X = np.einsum("tij,tnj->tni", R0, body.points(params, torch.zeros(T, dtype=torch.long)).numpy())
    hip = X[:, HIPS].mean(1)
    up = hip[:, 1] - X[:, sum(FEET, [])].min(1)[:, 1]
    ray = np.einsum("tji,tj->ti", view.R, np.c_[view.slopes(pelvis_uv), np.ones(T)])
    P = view.C + ray * ((up - view.C[1]) / np.minimum(ray[:, 1], -1e-3))[:, None] - hip
    d["T0"] = savgol_filter(median_filter(P, (9, 1)), 15, 2, axis=0) if T > 30 else P

    kp = np.array([keypoints.get(int(f), np.zeros((17, 3))) for f in frames], float)
    yolo, w = np.zeros((T, len(POINTS), 2)), np.zeros((T, len(POINTS)))
    yolo[:, COCO], w[:, COCO] = kp[..., :2], detector_weights(kp, view.size)
    d["seen"] = dict(sam=(fill(see(pick(in_cam))), np.repeat(d["valid"][:, None], len(POINTS), 1)), yolo=(yolo, w))
    return d


# ------------------------------------------------------------------------------------------------ one clip
def raw_file(out):
    """Newest raw SAM cache and its two groups of track numbers, e.g. cache_sam_raw_10_9+948.pkl -> [10], [9, 948]."""
    files = [p for p in out.glob("cache_sam_raw_*.pkl")]
    path = max(files, key=lambda p: p.stat().st_mtime)
    groups = re.sub("^[a-z]+", "", path.stem[len("cache_sam_raw_"):]).split("_")
    return path, [[int(x) for x in g.split("+")] for g in groups]


def heights(clip):
    """Published heights (athlete, opponent) in metres; None if unknown."""
    read = lambda n: json.loads((ROOT / "data" / n).read_text(encoding="utf8"))
    jobs = read("jobs.json")
    jobs = jobs.get("jobs", jobs) if isinstance(jobs, dict) else jobs
    jobs = [j for j in (jobs.values() if isinstance(jobs, dict) else jobs) if j.get("clip") == clip]
    names = [str(jobs[-1].get(k) or "").lower() for k in ("athlete_name", "opponent_name")] if jobs else ["", ""]
    table = {n: v for fight in read("tale_of_tape.json")["fights"] if clip in fight.get("clips", [])
             for n, v in fight["fighters"].items()}
    known = read("fighters.json")
    return [table[n]["height_in"] * 0.0254 if n in table else (known.get(n) or {}).get("height_m") for n in names]


def slow_factor(out, frames):
    """How much slower than real life the video runs at each frame."""
    path = out / "timebase.json"
    q = json.loads(path.read_text()) if path.exists() else {}
    if not q.get("curve"):
        return np.full(len(frames), float(q.get("factor") or 1))
    return np.interp(frames, np.arange(len(q["curve"])) * q["curve_every"], q["curve"])


def load_shot(clip, model, first=None, last=None):
    out = ROOT / "out" / clip
    path, groups = raw_file(out)
    raw = pickle.loads(path.read_bytes())
    tracks = pickle.loads((out / "cache_tracks.pkl").read_bytes())
    raws = [raw[g[0]] for g in groups]
    cam = dict(np.load(out / "camera_v2.npz"))

    n = len(cam["valid"])
    some = np.isin(np.arange(n), np.concatenate([r["frames"] for r in raws])) & cam["valid"]
    lo, hi = np.nonzero(some)[0][[0, -1]]
    lo, hi = max(lo, first or 0), min(hi, last if last is not None else n)
    new = cam["repeats"] == np.arange(n)
    frames = np.array([f for f in range(lo, hi + 1) if cam["valid"][f] and new[f]])
    if len(np.unique(np.diff(frames))) > 1 and np.diff(frames).max() > 6:
        raise ValueError("the camera has a gap longer than 6 frames inside the shot: split it")
    steps = picture_times(np.diff(frames), motion_in_picture(out / "video.mp4", frames))
    fps = float(cam["fps"])
    slow = slow_factor(out, frames)
    time = np.r_[0, np.cumsum(steps / fps / ((slow[1:] + slow[:-1]) / 2))]

    view = View(cam["K"][frames, 0, 0], cam["R"][frames], cam["C"], cam["K"][frames[0], :2, 2], cam["size"],
                cam["k"][frames], cam["sd_px"][frames], cam["canvas_sd"], cam["scale_sd"], cam["half"],
                (cam["mode_turn"][:, frames].transpose(1, 2, 0), cam["mode_focal"][:, frames].T, cam["mode_C"]))
    points = []
    for g in groups:
        kp = {}
        for i in reversed(g):
            if i in tracks:
                kp.update({int(f): q for f, q in zip(tracks[i]["frames"], tracks[i]["kp"])})
        points.append(kp)
    raws, points, notes = one_body_each(raws, points, view.c)
    people = [fighter_from_sam(r, kp, frames, view, h, model) for r, kp, h in zip(raws, points, heights(clip))]
    for a, b, text in notes:
        print(f"{clip}: frames {a}-{b}: {text}")
    return SimpleNamespace(clip=clip, frames=frames, all_frames=np.arange(lo, hi + 1), repeats=cam["repeats"], time=time,
                           fps=fps, view=view, people=people, sole=SOLE, tracks=[g[0] for g in groups])
