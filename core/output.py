"""Writes out/<clip>/fit_v2.npz and pictures to check by eye.

fit_v2.npz (A = 2 fighters: athlete, opponent; N = all frames of the video, frames outside the shot are NaN):
    names, valid (N), shown (N)              point names; frame is covered; the frame whose picture is shown here
    joints (A,N,25,3), joints_px (A,N,25,2)  ring metres / pixels
    sd (A,N,25,3)                            one standard deviation, metres: picture right, picture down, along the view
    evidence (A,N,25)                        0..1 how clearly the point itself was seen in the picture
    guessed (A,N,25)                         True: not seen, carried by motion and body model only
    checked, verdict (A,N,12)                the automatic check of gloves, elbows, middles of the arm parts, knees, ankles
    arm (A,N,2)                              right, left: the whole arm = worst of its parts; values as in glove
    glove (A,N,2)                            right, left: 0 checked against the picture, 1 hidden, 2 CONFLICT, 3 unclear
    R (A,N,3,3), T (A,N,3), pose (A,N,130), fingers (A,N,54), bone (A,28), shape (A,45), size (A)
                                             X = size * R @ body(pose, fingers, bone, shape) + T; see core.body.Body.mesh
    shared                                   canvas height error (m), camera moves a, b (sd; Camera.moved)
"""
import cv2
import numpy as np

from core.body import NAMES, P, ROOT, rotation
from core.evidence import CHECKED

BONES = [tuple(P[i] for i in b.split("-")) for b in (
    "nose-l_shoulder nose-r_shoulder l_shoulder-r_shoulder l_shoulder-l_elbow l_elbow-l_wrist l_wrist-l_fist "
    "r_shoulder-r_elbow r_elbow-r_wrist r_wrist-r_fist l_shoulder-l_hip r_shoulder-r_hip l_hip-r_hip l_hip-l_knee "
    "l_knee-l_ankle l_ankle-l_heel l_heel-l_big_toe r_hip-r_knee r_knee-r_ankle r_ankle-r_heel r_heel-r_big_toe").split()]


def save(pipe, path):
    fit, shot = pipe.fit, pipe.shot
    A, T, N = fit.A, fit.T, len(shot.repeats)
    r = fit.result()
    n = lambda v: v.detach().cpu().numpy()
    X = n(r["X"])
    at = {int(f): i for i, f in enumerate(shot.frames)}
    shown = np.array([int(shot.repeats[f]) for f in range(N)])
    lo, hi = shot.frames[0], shot.all_frames[-1]
    valid = np.array([lo <= f <= hi and shown[f] in at for f in range(N)])
    row = np.array([at.get(int(shown[f]), 0) for f in range(N)])

    def full(v):                                                            # (A,T,...) -> (A,N,...)
        v = np.asarray(v)[:, row].copy()
        if v.dtype.kind == "f":
            v[:, ~valid] = np.nan
        return v

    x = fit.x
    pose = fit.pose0.index_add(1, fit.body.pose_cols, x[:, 3:-3])
    two = lambda v: n(v).reshape(T, A, *v.shape[1:]).swapaxes(0, 1)
    seen = np.stack([pipe.found[a]["w"] for a in range(A)])
    guess = pipe.maps.seen[:, :, :25] < .4
    names = [n for n in CHECKED if n in pipe.report[0]]
    out = dict(names=np.array(NAMES), valid=valid, shown=shown, joints=full(X), joints_px=full(pipe.picture(fit)),
               sd=full(n(r["sd"])), evidence=full(seen), guessed=full(guess),
               glove=full(np.stack([np.stack([q[s + "_fist"]["verdict"] for s in "rl"], -1) for q in pipe.report])),
               arm=full(np.stack([np.stack([q[s + "_arm"]["verdict"] for s in "rl"], -1) for q in pipe.report])),
               checked=np.array(names), verdict=full(np.stack([np.stack([q[j]["verdict"] for j in names], -1) for q in pipe.report])),
               R=full(two(rotation(x[:, :3]) @ fit.R0)), T=full(two(x[:, -3:])), pose=full(two(pose)), fingers=full(two(fit.fingers)),
               bone=n(fit.body.bone0 + r["shared"][:, :28]), shape=np.stack([p["shape"] for p in shot.people]),
               size=n(fit.body.k * r["shared"][:, 28].exp()), shared=np.array([r["canvas"], *n(r["camera"])]), fps=shot.fps, time=shot.time,
               picture_frames=shot.frames)
    np.savez_compressed(path, **out)
    return out


STATE = {1: (170, 170, 170), 2: (0, 0, 255), 3: (0, 165, 255)}                 # hidden grey, conflict red, unclear orange


def skeleton(im, uv, colour, glove=None, arm=None, thick=2):
    """glove, arm: verdicts (right, left); doubtful ones are drawn in the colours of STATE."""
    plain = colour
    for a, b in BONES:
        colour = plain
        for i, s in enumerate("rl"):
            if arm is not None and int(arm[i]) and b in (P[s + "_elbow"], P[s + "_wrist"], P[s + "_fist"]):
                colour = STATE[int(arm[i])]
        if np.isfinite(uv[[a, b]]).all():
            cv2.line(im, tuple(np.round(uv[a]).astype(int).tolist()), tuple(np.round(uv[b]).astype(int).tolist()), colour, thick,
                     cv2.LINE_AA)
    for i, s in enumerate("rl"):
        c = uv[P[s + "_fist"]]
        if not np.isfinite(c).all():
            continue
        c = tuple(np.round(c).astype(int).tolist())
        v = 0 if glove is None else int(glove[i])
        ring = STATE.get(v, plain)
        cv2.circle(im, c, 13, ring, 3, cv2.LINE_AA)
        cv2.putText(im, s.upper(), (c[0] - 7, c[1] + 7), 0, .6, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def old_points(clip):
    """The points of today's pipeline in the picture: per fighter {frame: (25,2)}."""
    import pickle
    from core.body import pick
    files = sorted((ROOT / "out" / clip).glob("cache_3d_sam3d_*.pkl"), key=lambda p: p.stat().st_mtime)
    out = []
    for r in pickle.loads(files[-1].read_bytes()).values():
        X = pick(r["kp3d_cam"])
        f = np.ravel(r["focal"]).astype(float) * np.ones(len(X))
        uv = np.array([960, 540]) + f[:, None, None] * X[..., :2] / X[..., 2:]
        out.append({int(a): b for a, b in zip(r["frames"], uv)})
    return out


def sheet(clip, frames, new, path, old=None, box=None, columns=4, width=480):
    """Enlarged cut-outs side by side: plain, old, new for each frame. new: (A,N,25,2); box: half size in pixels."""
    video, tiles = cv2.VideoCapture(str(ROOT / "out" / clip / "video.mp4")), []
    for f in frames:
        video.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = video.read()
        uv = new["joints_px"][:, f]
        c = np.nanmean(uv[:, :11], (0, 1))
        h = box or 260
        x0, y0 = (int(np.clip(v - h, 0, m - 2 * h)) for v, m in zip(c, (1920, 1080)))
        row = [im.copy()]
        if old is not None:
            q = im.copy()
            for a, col in enumerate(((0, 255, 0), (255, 0, 255))):
                if f in old[a]:
                    skeleton(q, old[a][f], col)
            row.append(q)
        q = im.copy()
        for a, col in enumerate(((0, 255, 0), (255, 0, 255))):
            skeleton(q, uv[a], col, new["glove"][a, f], new["arm"][a, f] if "arm" in new else None)
        row.append(q)
        for name, q in zip(("picture", "old", "new") if old is not None else ("picture", "new"), row):
            q = cv2.resize(q[y0:y0 + 2 * h, x0:x0 + 2 * h], (width, width), interpolation=cv2.INTER_AREA)
            cv2.putText(q, f"f{f} {name}", (8, 22), 0, .65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(q, f"f{f} {name}", (8, 22), 0, .65, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(q)
    n = columns
    while len(tiles) % n:
        tiles.append(np.zeros_like(tiles[0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + n]) for i in range(0, len(tiles), n)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
