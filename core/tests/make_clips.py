"""Test clips with exactly known motion: motion of a real fit + added punches to the opponent's head, rendered in new clothes
through the real camera, then the real SAM 3D Body and YOLO on the pictures.

    python -m core.tests.make_clips <folder with pose_<clip>.npz and plates.npy> [names]     -> out/bench/clip_{A,C,D,E,G}.pkl

The poses of C, E and G are never used to train core.detect; those of A and D are, but in other clothes, views and light.
"""
import contextlib
import io
import pickle
import sys
import time

import cv2
import numpy as np
import torch

from core.body import P, ROOT, load_model
from core.synth import SIZE, Renderer

TYSON, ALI = "yt_0vnOfawuQF4_5-13", "yt_isLkzN3d7rA"
CLIPS = dict(A=(TYSON, 140, 215, 11), C=(TYSON, 380, 430, 13), D=(ALI, 640, 760, 14),     # frames, seed
             E=(TYSON, 52, 110, 15), G=(ALI, 1000, 1035, 16))
RAISED = "EG"                                                    # clips whose punches come with the elbow out or above


def punches(r, q, rng, who, raised=False):
    """Adds straight and curved punches that end on the head of the other one. q: R, pose, T, F of all pictures."""
    n = len(q["R"])
    hits = []
    every, half = 16, 7
    for k, t0 in enumerate(range(10, n - 6, every)):
        a, side = int(rng.integers(2)), int(rng.integers(2))
        angle = rng.uniform(60, 150) if raised else None                         # hook ... overhand
        off = torch.as_tensor(rng.normal(0, .06, 3), device=r.dev, dtype=torch.float32)
        for t in range(max(0, t0 - half), min(n, t0 + half + 1)):
            X = r._points(q["R"][t], q["pose"][t], q["T"][t], q["F"][t], who)
            fist = X[a, P["lr"[side] + "_fist"]]
            head = X[1 - a, [P["l_ear"], P["r_ear"], P["nose"]]].mean(0) + off
            d = head - X[a, P["lr"[side] + "_shoulder"]]
            head = head - d * max(0., 1 - .68 / float(d.norm()))                 # not further than the arm is long
            s = .5 + .5 * np.cos(np.pi * (t - t0) / half)
            goal, elbow = fist + s ** 1.5 * (head - fist), None
            if raised:
                now = X[a, P["lr"[side] + "_elbow"]]
                elbow = now + min(1., 2 * s) * (r._swing(X[a], side, goal, angle) - now)
            q["pose"][t, a] = r._reach(q["R"][t, a], q["pose"][t, a], q["T"][t, a], q["F"][t, a], who[a], side, goal, elbow)
        hits.append((t0, a, side))
    return hits


def render(r, folder, name):
    clip, lo, hi, seed = CLIPS[name]
    rng = np.random.default_rng(seed)
    z, cam = np.load(f"{folder}/pose_{clip}.npz"), np.load(ROOT / "out" / clip / "camera_v2.npz")
    m = (z["frames"] >= lo) & (z["frames"] <= hi)
    frames = z["frames"][m]
    q = {a: torch.as_tensor(z[b][m], dtype=torch.float32, device=r.dev) for a, b in
         dict(R="R", pose="pose", T="T", F="fingers").items()}
    c = list(p for p in (TYSON, ALI)).index(clip)
    who = torch.tensor([2 * c, 2 * c + 1], device=r.dev)
    hits = punches(r, q, rng, who, name in RAISED)
    good = np.nonzero(cam["valid"])[0]
    pick28 = good[np.linspace(0, len(good) - 1, 28).astype(int)]
    targets = pick28[np.linspace(1, 26, 6).astype(int)]
    j = int(np.abs(targets - (lo + hi) / 2).argmin())
    plate, g = r.plates[6 * c + j], targets[j]
    looks = [r.outfit(rng) for _ in range(2)]
    light = dict(ambient=.45, lamps=[(r._t(np.array(d) / np.linalg.norm(d)), .4) for d in ((.5, 1.5, .8), (-.8, 1.5, -.2))])
    out = []
    n = len(frames)
    for i, f in enumerate(frames):
        moments = []
        for u in np.linspace(-.35, .35, 9):                                       # shutter open 70 % of the time
            v, k0 = (u, i) if 0 <= i + u <= n - 1 else (0, i)
            k0 = i if v >= 0 else i - 1
            k0 = min(k0, n - 2)
            v = i + v - k0
            mix = lambda a: a[k0] + float(v) * (a[k0 + 1] - a[k0])
            U, _, Vt = torch.linalg.svd(mix(q["R"]))
            R, pose, T, F = U @ Vt, mix(q["pose"]), mix(q["T"]), mix(q["F"])
            moments.append([r.surface(R[a], pose[a], T[a], F[a], int(who[a]), looks[a]) for a in (0, 1)])
        K = cam["K"][f]
        H = K @ cam["R"][f] @ cam["R"][g].T @ np.linalg.inv(cam["K"][g])
        bg = r._t(cv2.warpPerspective(plate, H, SIZE, borderMode=cv2.BORDER_REPLICATE)[:, :].astype(np.float32) / 255)
        centre = r._t(K[:2, 2])
        picture, info = r.paint(moments, float(K[0, 0]), r._t(cam["R"][f]), r._t(cam["C"]), centre, bg.reshape(-1, 3),
                                light, 4)
        lab = r.labels(moments[4], info, float(K[0, 0]), cam["R"][f], cam["C"])
        im = r.film(picture, np.random.default_rng(seed))
        out.append(dict(image=cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], people=lab["people"]))
    height = [float(r.sizes[w] * r.standing[w]) for w in who.tolist()]
    return dict(name=name, clip=clip, frames=frames, pictures=out, hits=hits, f=cam["K"][frames, 0, 0], R=cam["R"][frames],
                C=cam["C"], c=cam["K"][frames[0], :2, 2], half=float(cam["half"]), height=height, true=
                {k: v.cpu().numpy() for k, v in q.items()}, bone=r.body.bone0[who].cpu().numpy(),
                shape=r.body.shapes[who.cpu()].numpy())


def detect(clips):
    """SAM (as in the pipeline: own focal length guess) and YOLO on the rendered pictures."""
    from ma import pose3d_sam
    from ultralytics import YOLO
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        est, yolo = pose3d_sam.load(), YOLO(str(ROOT / "models/yolo11m-pose.pt"))
    names = dict(kp3d="pred_keypoints_3d", cam_t="pred_cam_t", focal="focal_length", global_rot="global_rot",
                 body_pose="body_pose_params", hand_pose="hand_pose_params", shape="shape_params", scale="scale_params")
    for z in clips.values():
        rng = np.random.default_rng(1)
        raw, kps = [{k: [] for k in names} for _ in range(2)], [{}, {}]
        for f, p in zip(z["frames"], z["pictures"]):
            im = cv2.imdecode(p["image"], 1)
            box = np.array([q["box"] for q in p["people"]])
            h = (box[:, 3] - box[:, 1])[:, None]
            noisy = (box + rng.normal(0, .015, box.shape) * h).astype(np.float32)
            with contextlib.redirect_stdout(io.StringIO()):
                res = est.process_one_image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), bboxes=noisy, inference_type="body")
            for a in (0, 1):
                for k, v in names.items():
                    raw[a][k].append(np.asarray(res[a][v]))
            y = yolo(im, verbose=False, imgsz=960)[0]
            yb, yk = y.boxes.xyxy.cpu().numpy(), y.keypoints.data.cpu().numpy()
            for a in (0, 1):
                b = box[a]
                if not len(yb):
                    continue
                I = (np.minimum(b[2], yb[:, 2]) - np.maximum(b[0], yb[:, 0])).clip(0) * (
                    np.minimum(b[3], yb[:, 3]) - np.maximum(b[1], yb[:, 1])).clip(0)
                iou = I / ((b[2] - b[0]) * (b[3] - b[1]) + (yb[:, 2] - yb[:, 0]) * (yb[:, 3] - yb[:, 1]) - I)
                if iou.max() > .5:
                    kps[a][int(f)] = yk[int(iou.argmax())]
        z["raw"] = [{**{k: np.array(v) for k, v in r.items()}, "frames": z["frames"]} for r in raw]
        z["kp"] = kps
        (ROOT / "out/bench" / f"clip_{z['name']}.pkl").write_bytes(pickle.dumps(z))


def main():
    folder, names = sys.argv[1], sys.argv[2:] or list(CLIPS)
    sys.path.insert(0, folder)
    torch.cuda.set_per_process_memory_fraction(.9)
    poses = []
    for c in (TYSON, ALI):
        z = np.load(f"{folder}/pose_{c}.npz")
        poses.append({k: z[k] for k in ("R", "pose", "T", "fingers", "bone", "size", "shape")})
    t = time.time()
    model = load_model()
    r = Renderer(model, poses, np.load(f"{folder}/plates.npy"))
    y = [r.vertices(r.body.parameters(torch.zeros(1, 130, device=r.dev), torch.zeros(1, 54, device=r.dev), r.body.bone0[a:a + 1]),
                    r.body.shapes[a].float().to(r.dev)[None])[0][0, :, 1] for a in range(4)]
    r.standing = [float(v.max() - v.min()) for v in y]
    clips = {n: render(r, folder, n) for n in names}
    print("rendered", {n: len(c["frames"]) for n, c in clips.items()}, "heights", [c["height"] for c in clips.values()],
          round(time.time() - t), "s", flush=True)
    del r, model
    torch.cuda.empty_cache()
    detect(clips)
    print("done", round(time.time() - t), "s")
    ims = [cv2.resize(cv2.imdecode(c["pictures"][c["hits"][k][0]]["image"], 1), (800, 450)) for c in clips.values() for k in (0, 1)]
    cv2.imwrite(f"{folder}/clips.jpg", np.vstack([np.hstack(ims[i:i + 2]) for i in range(0, len(ims), 2)]))


if __name__ == "__main__":
    main()
