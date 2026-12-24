"""Makes the weights of core.detect (models/glove_net.pt) and the measured errors of SAM 3D Body (core/prior.npz), from
rendered fights only. Nothing is downloaded, no real picture is labelled.

    python -m core.train_detect poses                          fits both clips; their motion is the raw material
    python -m core.train_detect draw --name 1 --minutes 8      renders cut-outs with truth (0.4 s per picture); repeat
    python -m core.train_detect draw --name test --held --seed 900 --minutes 2
    python -m core.train_detect train --minutes 40             uses all drawn sets; --more continues from the present weights
    python -m core.train_detect prior --minutes 6              SAM 3D Body on fresh renders -> core/prior.npz

Everything lies in out/bench/train. Poses of the frames in HELD are never trained on.
"""
import argparse
import contextlib
import io
import sys
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as nnf

from core.body import HIPS, P, ROOT, load_model, pick, rotation, sam_rotation
sys.path.insert(0, str(ROOT / "third_party" / "sam-3d-body"))
from core.detect import (GRID, HALVES, HINTS, MIDDLES, N_OUT, REDUCED, SIDE, WEIGHTS, Backbone, GloveNet,  # noqa: E402
                         at, cut, frame, load_net, peaks, to_cut)

FOLDER = ROOT / "out" / "bench" / "train"
HELD = {"yt_0vnOfawuQF4_5-13": ((52, 110), (380, 430)), "yt_isLkzN3d7rA": ((1000, 1035),)}
POSE = ("R", "pose", "T", "fingers", "bone", "size", "shape")
STEPS = 9500                                                    # length of the learning-rate curve


def make_poses():
    """Quick fits of the clips with the network's own points: body motion to pose the rendered fighters."""
    from core.fit import ShotFit
    from core.init import load_shot
    from core.synth import make_plates
    model = load_model()
    for clip in HELD:
        shot = load_shot(clip, model)
        fit = ShotFit(shot, model)
        fit.run(log=False)
        n = lambda v: v.detach().cpu().numpy()
        two = lambda v: n(v).reshape(fit.T, 2, *v.shape[1:])
        shared = fit.s[:-3].view(2, -1)
        there = np.all([p["valid"] > 0 for p in shot.people], 0)                    # both fighters really seen
        np.savez(FOLDER / f"pose_{clip}.npz", R=two(rotation(fit.x[:, :3]) @ fit.R0)[there], T=two(fit.x[:, -3:])[there],
                 pose=two(fit.pose0.index_add(1, fit.body.pose_cols, fit.x[:, 3:-3]))[there], fingers=two(fit.fingers)[there],
                 bone=n(fit.body.bone0 + shared[:, :28]), size=n(fit.body.k * shared[:, 28].exp()),
                 shape=np.stack([p["shape"] for p in shot.people]), frames=shot.frames[there])
    np.save(FOLDER / "plates.npy", np.concatenate([make_plates(c) for c in HELD]))


def renderer(held):
    from core.synth import Renderer
    poses = []
    for clip, parts in HELD.items():
        z = np.load(FOLDER / f"pose_{clip}.npz")
        k = np.any([(z["frames"] >= a) & (z["frames"] <= b) for a, b in parts], 0) == held
        poses.append({n: z[n][k] if n in POSE[:4] else z[n] for n in POSE})
    return Renderer(load_model(), poses, np.load(FOLDER / "plates.npy"))


def example(picture, truth, a, rng):
    """Cut-out of fighter a with rough hints as the fit will give them (3 cm wrong per point, 3 cm as a whole)."""
    q, o = truth["people"][a], truth["people"][1 - a]
    px = truth["f"] / np.linalg.norm(truth["C"])                                    # pixels per metre
    rough = lambda uv: uv + (rng.normal(0, .03, uv.shape) + rng.normal(0, .03, (1, 2))) * px
    c, s = frame(rough(q["uv"]))
    c, s = c + rng.normal(0, .05, 2) * s, s * rng.uniform(.85, 1.2)
    fists = slice(P["r_fist"], P["l_fist"] + 1)
    join = lambda k: np.concatenate([q[k], o[k][fists]])
    return dict(img=cut(picture, c, s), own=to_cut(rough(q["uv"][HINTS]), c, s), other=to_cut(rough(o["uv"][HINTS]), c, s),
                uv=to_cut(join("uv"), c, s), seen=join("seen"), depth=join("depth"), glove=np.r_[q["glove"], o["glove"]],
                px=px * SIDE / s)


def draw(name, held, seed, minutes):
    backbone, r, rng = Backbone(), renderer(held), np.random.default_rng(seed)
    path, done, raw = FOLDER / "pca.pt", [], []
    reduce = torch.load(path) if path.exists() else None
    start = time.time()
    while time.time() - start < minutes * 60:
        batch = [example(*scene, a, rng) for scene in (r.scene(rng) for _ in range(4)) for a in (0, 1)]
        f = backbone(torch.as_tensor(np.stack([b["img"] for b in batch])).cuda().permute(0, 3, 1, 2).float() / 255)
        if reduce is None:                                                          # main directions of the features
            raw.append(f.permute(0, 2, 3, 1).reshape(-1, 1280)[::4].cpu())
            if len(raw) >= 20:
                q = torch.cat(raw).cuda()
                U, S, _ = torch.linalg.svd((q - q.mean(0)).T @ (q - q.mean(0)) / len(q))
                reduce = dict(mean=q.mean(0).cpu(), comp=(U[:, :REDUCED] / S[:REDUCED].sqrt().clamp_min(1e-3)).cpu())
                torch.save(reduce, path)
            continue
        g = torch.einsum("bchw,cd->bdhw", f - reduce["mean"].cuda()[:, None, None], reduce["comp"].cuda())
        for b, x in zip(batch, g.half().cpu().numpy()):
            done.append(dict(b, feat=x))
    np.savez(FOLDER / f"set_{name}.npz", **{k: np.stack([d[k] for d in done]) for k in done[0]})
    print(len(done), "cut-outs")


def load_sets(test):
    """All drawn sets; the middles of the arm parts are added as points."""
    Z = [np.load(p) for p in sorted(FOLDER.glob("set_*.npz")) if ("test" in p.name) == test]
    D = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files}
    halves = np.array([HALVES[m] for m in MIDDLES])
    for k in ("uv", "seen", "depth"):
        D[k] = np.concatenate([D[k], D[k][:, halves].mean(2)], 1).astype(np.float32)
    return D


def pick_batch(D, i, blur):
    c = lambda k: torch.as_tensor(D[k][i]).cuda().float()
    im, own, other = c("img").permute(0, 3, 1, 2) / 255, c("own"), c("other")
    if blur:
        im = (im * (1 + .125 * torch.randn(len(i), 3, 1, 1).cuda()) + .05 * torch.randn(len(i), 1, 1, 1).cuda()).clamp(0, 1)
        own, other = own + 3 * torch.randn_like(own), other + 3 * torch.randn_like(other)
    return im, c("feat"), own, other, c("uv"), c("seen"), c("depth")


def loss_of(logp, seen_map, depth_map, uv, seen, depth, weight):
    g = (torch.arange(GRID, device=uv.device) + .5) * SIDE / GRID
    inside = ((uv > 2) & (uv < SIDE - 2)).all(-1).float()
    x, y = torch.exp(-.5 * ((g - uv[..., :1]) / 5) ** 2), torch.exp(-.5 * ((g - uv[..., 1:]) / 5) ** 2)
    goal = y[..., :, None] * x[..., None, :]
    goal = goal / goal.sum((2, 3), keepdim=True).clamp_min(1e-6)
    w = weight * inside * (.4 + .6 * seen)
    place = (-(goal * logp).sum((2, 3)) * w).sum() / w.sum()
    visible = nnf.binary_cross_entropy_with_logits(at(seen_map, uv), seen, weight=weight * inside)
    far = (nnf.smooth_l1_loss(at(depth_map, uv), depth, beta=.05, reduction="none") * weight * inside).mean()
    return place + .5 * visible + 3 * far


@torch.no_grad()
def judge(net, D):
    """Error in cm on poses that were never trained on: gloves by visible share, elbows, other body points."""
    net.eval()
    E = []
    for j in range(0, len(D["img"]), 16):
        im, f, own, other, uv, _, _ = pick_batch(D, np.arange(j, min(j + 16, len(D["img"]))), False)
        with torch.autocast("cuda", torch.bfloat16):
            logp = net(im, f, own, other)[0]
        q = peaks(logp.float().flatten(0, 1))[0].view(len(im), N_OUT, -1, 2)[:, :, 0]
        E.append((q - uv).norm(dim=-1).cpu().numpy())
    net.train()
    E = np.concatenate(E) / D["px"][:, None] * 100
    inside = ((D["uv"] > 2) & (D["uv"] < SIDE - 2)).all(-1)
    fists, elbows, g = [P["r_fist"], P["l_fist"]], [P["r_elbow"], P["l_elbow"]], D["glove"][:, :2]
    text = lambda e, m: f"{np.median(e[m]):.1f} cm, {100 * (e[m] < 8).mean():.0f} % < 8 cm"
    e, ok = E[:, fists], inside[:, fists]
    return (f"gloves clear {text(e, ok & (g > .7))} | partly {text(e, ok & (g > .25) & (g <= .7))} | hidden "
            f"{text(e, ok & (g <= .25))} | elbows {text(E[:, elbows], inside[:, elbows])} | other points "
            f"{np.median(E[:, :21][inside[:, :21] & (D['seen'][:, :21] > 0)]):.1f} cm")


def train(minutes, more, out):
    start = time.time()
    D, V = load_sets(False), load_sets(True)
    net = GloveNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=.02)
    step = 0
    if more:
        q = load_net()[2]
        net.load_state_dict(q["net"])
        opt.load_state_dict(q["opt"])
        step = q["step"]
    rng, weight = np.random.default_rng(step), torch.ones(N_OUT).cuda()
    weight[[P["r_elbow"], P["l_elbow"], P["r_wrist"], P["l_wrist"]]] = 2
    weight[27:] = 2
    weight[[P["r_fist"], P["l_fist"], 25, 26]] = 4
    while time.time() - start < minutes * 60 and step < STEPS:
        for g in opt.param_groups:
            g["lr"] = 3e-4 * min(1, step / 300) * (.5 * (1 + np.cos(np.pi * step / STEPS)) + .01)
        im, f, own, other, uv, seen, depth = pick_batch(D, np.sort(rng.integers(0, len(D["img"]), 16)), True)
        if rng.random() < .2:                                                       # must also see by itself
            f = f * 0
        with torch.autocast("cuda", torch.bfloat16):
            logp, s, d = net(im, f, own, other)
        opt.zero_grad()
        loss_of(logp.float(), s.float(), d.float(), uv, seen, depth, weight).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        step += 1
        if step % 1000 == 0:
            print(step, judge(net, V), flush=True)
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, features=True, reduce=torch.load(FOLDER / "pca.pt")), out)
    print(f"{step} steps, {len(D['img'])} cut-outs ->", out, "\n", judge(net, V))


def measure_sam(minutes):
    """SAM 3D Body on fresh renders: how wrong are its joint angles, and how much of the camera's tilt does it miss?"""
    from scipy.spatial.transform import Rotation
    from core.init import SIDES, between
    from ma import pose3d_sam
    with contextlib.redirect_stdout(io.StringIO()):
        est = pose3d_sam.load()
    r, rng, rows, start = renderer(False), np.random.default_rng(777), [], time.time()
    centre = np.array([960, 540])
    while time.time() - start < minutes * 60:
        picture, truth = r.scene(rng)
        R, pose = r._last[:2]
        box = np.array([q["box"] for q in truth["people"]])
        h = (box[:, 3] - box[:, 1])[:, None]
        if (h < 250).any():
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            res = est.process_one_image(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), inference_type="body",
                                        bboxes=(box + rng.normal(0, .015, box.shape) * h).astype(np.float32))
        for a, x in enumerate(res):
            q = x["pred_keypoints_3d"][[9, 10]].mean(0) + x["pred_cam_t"]
            s = q[:2] / q[2]
            true_s = float(np.ravel(x["focal_length"])[0]) * s / truth["f"]
            turn = between(np.r_[s, 1][None], np.r_[true_s, 1][None])[0]
            mine = turn @ np.diag(SIDES) @ sam_rotation(np.asarray(x["global_rot"])[None])[0]
            real = truth["R"] @ R[a].cpu().numpy()
            rows.append((np.asarray(x["body_pose_params"])[:130] - pose[a].cpu().numpy()[:130],
                         Rotation.from_matrix(mine @ real.T).as_rotvec(), np.arcsin(-truth["R"][2, 1]),
                         np.mean(truth["people"][a]["seen"]), -real[1, 1]))
    e, rot, pitch, seen, upright = (np.array(v) for v in zip(*rows))
    ok = (seen > .6) & (upright > .7)
    from core.body import Body
    col = Body(load_model(), torch.zeros(1, 45), torch.zeros(1, 28)).pose_cols.numpy()
    e = (e[ok][:, col] + np.pi) % (2 * np.pi) - np.pi
    rot, pitch = rot[ok], pitch[ok]
    good = np.abs(rot).max(1) < np.pi / 4
    tilt = np.linalg.lstsq(np.c_[pitch, np.ones(len(pitch))][good], rot[good, 0], rcond=None)[0]
    mean = np.median(e, 0)
    sd = np.maximum(1.4826 * np.median(np.abs(e - mean), 0), .6 * e.std(0).clip(0, .6))
    np.savez(ROOT / "core" / "prior.npz", pose_sd=np.sqrt(sd ** 2 + .03 ** 2), pose_mean=mean, tilt=tilt)
    print(f"{len(e)} bodies; tilt error {tilt[0]:.2f} x camera pitch {np.degrees(tilt[1]):+.1f} deg; joint angles off by "
          f"{np.degrees(np.median(sd)):.1f} deg (median joint)")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=("poses", "draw", "train", "prior"))
    a.add_argument("--name", default="1")
    a.add_argument("--held", action="store_true", help="draw the test set from the poses that are never trained on")
    a.add_argument("--seed", type=int)
    a.add_argument("--minutes", type=float, default=8)
    a.add_argument("--more", action="store_true")
    a.add_argument("--out", default=str(WEIGHTS))
    a = a.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.9)
    if a.what == "poses":
        make_poses()
    elif a.what == "draw":
        draw(a.name, a.held, a.seed if a.seed is not None else sum(a.name.encode()), a.minutes)
    elif a.what == "train":
        train(a.minutes, a.more, a.out)
    else:
        measure_sam(a.minutes)


if __name__ == "__main__":
    main()
