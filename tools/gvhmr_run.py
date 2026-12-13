"""Run GVHMR (world-grounded human motion, SIGGRAPH Asia 2024) on OUR fighter tracks and OUR camera motion.

Runs in .venv-gvhmr with cwd = third_party/GVHMR (its configs/checkpoints are relative to that folder).
Input job (npz): video path, per person frames + boxes, camera rotation per frame (frame cam -> reference cam),
zoom per frame, focal (px). GVHMR was trained at 30 fps, so 60 fps clips are sampled every 2nd frame.
Output (npz per person): SMPL-X params in camera and world (gravity-aligned) coords, 24 SMPL joints in both,
the sampled video frame numbers, and GVHMR's per-joint "static" confidence (its foot-contact signal) if present.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

GV = Path(__file__).resolve().parent.parent / "third_party" / "GVHMR"
sys.path.insert(0, str(GV))


def write_clip(video, frames, path, fps=30):
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    want, fi = set(frames), 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    fi = frames[0]
    while fi <= frames[-1]:
        ok, im = cap.read()
        if not ok:
            break
        if fi in want:
            out.write(im)
        fi += 1
    out.release()
    cap.release()
    return w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    job = json.loads(Path(a.job).read_text(encoding="utf-8"))
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import hydra
    from hydra import compose, initialize_config_module
    from hmr4d.configs import register_store_gvhmr
    from hmr4d.utils.preproc import Extractor, VitPoseExtractor
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from hmr4d.utils.geo_transform import compute_cam_angvel
    from hmr4d.utils.smplx_utils import make_smplx
    from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL  # noqa: F401  (registers the demo model config)

    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=["video_name=job", "static_cam=False", "use_dpvo=False"])
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model = model.eval().cuda()
    smplx = make_smplx("supermotion").cuda()
    smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
    J_reg = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt").cuda()

    R_all = np.array(job["cam_R"])          # (n_video_frames, 3, 3) frame camera -> reference camera
    zoom = np.array(job["zoom"])
    for role, p in job["people"].items():
        fr = np.array(p["frames"])
        boxes = np.array(p["boxes"], float)
        step = int(job.get("step", 1))
        sub = np.arange(fr[0], fr[-1] + 1, step)
        bx = np.stack([np.interp(sub, fr, boxes[:, k]) for k in range(4)], 1)   # gaps: interpolated boxes
        clip = out_dir / f"_{role}.mp4"
        w, h = write_clip(job["video"], list(map(int, sub)), clip)
        bbx_xys = get_bbx_xys_from_xyxy(torch.tensor(bx).float(), base_enlarge=1.2).float()
        vitpose = VitPoseExtractor().extract(str(clip), bbx_xys)
        feats = Extractor().extract_video_features(str(clip), bbx_xys)
        R_w2c = torch.tensor(R_all[sub]).float().transpose(1, 2)
        K = torch.zeros(len(sub), 3, 3)
        K[:, 0, 0] = K[:, 1, 1] = torch.tensor(job["focal"] * zoom[sub]).float()
        K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = w / 2, h / 2, 1
        data = {"length": torch.tensor(len(sub)), "bbx_xys": bbx_xys, "kp2d": vitpose, "K_fullimg": K,
                "cam_angvel": compute_cam_angvel(R_w2c), "f_imgseq": feats}
        with torch.no_grad():
            pred = model.predict(data, static_cam=False)
            res = {"frames": sub, "kp2d_vitpose": vitpose.cpu().numpy(), "K": K.numpy()}
            for space in ("global", "incam"):
                prm = {k: v.cuda() for k, v in pred[f"smpl_params_{space}"].items()}
                verts = smplx(**prm).vertices
                verts = torch.stack([smplx2smpl @ v for v in verts])
                res[f"joints_{space}"] = torch.einsum("jv,lvi->lji", J_reg, verts).cpu().numpy()
                for k, v in prm.items():
                    res[f"{space}_{k}"] = v.cpu().numpy()
            no = pred.get("net_outputs", {})
            for k in ("static_conf_logits", "pred_static_conf", "static_conf"):
                if k in no:
                    res["static_conf"] = torch.sigmoid(no[k][0]).cpu().numpy() if "logits" in k else no[k][0].cpu().numpy()
                    break
        np.savez(out_dir / f"gvhmr_{role}.npz", **res)
        print(f"gvhmr {role}: {len(sub)} frames -> {out_dir / f'gvhmr_{role}.npz'}  keys {sorted(no.keys())[:12]}")
        clip.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
