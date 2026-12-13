"""Before/after metrics for the per-clip optimisation on cached SAM output."""
import pickle
import sys

import numpy as np

from ma import pose3d_sam as S, refine as RF, landmarks as LM


def metrics(r, kp2d, fps, size):
    kp = r["kp3d"] + r["cam_t"][:, None]
    f = r["focal"].reshape(-1, 1)
    p = kp[:, RF.COCO_TO_MHR70]
    uv = np.stack([f * p[..., 0] / p[..., 2] + size[0] / 2, f * p[..., 1] / p[..., 2] + size[1] / 2], -1)
    c = kp2d[:, :, 2] > 0.5
    err = np.linalg.norm(uv - kp2d[:, :, :2], axis=-1)[c]
    acc = np.linalg.norm(kp[2:] - 2 * kp[1:-1] + kp[:-2], axis=-1) * fps * fps
    con = RF.detect_contacts(kp, fps)
    both = con["l"] & con["r"]
    d = np.linalg.norm(kp[:, RF.FEET["l"]].mean(1) - kp[:, RF.FEET["r"]].mean(1), axis=1)
    dd = np.abs(np.gradient(d)) * fps
    return dict(reproj_px_median=round(float(np.median(err)), 1), reproj_px_p90=round(float(np.percentile(err, 90)), 1),
                joint_acc_median=round(float(np.median(acc)), 1), joint_acc_p95=round(float(np.percentile(acc, 95)), 1),
                feet_dist_change_cm_s_median=round(float(np.median(dd[both]) * 100), 1) if both.any() else None,
                feet_dist_change_cm_s_p90=round(float(np.percentile(dd[both], 90) * 100), 1) if both.any() else None)


if __name__ == "__main__":
    clip = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 250
    raws = pickle.load(open(f"out/{clip}/cache_sam_raw_1.pkl", "rb"))
    tracks = pickle.load(open(f"out/{clip}/cache_tracks.pkl", "rb"))
    tid = list(raws)[0]
    r = raws[tid]
    lk = {int(f): i for i, f in enumerate(tracks[tid]["frames"])}
    kp2d = np.stack([tracks[tid]["kp"][lk[int(f)]] for f in r["frames"]])
    import cv2
    cap = cv2.VideoCapture(f"videos/{clip}.mp4")
    size, fps = (int(cap.get(3)), int(cap.get(4))), cap.get(5)
    print("before:", metrics(r, kp2d, fps, size))
    est = S.load()
    lm = LM.load()
    rr = RF.refine(r, kp2d, est, fps, np.array([lm[k]["vertex"] for k in lm]), size=size, iters=iters)
    print("after: ", metrics(rr, kp2d, fps, size))
