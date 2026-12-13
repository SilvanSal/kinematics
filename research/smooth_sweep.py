"""How much smoothing does the optimiser need? Sweep the joint-acceleration weight on cached SAM output and report
2D fit (precision), jitter, and head angular speed (do fast head snaps survive?)."""
import pickle
import sys

import numpy as np

from ma import pose3d_sam as S, refine as RF, landmarks as LM
from research.refine_eval import metrics

K = S.K


def head_speed(kp, fps):
    em = (kp[:, K["l_ear"]] + kp[:, K["r_ear"]]) / 2
    f = kp[:, K["nose"]] - em
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(f[1:] * f[:-1], 1), -1, 1))) * fps


if __name__ == "__main__":
    clip, tid = sys.argv[1], int(sys.argv[2])
    weights = [float(x) for x in sys.argv[3].split(",")]
    raws = pickle.load(open(f"out/{clip}/cache_sam_raw_{sys.argv[4]}.pkl", "rb"))
    tracks = pickle.load(open(f"out/{clip}/cache_tracks.pkl", "rb"))
    tracks = tracks.get("tracks", tracks)
    r = raws[tid]
    lk = {int(f): i for i, f in enumerate(tracks[tid]["frames"])}
    kp2d = np.stack([tracks[tid]["kp"][lk[int(f)]] for f in r["frames"]])
    import cv2
    cap = cv2.VideoCapture(f"out/{clip}/video.mp4")
    size, fps = (int(cap.get(3)), int(cap.get(4))), cap.get(5)
    hs = head_speed(r["kp3d"], fps)
    print("raw SAM:", metrics(r, kp2d, fps, size), "head deg/s p95 %.0f p99 %.0f" % tuple(np.percentile(hs, [95, 99])), flush=True)
    est = S.load()
    lm = LM.load()
    for w in weights:
        rr = RF.refine(dict(r), kp2d, est, fps, np.array([lm[k]["vertex"] for k in lm]), size=size, log=False,
                       w={"smooth": w})
        hs = head_speed(rr["kp3d"], fps)
        print(f"smooth={w:g}:", metrics(rr, kp2d, fps, size), "head deg/s p95 %.0f p99 %.0f" % tuple(np.percentile(hs, [95, 99])), flush=True)
