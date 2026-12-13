"""Person detection + tracking + 2D keypoints (YOLO11-pose + ByteTrack), and the person-selection image."""
from collections import defaultdict

import cv2
import numpy as np

COCO_KP = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
           "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]


def track_people(video_path, n_frames, model_name="yolo11m-pose.pt", conf=0.35):
    """Returns {track_id: {"frames": [...], "boxes": (N,4) xyxy, "kp": (N,17,3) x,y,conf}}."""
    from ultralytics import YOLO
    model = YOLO(model_name)
    tracks = defaultdict(lambda: {"frames": [], "boxes": [], "kp": []})
    for fi, r in enumerate(model.track(source=str(video_path), stream=True, persist=True,
                                       tracker="bytetrack.yaml", conf=conf, verbose=False)):
        if r.boxes is None or r.boxes.id is None:
            continue
        ids = r.boxes.id.int().cpu().numpy()
        boxes = r.boxes.xyxy.cpu().numpy()
        kps = r.keypoints.data.cpu().numpy()  # (n,17,3)
        for tid, b, k in zip(ids, boxes, kps):
            t = tracks[int(tid)]
            t["frames"].append(fi)
            t["boxes"].append(b)
            t["kp"].append(k)
    out = {}
    for tid, t in tracks.items():
        out[tid] = {"frames": np.array(t["frames"]), "boxes": np.array(t["boxes"]), "kp": np.array(t["kp"])}
    return out


def rank_tracks(tracks, n_frames):
    """Score = presence x mean box area: the main subjects first."""
    scores = []
    for tid, t in tracks.items():
        b = t["boxes"]
        area = np.mean((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
        scores.append((len(t["frames"]) / max(n_frames, 1) * area, tid))
    return [tid for _, tid in sorted(scores, reverse=True)]


COLORS = [(0, 170, 255), (255, 120, 0), (80, 200, 80), (200, 80, 200), (60, 60, 230), (200, 200, 0)]


def selection_image(video_path, tracks, out_path, order=None):
    """Frame where the most tracks are visible, with big numbered boxes: the 'pick a person' screen."""
    counts = defaultdict(int)
    for t in tracks.values():
        for f in t["frames"]:
            counts[int(f)] += 1
    best = max(counts, key=lambda f: (counts[f], -f)) if counts else 0
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, best)
    ok, img = cap.read()
    cap.release()
    order = order or list(tracks)
    for rank, tid in enumerate(order):
        t = tracks[tid]
        idx = np.where(t["frames"] == best)[0]
        if not len(idx):
            continue
        x1, y1, x2, y2 = t["boxes"][idx[0]].astype(int)
        c = COLORS[rank % len(COLORS)]
        th = max(2, img.shape[1] // 400)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, th)
        label = f" {rank + 1} "
        fs = img.shape[1] / 900
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th + 1)
        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h + 14), c, -1)
        cv2.putText(img, label, (x1, y1 + h + 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 1)
    banner = "Who should be analysed?  Click / type the number  (athlete, then opponent)"
    fs = img.shape[1] / 1600
    cv2.rectangle(img, (0, 0), (img.shape[1], int(60 * fs * 1.6)), (25, 25, 25), -1)
    cv2.putText(img, banner, (20, int(42 * fs * 1.4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    cv2.imwrite(str(out_path), img)
    return best
