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


def _draw_numbers(img, tracks, order, frame, top=8):
    fs_b = img.shape[1] / 1600
    bh = int(60 * fs_b * 1.6)                                    # banner height: numbers go below it
    for rank, tid in enumerate(order[:top]):
        t = tracks[tid]
        idx = np.where(t["frames"] == frame)[0]
        if not len(idx):
            continue
        x1, y1, x2, y2 = t["boxes"][idx[0]].astype(int)
        c = COLORS[rank % len(COLORS)]
        th = max(2, img.shape[1] // 400)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, th)
        label = f" {rank + 1} "
        fs = img.shape[1] / 900
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th + 1)
        ly = max(y1, bh + 4)
        cv2.rectangle(img, (x1, ly), (x1 + w, ly + h + 14), c, -1)
        cv2.putText(img, label, (x1, ly + h + 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 1)
    banner = f"Who should be analysed? (athlete, then opponent)   frame {frame}"
    fs = img.shape[1] / 1600
    cv2.rectangle(img, (0, 0), (img.shape[1], int(60 * fs * 1.6)), (25, 25, 25), -1)
    cv2.putText(img, banner, (20, int(42 * fs * 1.4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    return img


def selection_frames(tracks, order, n_frames, n=6, top=8):
    """Frames to choose the people from: in each of n equal parts of the clip, the frame where the main
    candidates (the `top` ranked people) are biggest and most of them visible - never a crowd shot."""
    order = (order or list(tracks))[:top]
    score = defaultdict(float)
    for tid in order:
        t = tracks[tid]
        hgt = t["boxes"][:, 3] - t["boxes"][:, 1]
        for f, h in zip(t["frames"], hgt):
            score[int(f)] += float(h)
    if not score:
        return [0]
    out = []
    edges = np.linspace(0, n_frames, n + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        cand = [f for f in score if a <= f < b]
        if cand:
            out.append(max(cand, key=lambda f: score[f]))
    return out or [max(score, key=score.get)]


def selection_image(video_path, tracks, out_path, order=None, n_frames=None, n=6):
    """The 'pick a person' screen: several frames spread over the clip (numbers identical on all of them).
    Writes out_path (the best frame) and out_path stem + _1.._n; returns the list of image names."""
    from pathlib import Path
    out_path = Path(out_path)
    order = order or list(tracks)
    n_frames = n_frames or (max(int(t["frames"].max()) for t in tracks.values()) + 1 if tracks else 1)
    frames = selection_frames(tracks, order, n_frames, n)
    cap = cv2.VideoCapture(str(video_path))
    names = []
    best_score, best_img = -1, None
    for k, f in enumerate(frames, 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        img = _draw_numbers(img, tracks, order, f)
        name = f"{out_path.stem}_{k}.jpg"
        cv2.imwrite(str(out_path.with_name(name)), img)
        names.append(dict(image=name, frame=int(f)))
        present = sum(1 for tid in order[:2] if f in set(map(int, tracks[tid]["frames"])))
        if present > best_score:
            best_score, best_img = present, img
    cap.release()
    if best_img is not None:
        cv2.imwrite(str(out_path), best_img)
    return names


def _trunks(video, frames, kps, n=6):
    """Mean colour (Lab) of the trunks: patch between hips and knees, median over up to n good frames."""
    cap = cv2.VideoCapture(str(video))
    cols = []
    for f, k in zip(frames, kps):
        if len(cols) >= n:
            break
        hips, knees = k[[11, 12]], k[[13, 14]]
        if hips[:, 2].min() < 0.5:
            continue
        hm = hips[:, :2].mean(0)
        down = (knees[:, :2].mean(0) - hm) if knees[:, 2].min() >= 0.3 else np.array([0, np.linalg.norm(hips[0, :2] - hips[1, :2])])
        c = hm + 0.3 * down
        r = max(4, int(0.35 * np.linalg.norm(hips[0, :2] - hips[1, :2])))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        if not ok:
            continue
        x, y = int(c[0]), int(c[1])
        patch = im[max(0, y - r):y + r, max(0, x - r):x + r]
        if patch.size:
            cols.append(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0))
    cap.release()
    return np.median(cols, 0) if cols else None


def _colour_dist(a, b):
    """Lab distance with brightness down-weighted (zoom / lighting change brightness, not the trunks' colour)."""
    w = np.array([0.3, 1.0, 1.0])
    return float(np.linalg.norm((a - b) * w)) if a is not None and b is not None else 1e9


def _similar_size(a, b, lo=0.6, hi=1.6):
    """Median box heights within a factor (a fighter is never re-joined with a small person in the crowd)."""
    ha = np.median(a["boxes"][:, 3] - a["boxes"][:, 1])
    hb = np.median(b["boxes"][:, 3] - b["boxes"][:, 1])
    return lo <= hb / max(ha, 1.0) <= hi


def stitch(tracks, tid, exclude, fps, video, max_gap_s=1.5, max_colour=30.0, log=True):
    """Re-join a fighter whose track broke (referee or the other fighter in front of him, camera cut-away):
    a track that starts within max_gap_s after this one ends, where it ended, with similar colours (trunks, skin).
    Gap frames get interpolated boxes and zero-confidence keypoints (flagged 'occluded'). Returns merged ids."""
    t = tracks[tid]
    merged = []
    others = []
    for o in exclude:
        if o in tracks:
            os_ = np.linspace(0, len(tracks[o]["frames"]) - 1, min(24, len(tracks[o]["frames"]))).astype(int)
            others.append(_trunks(video, tracks[o]["frames"][os_], tracks[o]["kp"][os_], n=12))
    while True:
        end = int(t["frames"][-1])
        lb = t["boxes"][-1]
        sel = np.linspace(0, len(t["frames"]) - 1, min(24, len(t["frames"]))).astype(int)   # whole track: the
        ref = _trunks(video, t["frames"][sel], t["kp"][sel], n=12)       # last frames may already be covered
        best = None
        for k, c in tracks.items():
            if k == tid or k in exclude or k in merged:
                continue
            st = int(c["frames"][0])
            if not (end < st <= end + max_gap_s * fps) or len(c["frames"]) < 0.3 * fps:
                continue
            b0 = c["boxes"][0]
            w = max(lb[2] - lb[0], 1.0)
            dx = abs((b0[0] + b0[2]) / 2 - (lb[0] + lb[2]) / 2) / w
            if dx > 1.5 or not _similar_size(t, c):
                continue
            cs = np.linspace(0, len(c["frames"]) - 1, min(12, len(c["frames"]))).astype(int)
            cc = _trunks(video, c["frames"][cs], c["kp"][cs])
            cd = _colour_dist(ref, cc)
            # must look more like this fighter than like any excluded person (the other fighter)
            if any(_colour_dist(o_ref, cc) < cd for o_ref in others):
                continue
            score = -cd / 25 - 0.3 * dx - 0.3 * (st - end) / fps
            if cd <= max_colour and (best is None or score > best[0]):
                best = (score, k, cd, st)
        if best is None:
            break
        _, k, sim, st = best
        c = tracks[k]
        gap = np.arange(end + 1, st)
        if len(gap):
            fr2 = np.r_[end, st]
            gb = np.stack([np.interp(gap, fr2, [lb[j], c["boxes"][0][j]]) for j in range(4)], 1)
            gk = np.zeros((len(gap),) + t["kp"].shape[1:])
            occ = np.r_[t.get("occluded", np.zeros(len(t["frames"]), bool)), np.ones(len(gap), bool),
                        np.zeros(len(c["frames"]), bool)]
        else:
            gb, gk = np.zeros((0, 4)), np.zeros((0,) + t["kp"].shape[1:])
            occ = np.r_[t.get("occluded", np.zeros(len(t["frames"]), bool)), np.zeros(len(c["frames"]), bool)]
        t = {"frames": np.r_[t["frames"], gap, c["frames"]], "boxes": np.r_[t["boxes"], gb, c["boxes"]],
             "kp": np.r_[t["kp"], gk, c["kp"]], "occluded": occ}
        merged.append(k)
        if log:
            print(f"      track {tid}: continued by track {k} after {len(gap)} hidden frames "
                  f"({len(gap) / fps:.2f} s, trunks colour difference {sim:.0f})")
    # ---- backwards: the fighter's earlier piece (a track that ENDS shortly before this one starts)
    while True:
        start = int(t["frames"][0])
        fb = t["boxes"][0]
        sel = np.linspace(0, len(t["frames"]) - 1, min(24, len(t["frames"]))).astype(int)
        ref = _trunks(video, t["frames"][sel], t["kp"][sel], n=12)
        best = None
        for k, c in tracks.items():
            if k == tid or k in exclude or k in merged:
                continue
            en = int(c["frames"][-1])
            if not (start - max_gap_s * fps <= en < start) or len(c["frames"]) < 0.3 * fps:
                continue
            b1 = c["boxes"][-1]
            w = max(fb[2] - fb[0], 1.0)
            dx = abs((b1[0] + b1[2]) / 2 - (fb[0] + fb[2]) / 2) / w
            if dx > 1.5 or not _similar_size(t, c):
                continue
            cs = np.linspace(0, len(c["frames"]) - 1, min(12, len(c["frames"]))).astype(int)
            cc = _trunks(video, c["frames"][cs], c["kp"][cs])
            cd = _colour_dist(ref, cc)
            if any(_colour_dist(o_ref, cc) < cd for o_ref in others):
                continue
            score = -cd / 25 - 0.3 * dx - 0.3 * (start - en) / fps
            if cd <= max_colour and (best is None or score > best[0]):
                best = (score, k, cd, en)
        if best is None:
            break
        _, k, sim, en = best
        c = tracks[k]
        gap = np.arange(en + 1, start)
        occ_t = t.get("occluded", np.zeros(len(t["frames"]), bool))
        if len(gap):
            gb = np.stack([np.interp(gap, [en, start], [c["boxes"][-1][j], fb[j]]) for j in range(4)], 1)
            gk = np.zeros((len(gap),) + t["kp"].shape[1:])
        else:
            gb, gk = np.zeros((0, 4)), np.zeros((0,) + t["kp"].shape[1:])
        t = {"frames": np.r_[c["frames"], gap, t["frames"]], "boxes": np.r_[c["boxes"], gb, t["boxes"]],
             "kp": np.r_[c["kp"], gk, t["kp"]],
             "occluded": np.r_[np.zeros(len(c["frames"]), bool), np.ones(len(gap), bool), occ_t]}
        merged.append(k)
        if log:
            print(f"      track {tid}: earlier part is track {k}, {len(gap)} hidden frames before "
                  f"({len(gap) / fps:.2f} s, trunks colour difference {sim:.0f})")
    tracks[tid] = t
    return merged
