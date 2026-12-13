"""Overlay video (2D skeletons + punch labels) and keyframe screenshots."""
import cv2
import numpy as np

from .track import COLORS

COCO_BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
              (12, 14), (14, 16), (0, 5), (0, 6)]
NAMES = {"jab": "JAB", "cross": "CROSS", "lead_hook": "LEAD HOOK", "rear_hook": "REAR HOOK",
         "lead_upper": "LEAD UPPERCUT", "rear_upper": "REAR UPPERCUT"}


def _draw_skel(img, kp, color, th):
    for a, b in COCO_BONES:
        if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
            cv2.line(img, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), color, th, cv2.LINE_AA)
    for k in range(5, 17):
        if kp[k, 2] > 0.3:
            cv2.circle(img, tuple(kp[k, :2].astype(int)), th + 2, (255, 255, 255), -1, cv2.LINE_AA)


def _label(img, text, org, fs, color, th):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    x, y = org
    cv2.rectangle(img, (x - 8, y - h - 10), (x + w + 8, y + 8), (20, 20, 20), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)


def render(video_path, tracks, roles, events_by_tid, combos_by_tid, fps, out_video, keyframe_dir):
    """roles: {tid: 'athlete'|'opponent'}. Writes the overlay mp4 and one keyframe jpg per punch."""
    cap = cv2.VideoCapture(str(video_path))
    w, h = int(cap.get(3)), int(cap.get(4))
    scale = min(1.0, 1280 / max(w, h))
    W, H = int(w * scale), int(h * scale)
    vw = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    th = max(2, W // 400)
    fs = W / 1400
    lookup = {tid: {int(f): i for i, f in enumerate(tracks[tid]["frames"])} for tid in roles}
    peak_frames = {ev["frame_peak"]: (tid, ev) for tid, evs in events_by_tid.items() for ev in evs}
    keyframes = []
    fi = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.resize(img, (W, H)) if scale != 1 else img
        for rank, (tid, role) in enumerate(roles.items()):
            i = lookup[tid].get(fi)
            if i is None:
                continue
            kp = tracks[tid]["kp"][i].copy()
            kp[:, :2] *= scale
            color = COLORS[0] if role == "athlete" else COLORS[1]
            _draw_skel(img, kp, color, th)
            x1, y1 = (tracks[tid]["boxes"][i][:2] * scale).astype(int)
            _label(img, role.upper(), (x1, max(30, y1 - 10)), fs * 0.7, color, max(1, th - 1))
            # active punch label + fist trail
            active = [ev for ev in events_by_tid.get(tid, []) if ev["frame_start"] <= fi <= ev["frame_end"] + int(0.2 * fps)]
            for ev in active[-1:]:
                if True:
                    wrist = 9 if ev["side"] == "l" else 10
                    pts = [tracks[tid]["kp"][lookup[tid][f]][wrist, :2] * scale
                           for f in range(ev["frame_start"], min(fi, ev["frame_peak"]) + 1)
                           if f in lookup[tid] and tracks[tid]["kp"][lookup[tid][f]][wrist, 2] > 0.5]
                    for p0, p1 in zip(pts, pts[1:]):
                        cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), (0, 255, 255), th + 1, cv2.LINE_AA)
                    txt = f"{ev['token']}  {NAMES.get(ev['label'], '?')}  ({ev['target']})  conf {ev['confidence']:.2f}"
                    _label(img, txt, (20, H - 30 if role == "athlete" else H - 80), fs, (0, 255, 255), th)
        # combo banner for the athlete
        for tid, role in roles.items():
            if role != "athlete":
                continue
            for c in combos_by_tid.get(tid, []):
                if c["t_start"] * fps <= fi <= c["t_end"] * fps + fps:
                    done = [e["token"] for e in events_by_tid[tid] if c["t_start"] <= e["t_start"] and e["frame_start"] <= fi]
                    shown = done[-6:]
                    _label(img, "COMBO  " + ("... " if len(done) > 6 else "") + "-".join(shown), (20, 50), fs * 1.2, (120, 255, 120), th + 1)
        txt = f"t={fi / fps:5.2f}s  frame {fi}"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, 1)
        _label(img, txt, (W - tw - 20, H - 30), fs * 0.7, (220, 220, 220), 1)
        vw.write(img)
        if fi in peak_frames:
            tid, ev = peak_frames[fi]
            p = keyframe_dir / f"punch_{fi:05d}_{ev['label']}.jpg"
            cv2.imwrite(str(p), img)
            keyframes.append(p)
        fi += 1
    cap.release()
    vw.release()
    return keyframes


def contact_sheet(paths, out, cols=3, width=1500):
    imgs = [cv2.imread(str(p)) for p in paths]
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        return None
    cw = width // cols
    tiles = [cv2.resize(i, (cw, int(i.shape[0] * cw / i.shape[1]))) for i in imgs]
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows))
    return out
