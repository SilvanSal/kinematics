"""Screen candidate clips: full-body share (YOLO) + camera motion per shot. Usage: python research/screen_clips.py <files>"""
import sys

import cv2
import numpy as np
from ultralytics import YOLO

from ma import video
from ma.quality import full_body_mask

m = YOLO("models/yolo11m-pose.pt")
for p in sys.argv[1:]:
    cap = cv2.VideoCapture(p)
    n, fps, w, h = int(cap.get(7)), cap.get(5), int(cap.get(3)), int(cap.get(4))
    fb = []
    for k in range(8):
        cap.set(1, int(n * (k + .5) / 8))
        ok, f = cap.read()
        if not ok:
            continue
        r = m(f, verbose=False)[0]
        if r.keypoints is None or not len(r.keypoints.data):
            fb.append(False)
            continue
        kp = r.keypoints.data.cpu().numpy()
        b = r.boxes.xyxy.cpu().numpy()
        i = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax()
        fb.append(bool(full_body_mask(kp[i:i + 1])[0]))
    shots = video.detect_shots(p)
    cam = [c["kind"] for c in video.camera_motion(p, shots)]
    print(f"{p}: {w}x{h} {fps:.0f}fps {n / fps:.1f}s | full body {np.mean(fb):.0%} | shots {len(shots)} camera {cam}")
