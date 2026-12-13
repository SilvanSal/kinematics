"""Find usable stretches: frames where the whole body (incl. knees + ankles) is visible."""
import numpy as np


def full_body_mask(kp, conf=0.5):
    """kp: (N,17,3) COCO keypoints of one track. True where shoulders, hips, knees and ankles are visible."""
    need = [5, 6, 11, 12, 13, 14, 15, 16]
    return (kp[:, need, 2] > conf).mean(axis=1) >= 0.85


def usable_segments(frames, mask, fps, min_len_s=1.0, max_gap_s=0.2):
    """Runs of full-body frames (short dropouts bridged). Returns [(frame_start, frame_end)] in video frames."""
    frames = np.asarray(frames)
    m = mask.copy()
    gap = int(max_gap_s * fps)
    # bridge short gaps
    idx = np.where(m)[0]
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= gap + 1:
            m[a:b] = True
    segs, start = [], None
    for i, v in enumerate(m):
        if v and start is None:
            start = i
        if (not v or i == len(m) - 1) and start is not None:
            end = i if v else i - 1
            if (frames[end] - frames[start] + 1) >= min_len_s * fps:
                segs.append((int(frames[start]), int(frames[end])))
            start = None
    return segs
