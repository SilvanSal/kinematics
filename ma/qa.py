"""Automatic quality gate for 3D motion: plausibility checks + safe auto-repair.

Every frame of a tracked person is checked. Problems are either REPAIRED (when the fix is safe and local) or the
frames are FLAGGED (events overlapping them get quality flags and are excluded from baselines). The report is written
to out/<clip>/qa_report.json and the flagged frames are shown in the viewer timeline.

Checks
  anatomy        feet above the hips / head below the hips / feet above head height  (impossible in boxing)
  teleport       a joint (in body-local coordinates) jumps far from its neighbours for 1-3 frames  -> repair
  left_right     left and right limbs swapped (or the whole body flipped front/back)            -> repair
  speed          joint speed beyond human limits (fist > 16 m/s, root > 6 m/s)                  -> repair / flag
  root_spin      body orientation turning faster than 1500 deg/s                                 -> repair / flag
  bone_length    keypoint bone lengths deviating > 20 % from the clip median (placeholder backend)
  floor          planted feet far below the floor (calibrated clips)
  coverage       share of frames with tracking + full body visible
Repairs interpolate ALL per-frame arrays of the person consistently (keypoints, joints, virtual markers, MHR
parameters, camera translation), so the analysis and the rendered body stay identical.
"""
import json

import numpy as np

LIMITS = dict(fist_speed=16.0, joint_speed=12.0, root_speed=6.0, root_spin_deg_s=1500.0, bone_dev=0.20,
              teleport_k=6.0, teleport_min_m=0.12, max_repair_run_s=0.25)


def _idx(J, *names):
    return [J[n] for n in names if n in J]


def _interp_frames(arr, bad):
    """Linear interpolation over bad frames (first axis); edges are held."""
    out = arr.copy()
    good = np.where(~bad)[0]
    if len(good) < 2 or not bad.any():
        return out
    flat = out.reshape(len(out), -1)
    t = np.arange(len(out))
    for c in range(flat.shape[1]):
        flat[bad, c] = np.interp(t[bad], good, flat[good, c])
    return flat.reshape(out.shape)


def _runs(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if (not v or i == len(mask) - 1) and start is not None:
            out.append((start, i if v else i - 1))
            start = None
    return out


def _local(X, J):
    """Body-local coordinates: subtract the pelvis centre (removes camera motion / global travel)."""
    pel = X[:, _idx(J, "l_hip", "r_hip")].mean(1, keepdims=True)
    return X - pel


def check(sk, fps, calibrated=False):
    """Returns (report dict, bad-frame mask for repair, flag mask for frames that stay untrusted)."""
    J = sk["J"]
    X = sk["xyz"] + (sk["root"][:, None, :] if "root" in sk else 0)
    n = len(X)
    L = _local(X, J)
    issues, repair, flag = [], np.zeros(n, bool), np.zeros(n, bool)

    def add(kind, frames, detail, fix):
        frames = np.asarray(frames, int)
        if not len(frames):
            return
        issues.append(dict(check=kind, n_frames=int(len(frames)), first=int(sk["frames"][frames[0]]),
                           frames=[int(sk["frames"][f]) for f in frames[:50]], detail=detail, action=fix))
        (repair if fix == "repaired" else flag)[frames] = True

    # --- anatomy (y up): ankles above hips, head below hips, feet above head
    hip_y = X[:, _idx(J, "l_hip", "r_hip"), 1].mean(1)
    ank_y = X[:, _idx(J, "l_ankle", "r_ankle"), 1].max(1)
    head_y = X[:, _idx(J, "nose"), 1].mean(1)
    bad = np.where((ank_y > hip_y) | (head_y < hip_y) | (ank_y > head_y))[0]
    add("anatomy", bad, "foot above hips/head or head below hips", "repaired" if len(bad) < 0.05 * n else "flagged")

    # --- left/right swap or front/back flip: compare to the previous frame
    pairs = [(J[f"l_{p}"], J[f"r_{p}"]) for p in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
             if f"l_{p}" in J and f"r_{p}" in J]
    li, ri = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])
    keep = np.linalg.norm(L[1:, li] - L[:-1, li], axis=2).sum(1) + np.linalg.norm(L[1:, ri] - L[:-1, ri], axis=2).sum(1)
    swap = np.linalg.norm(L[1:, li] - L[:-1, ri], axis=2).sum(1) + np.linalg.norm(L[1:, ri] - L[:-1, li], axis=2).sum(1)
    sw = np.where((swap < 0.5 * keep) & (keep > 0.4))[0] + 1
    add("left_right", sw, "left/right limbs swapped vs previous frame", "repaired")

    # --- teleports: body-local joint far from the mean of its neighbours (Hampel on 2nd difference)
    main = _idx(J, "l_wrist", "r_wrist", "l_elbow", "r_elbow", "l_knee", "r_knee", "l_ankle", "r_ankle", "nose",
                "l_shoulder", "r_shoulder")
    if n >= 5:
        mid = (L[:-2, main] + L[2:, main]) / 2
        dev = np.linalg.norm(L[1:-1, main] - mid, axis=2)                 # (n-2, joints)
        med = np.median(dev, axis=0)
        mad = np.median(np.abs(dev - med), axis=0) + 1e-6
        tp = np.where(((dev > med + LIMITS["teleport_k"] * 1.4826 * mad) & (dev > LIMITS["teleport_min_m"])).any(1))[0] + 1
        add("teleport", tp, "joint jumps away and back within a few frames", "repaired")

    # --- speed limits (needs a time base; fps of the video)
    v = np.linalg.norm(np.gradient(X, axis=0), axis=2) * fps
    fists = _idx(J, "l_fist", "r_fist") or _idx(J, "l_wrist", "r_wrist")
    fast = np.where(v[:, fists].max(1) > LIMITS["fist_speed"])[0]
    add("speed_fist", fast, f"fist faster than {LIMITS['fist_speed']} m/s", "repaired")
    pel = X[:, _idx(J, "l_hip", "r_hip")].mean(1)
    vr = np.linalg.norm(np.gradient(pel, axis=0), axis=1) * fps
    add("speed_root", np.where(vr > LIMITS["root_speed"])[0], f"body faster than {LIMITS['root_speed']} m/s",
        "repaired")

    # --- spin: pelvis yaw rate
    hipv = X[:, J["r_hip"]] - X[:, J["l_hip"]]
    yaw = np.unwrap(np.arctan2(hipv[:, 2], hipv[:, 0]))
    spin = np.abs(np.gradient(np.degrees(yaw))) * fps
    add("root_spin", np.where(spin > LIMITS["root_spin_deg_s"])[0], "body turning faster than 1500 deg/s", "repaired")

    # --- bone lengths (meaningful for keypoint backends; MHR keeps them constant by construction)
    bones = [("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
             ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle")]
    devs = []
    for a, b in bones:
        if a in J and b in J:
            ln = np.linalg.norm(X[:, J[a]] - X[:, J[b]], axis=1)
            devs.append(np.abs(ln / np.median(ln) - 1))
    if devs:
        bl = np.where(np.max(devs, axis=0) > LIMITS["bone_dev"])[0]
        add("bone_length", bl, "a limb changed length by > 20 %", "flagged")

    # --- floor (calibrated: planted feet must not sink)
    if calibrated:
        sole = X[:, _idx(J, "l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_toe", "r_toe"), 1]
        if sole.size:
            add("floor", np.where(sole.min(1) < -0.08)[0], "foot more than 8 cm below the floor", "flagged")

    # long runs are not safely repairable -> flag instead
    max_run = int(LIMITS["max_repair_run_s"] * fps)
    for a, b in _runs(repair):
        if b - a + 1 > max_run:
            repair[a:b + 1] = False
            flag[a:b + 1] = True
    return issues, repair, flag


def repair_person(sk, bad):
    """Interpolate every per-frame array of the person over the bad frames (keeps keypoints, mesh params,
    markers and camera translation consistent)."""
    n = len(sk["frames"])
    done = {}
    for k, v in list(sk.items()):
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n and np.issubdtype(v.dtype, np.floating) \
                and k not in ("frames", "shape", "scale", "floor_rot", "px_to_m", "qa_flag", "occluded", "contacts"):
            if id(v) in done:                      # aliases (e.g. xyz is kp3d) stay aliases
                sk[k] = done[id(v)]
                continue
            new = _interp_frames(v, bad)
            done[id(v)] = new
            sk[k] = new
    return sk


def gate(sk, fps, role, calibrated=False, passes=2):
    """Run checks, repair what is safe, re-check. Returns the report (dict)."""
    all_issues, total_repaired = [], np.zeros(len(sk["frames"]), bool)
    flag = np.zeros(len(sk["frames"]), bool)
    for it in range(passes):
        issues, rep, flag = check(sk, fps, calibrated)
        all_issues.append(issues)
        if not rep.any():
            break
        repair_person(sk, rep)
        total_repaired |= rep
    final, _, flag = check(sk, fps, calibrated)
    n = len(sk["frames"])
    remaining = sum(i["n_frames"] for i in final)
    score = 1.0 - (flag.sum() + 0.5 * total_repaired.sum()) / max(n, 1)
    status = "pass" if flag.mean() < 0.02 and remaining == 0 else ("warn" if flag.mean() < 0.15 else "fail")
    rep = dict(role=role, frames=n, status=status, quality_score=round(float(score), 3),
               repaired_frames=int(total_repaired.sum()), flagged_frames=int(flag.sum()),
               flagged=[int(sk["frames"][i]) for i in np.where(flag)[0]],
               repaired=[int(sk["frames"][i]) for i in np.where(total_repaired)[0]],
               issues_found=all_issues[0] if all_issues else [], issues_after_repair=final, limits=LIMITS)
    sk["qa_flag"] = flag
    return rep


def flag_events(events, report):
    """Add 'qa_untrusted_frames' to events overlapping flagged frames."""
    bad = set(report["flagged"])
    for ev in events:
        if any(f in bad for f in range(ev["frame_start"], ev["frame_end"] + 1)):
            ev.setdefault("quality_flags", []).append("qa_untrusted_frames")
    return events


def summary_line(r):
    found = ", ".join(f"{i['check']} {i['n_frames']}" for i in r["issues_found"]) or "none"
    return (f"QA {r['role']}: {r['status'].upper()} (score {r['quality_score']}), found: {found}; "
            f"repaired {r['repaired_frames']} frames, flagged {r['flagged_frames']}")
