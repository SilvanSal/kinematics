"""End-to-end ingestion.

  python -m ma.cli videos/clip.mp4                       # auto-pick the main person(s), write selection image
  python -m ma.cli videos/clip.mp4 --athlete 1 --opponent 2 --time-base realtime --athlete-name "Me"

Numbers for --athlete / --opponent are the ones shown on out/<clip>/1_select_person.jpg.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from . import db, events as E, pose3d, quality, render, track, video

# Geometry chain switches, decided by measurement (ma/chaincheck.py, 2026-12-13): both broke the video match
APPLY_GVHMR_PATH = False
RING_KEEPS_FIGHTERS_INSIDE = False   # ring fit with "feet inside the ropes": 37 -> 23 % outside but video 30 -> 44-61 px
LOCAL_NO_OVERLAP = True      # no-overlap joint fit only in short windows around overlaps (light, fast)
FOOT_LOCK = False            # foot lock costs video alignment (30 -> 47-186 px, sweep 2026-12-14): off
FEET_ON_CANVAS = False       # moving fighters along their foot ray made the video match worse (15 -> 26-31 px)
ROPES_RULE = False           # shoving fighters inside the ropes slid Tyson up to 1.7 m off the video (user: moonwalk)
JOINT_FIT = False            # joint fit of both fighters, ONLY the no-overlap rule (foot/floor/ropes rules made
JOINT_FIT_W = dict(floor=0.0, below=0.0, plant=0.0, ring=0.0)   # bodies wobble -> off), video + posture kept
FOOT_LOCK_IN_OPTIMISER = False   # same reason: planted feet are not forced in the optimiser
WHOLE_BODY_SEPARATION = False
ROOT = Path(__file__).resolve().parent.parent


import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation (long clips)


def _limit_gpu(fraction=0.9):
    """Leave graphics memory for the desktop / browser (video + 3D viewer freeze when an analysis takes all of it)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(fraction)
    except Exception:
        pass


def main():
    _limit_gpu()
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--athlete", type=int, default=1, help="number from the selection image")
    ap.add_argument("--opponent", type=int, default=None)
    ap.add_argument("--athlete-name", default=None)
    ap.add_argument("--time-base", default="auto", choices=["auto", "realtime", "slowmo", "unknown"],
                    help="auto: slow motion is detected from the speed of the fastest movements (ma/timebase.py)")
    ap.add_argument("--slowmo-factor", type=float, default=None,
                    help="slow-motion factor set by the user (else data/timebase_overrides.json, else measured)")
    ap.add_argument("--title", default=None, help="video title (a 'slow motion' title is extra evidence)")
    ap.add_argument("--stance", default=None, choices=["orthodox", "southpaw"], help="override auto stance")
    ap.add_argument("--backend", default="mediapipe", choices=["mediapipe", "sam3d"], help="3D model")
    ap.add_argument("--calibrate", default="auto", choices=["auto", "on", "off"],
                    help="static-camera calibration + foot locking (auto = only if the camera is static)")
    ap.add_argument("--focal-px", type=float, default=None, help="known focal length in pixels")
    ap.add_argument("--height-m", type=float, default=None, help="athlete's height (fixes the metric scale)")
    ap.add_argument("--fighter", default=None, help="known fighter (athlete): height/reach/stance looked up")
    ap.add_argument("--opponent-fighter", default=None, help="known fighter (opponent)")
    ap.add_argument("--select-only", action="store_true", help="stop after tracking + person-selection image")
    ap.add_argument("--no-refine", action="store_true", help="skip the per-clip optimisation of SAM's results")
    ap.add_argument("--source", default=None, help="original URL, stored instead of the video")
    ap.add_argument("--llm", default="off", choices=["off", "find", "review", "full"],
                    help="optional DeepSeek step: find hidden fighters before 3D / review the result after (ma/llm.py)")
    ap.add_argument("--llm-model", default=None, help="deepseek-flash (sees images) or deepseek-v4-pro (text only)")
    args = ap.parse_args()

    from . import fighters as FT
    fighter_info = {}
    for role_, nm in (("athlete", args.fighter), ("opponent", args.opponent_fighter)):
        if nm:
            info = FT.lookup(nm)
            if info:
                fighter_info[role_] = info
                print(f"      fighter: {info['name']} height {info.get('height_m')} m reach {info.get('reach_m')} m "
                      f"stance {info.get('stance')} ({info['source']})")
    if "athlete" in fighter_info:
        args.athlete_name = args.athlete_name or fighter_info["athlete"]["name"]
        args.height_m = args.height_m or fighter_info["athlete"].get("height_m")
        args.stance = args.stance or fighter_info["athlete"].get("stance")
    vp = Path(args.video)
    out = ROOT / "out" / vp.stem
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vi = video.info(vp)
    fps = vi["fps"]
    print(f"[1/6] {vp.name}: {vi['width']}x{vi['height']} @ {fps:.1f} fps, {vi['n_frames']} frames")

    shots = video.detect_shots(vp)
    print(f"[2/6] shots: {shots}")

    cache = out / "cache_tracks.pkl"
    if cache.exists():
        tracks = pickle.loads(cache.read_bytes())
    else:
        tracks = track.track_people(vp, vi["n_frames"], model_name=str(ROOT / "models" / "yolo11m-pose.pt"))
        cache.write_bytes(pickle.dumps(tracks))
    order = track.rank_tracks(tracks, vi["n_frames"])
    sel_images = track.selection_image(vp, tracks, out / "1_select_person.jpg", order, n_frames=vi["n_frames"])
    print(f"[3/6] {len(tracks)} people tracked -> {out / '1_select_person.jpg'}")

    if args.select_only:
        people_ = []
        for rank, tid in enumerate(order[:8]):
            tr_ = tracks[tid]
            b_ = tr_["boxes"]
            people_.append(dict(number=rank + 1, frames=int(len(tr_["frames"])),
                                coverage=round(len(tr_["frames"]) / max(vi["n_frames"], 1), 2),
                                mean_height_px=int(np.median(b_[:, 3] - b_[:, 1]))))
        (out / "selection.json").write_text(json.dumps(dict(image="1_select_person.jpg", images=sel_images, people=people_, fps=fps,
                                                            width=vi["width"], height=vi["height"],
                                                            shots=len(shots)), indent=1), encoding="utf-8")
        print(f"      select-only: {len(people_)} candidates -> {out / 'selection.json'}")
        return
    roles = {order[args.athlete - 1]: "athlete"}
    ath = tracks[order[args.athlete - 1]]
    segs = quality.usable_segments(ath["frames"], quality.full_body_mask(ath["kp"]), fps)
    covered = sum(b - a + 1 for a, b in segs) / max(vi["n_frames"], 1)
    print(f"      full-body segments of the athlete: {[(round(a / fps, 1), round(b / fps, 1)) for a, b in segs]} s "
          f"({covered:.0%} of the clip usable)")
    if args.opponent:
        roles[order[args.opponent - 1]] = "opponent"
    # a fighter hidden by the referee (or the other fighter) comes back as a NEW track: join it again
    stitched = {}
    for tid_ in roles:
        m_ = track.stitch(tracks, tid_, [t_ for t_ in roles if t_ != tid_], fps, vp)
        if m_:
            stitched[tid_] = m_
    # ---- time base: real time or slow motion (and by how much), from the fastest wrist movements in the image
    from . import timebase as TB
    tbase = TB.estimate(tracks, list(roles), fps, args.title, user_choice=args.time_base,
                        user_factor=args.slowmo_factor or TB.override_for(vp.stem))
    # speed can change within an edited clip (replay slowing towards a knockdown): factor per video frame
    tb_curve = TB.curve(tracks, list(roles), fps, vi["n_frames"], tbase)
    tb_real = TB.real_times(tb_curve, fps)               # real time of each video frame
    if tbase["slow_motion"]:
        tbase["factor"] = float(np.median(tb_curve))
        tbase["curve_every"] = max(1, int(fps / 10))
        tbase["curve"] = [round(float(x), 3) for x in tb_curve[::tbase["curve_every"]]]
        print(f"      speed curve: x{tb_curve.min():.1f} .. x{tb_curve.max():.1f} over the clip; "
              f"{vi['n_frames'] / fps:.1f} s of video = {tb_real[-1]:.1f} s of the fight")
    fps_phys = fps * tbase["factor"]                    # frames per REAL second (median): smoothing, IK, AI check
    args.time_base = "slowmo" if tbase["slow_motion"] else ("realtime" if args.time_base in ("auto", "realtime") else args.time_base)
    ev_ = tbase["evidence"]
    print(f"      time base: {'SLOW MOTION x%.1f' % tbase['factor'] if tbase['slow_motion'] else 'real time'} ({tbase['method']}; "
          f"fast wrist movements {ev_['wrist_p95_bh_per_s'] or float('nan'):.1f} body heights/s, real-time fights ~{ev_['reference']})")
    (out / "timebase.json").write_text(json.dumps(tbase, indent=1), encoding="utf-8")
    # optional LLM: where are the selected fighters in frames our tracker lost? (e.g. hidden behind the other one)
    llm_added = {}
    if args.llm in ("find", "full"):
        from . import llm as LLM
        try:
            fi_ = LLM.fighters_for_prompt(vp, tracks, roles, fighter_info)
            boxes_, meta_ = LLM.find_fighters(vp, tracks, roles, fi_, fps, model=args.llm_model)
            llm_added = LLM.add_boxes_to_tracks(tracks, roles, boxes_, fps)
            (out / "llm_find.json").write_text(json.dumps(dict(boxes=boxes_, added=llm_added, **meta_), default=str, indent=1),
                                               encoding="utf-8")
            if llm_added:
                print(f"      LLM find: frames added to the fighters' tracks {llm_added}")
        except Exception as e_:
            print(f"      LLM find failed ({e_}) -> continuing without it")
    rkey = ("llm" if llm_added else "") + "_".join(map(str, roles)) + ("".join(f"+{t_}" + "-".join(map(str, m_)) for t_, m_ in stitched.items()) if stitched else "")
    # ---- foot contact from IMAGE evidence (one signal for optimiser, foot locking, footprints)
    from . import contact as CT
    _mot = video.camera_motion(vp, shots)
    _static = all(c.get("kind") in ("static", "near-static", "static-assumed") for c in _mot)
    contacts = {}
    T_all = None
    if not _static:      # camera motion from the background, with EVERY tracked person (fighters, referee) masked out
        _bb = {}
        for tr_ in tracks.values():
            for f_, b_ in zip(tr_["frames"], tr_["boxes"]):
                _bb.setdefault(int(f_), []).append(b_)
        T_all = CT.background_transforms(vp, range(1, vi["n_frames"]), _bb)
    for tid in roles:
        trk = tracks[tid]
        T_ = T_all
        con_, _ = CT.detect(trk["kp"], trk["frames"], trk["boxes"], fps, T_)
        contacts[tid] = {int(f): (bool(con_["l"][i]), bool(con_["r"][i])) for i, f in enumerate(trk["frames"])}
        print(f"      foot contact ({roles[tid]}, image-based{'' if _static else ', camera motion removed'}): "
              f"left {con_['l'].mean():.0%} right {con_['r'].mean():.0%} of frames")
    cache3d = out / f"cache_3d_{args.backend}_{rkey}.pkl"
    if cache3d.exists():
        sk = pickle.loads(cache3d.read_bytes())
    elif args.backend == "sam3d":
        from . import pose3d_sam
        motion = video.camera_motion(vp, shots)
        boxes_ = {}
        for tr_ in tracks.values():
            for f_, b_ in zip(tr_["frames"], tr_["boxes"]):
                boxes_.setdefault(int(f_), []).append(b_)
        motion = video.camera_motion(vp, shots, boxes_)
        static_cam = all(c.get("kind") in ("static", "near-static", "static-assumed") for c in motion)
        res = pose3d_sam.run(vp, tracks, list(roles), fps, refine=not args.no_refine, static_camera=static_cam,
                             size=(vi["width"], vi["height"]), raw_cache=out / f"cache_sam_raw_{rkey}.pkl",
                             height_m={t_: (args.height_m if r_ == "athlete" else
                                            fighter_info.get("opponent", {}).get("height_m"))
                                       for t_, r_ in roles.items()},
                             contacts=contacts,
                             cam_motion=(dict(T=T_all, n=vi["n_frames"], w=vi["width"], h=vi["height"], shots=shots)
                                         if T_all is not None and FOOT_LOCK_IN_OPTIMISER else None))
        sk = {}
        for tid, r in res.items():
            idx = {int(f): i for i, f in enumerate(tracks[tid]["frames"])}
            sk[tid] = dict(r, frames=np.array(r["frames"]), xyz=r["kp3d"], J=pose3d_sam.K,
                           kp2d=tracks[tid]["kp"][[idx[int(f)] for f in r["frames"]]])
        cache3d.write_bytes(pickle.dumps(sk))
    else:
        sk = pose3d.lift_tracks(vp, tracks, list(roles), fps)
        cache3d.write_bytes(pickle.dumps(sk))
    print(f"[4/6] 3D skeletons for {list(roles.values())}")
    cam_ = None                                  # camera model (moving cameras), set by camera compensation
    ring_info = None
    for tid in roles:                                     # contacts aligned to the skeleton frames
        sk[tid]["contacts"] = np.array([contacts[tid].get(int(f), (False, False)) for f in sk[tid]["frames"]])
    if args.backend == "sam3d":
        # moving camera: smooth the body translation afterwards (no foot pinning to protect);
        # static camera: the optimiser already smooths translation jointly with the planted-feet constraints
        from . import pose3d_sam as _ps
        mot_ = video.camera_motion(vp, shots)
        if not all(c.get("kind") in ("static", "near-static", "static-assumed") for c in mot_):
            if T_all is not None:     # undo pan/tilt/zoom for everybody together, then ONE shared floor
                from . import camcomp
                from . import ring as RING
                cam_ = camcomp.compensate(sk, list(roles), T_all, vi["n_frames"], vi["width"], vi["height"], shots)
                if cam_:   # kept for the chain check (reprojection of the final 3D into the video)
                    np.savez(out / "camera.npz", zoom=cam_["zoom"], R=cam_["R"], floor_rot=cam_["floor_rot"],
                             floor_y=cam_["floor_y"], focal=cam_["focal"], w=cam_["w"], h=cam_["h"])
                # find the ring (canvas edges) in the same camera model, then stand every fighter where his feet
                # touch the canvas in the image -> positions relative to the ring, no drifting / moonwalking
                ring_info = RING.register(vp, tracks, list(roles), cam_, {t_: sk[t_]["frames"] for t_ in roles},
                                          feet=RING.lowest_feet(sk, list(roles)),
                                          inside=RING.foot_rays(sk, list(roles), cam_) if RING_KEEPS_FIGHTERS_INSIDE else None) if cam_ else None
                if ring_info and not (len(ring_info.get("edges", {})) >= 2 and max(ring_info.get("edge_err_cm", {"x": 99}).values()) < 20):
                    print("      ring: canvas not clearly recognised -> not used")
                    ring_info = None
                if cam_ and not ring_info and len(roles) == 2:
                    # no ring visible: the fighters' own floor as the frame, so the same chain runs (no ropes)
                    ring_info = RING.pseudo_ring(cam_, sk, list(roles))
                    print("      ring: using the floor under the fighters as the frame (no canvas edges visible)")
                if ring_info:
                    from . import chaincheck as CC
                    CC.report("ring placement", sk, list(roles), cam_, tracks, fps)
                    if JOINT_FIT and all("fit" in sk[t_] for t_ in roles):
                        # ONE joint fit of all fighters: video, pose, smoothness, floor, planted feet, ropes and
                        # body volumes at the same time (replaces feet-on-canvas + path + separation steps)
                        from . import jointfit as JF, landmarks as LMK
                        lmt_ = LMK.load()
                        for t_ in roles:
                            sk[t_]["marker_idx"] = np.array([lmt_[m_]["vertex"] for m_ in sk[t_].get("marker_names", [])])
                        RING.place(sk, list(roles), cam_, ring_info, fps, feet_on_canvas=False, ropes=False, log=False)
                        JF.fit(sk, list(roles), cam_, ring_info, _ps.load(), tracks, fps, w=JOINT_FIT_W)
                        CC.report("joint fit (no overlap)", sk, list(roles), cam_, tracks, fps)
                        for t_ in roles:     # feet on the canvas (vertical), as in the one-person path
                            RING.ground_snap(sk[t_], fps, name=roles[t_])
                        from . import smoothing as SM
                        for t_ in roles:        # peak-preserving smoothing, once, on what is analysed and shown
                            SM.apply(sk[t_], fps_phys)
                        CC.report("joint fit", sk, list(roles), cam_, tracks, fps)
                    else:
                        RING.place(sk, list(roles), cam_, ring_info, fps, feet_on_canvas=FEET_ON_CANVAS, ropes=ROPES_RULE)
                        CC.report("ring frame", sk, list(roles), cam_, tracks, fps)
                        if ring_info.get("pseudo"):       # floor only estimated: move the floor, not the bodies
                            RING.raise_floor(sk, list(roles), ring_info, fps)
                        for t_ in roles:
                            if not ring_info.get("pseudo"):
                                RING.ground_snap(sk[t_], fps, name=roles[t_])
                            RING.no_sink(sk[t_], fps, name=roles[t_])
                        CC.report("feet on the floor", sk, list(roles), cam_, tracks, fps)
                        if FOOT_LOCK:
                            for t_ in roles:
                                RING.foot_lock(sk[t_], fps, name=roles[t_])
                            CC.report("foot lock", sk, list(roles), cam_, tracks, fps)
                        from . import smoothing as SM
                        for t_ in roles:        # peak-preserving smoothing, once, on what is analysed and shown
                            SM.apply(sk[t_], fps_phys)
                        CC.report("smoothing", sk, list(roles), cam_, tracks, fps)
                        # body volumes LAST: no-overlap fit only around the overlaps, starting from the current state
                        if LOCAL_NO_OVERLAP and len(roles) == 2 and all("fit" in sk[t_] for t_ in roles):
                            from . import jointfit as JF, landmarks as LMK
                            lmt_ = LMK.load()
                            for t_ in roles:
                                sk[t_]["marker_idx"] = np.array([lmt_[m_]["vertex"] for m_ in sk[t_].get("marker_names", [])])
                            JF.fit_local(sk, list(roles), cam_, ring_info, _ps.load(), tracks, fps, w=JOINT_FIT_W)
                            CC.report("local no-overlap fit", sk, list(roles), cam_, tracks, fps)
                    # GVHMR (video model, contact-aware): the fighters' floor paths + foot contacts, fitted onto
                    # the ring placement -> no jitter / sliding; SAM keeps the detailed body
                    from . import gvhmr as GVH
                    g_ = GVH.run(vp, tracks, roles, cam_, fps, out) if APPLY_GVHMR_PATH else {}   # unused -> not run
                    # measured (chaincheck): GVHMR's path pulls the bodies 60-120 px off the video -> NOT applied
                    # as the path; kept as evidence only (foot contacts) until a combination is validated
                    for t_ in roles:
                        if t_ in g_ and APPLY_GVHMR_PATH:
                            GVH.apply(sk, t_, g_[t_], fps)
                    if g_:
                        CC.report("GVHMR path", sk, list(roles), cam_, tracks, fps)
                    (out / "ring.json").write_text(json.dumps({k: v for k, v in ring_info.items()}, indent=1), encoding="utf-8")
            for tid in roles:
                if not sk[tid].get("in_ring"):          # ring placement already smooths the distance to the camera
                    sk[tid] = _ps.smooth_translation(sk[tid], fps)

    # ---- automatic quality gate: plausibility checks + safe repairs (before anything is measured)
    from . import qa as QA
    qa_reports = {}
    for tid, role in roles.items():
        sk[tid].setdefault("J", pose3d.J)
        rep_ = QA.gate(sk[tid], fps, role)
        qa_reports[tid] = rep_
        print("      " + QA.summary_line(rep_))
    # ---- two fighters: body volumes must not pass through each other (after QA repairs, before any measurement)
    if args.backend == "sam3d" and len(roles) == 2:
        from . import ring as _RG
        from . import chaincheck as CC
        if cam_:
            CC.report("quality gate", sk, list(roles), cam_, tracks, fps)
        # the quality gate's repairs can bring a few overlaps back: one more short no-overlap pass (only there)
        if cam_ is not None and LOCAL_NO_OVERLAP and all(sk[t_].get("in_ring") and "fit" in sk[t_] for t_ in roles) \
                and ring_info:
            from . import jointfit as JF2
            JF2.fit_local(sk, list(roles), cam_, ring_info, _ps.load(), tracks, fps, w=JOINT_FIT_W)
            CC.report("final no-overlap pass", sk, list(roles), cam_, tracks, fps)
        if WHOLE_BODY_SEPARATION:                  # replaced by limb-level separation (in progress)
            _RG.separate(sk, list(roles), fps)
    # ---- the very last geometric step: feet on the floor by leg IK (body stays on the video, legs bend)
    if args.backend == "sam3d":
        from . import ring as _RG2, legik as LIK, pose3d_sam as _ps2, viewer_data as _VD2
        est_ik = None
        if _os.environ.get("MA_DUMP_IK"):                 # debugging: state just before the leg IK
            Path(_os.environ["MA_DUMP_IK"]).write_bytes(pickle.dumps(dict(sk=sk, roles=roles, fps=fps, fps_phys=fps_phys,
                                                                         cam=cam_, tracks=tracks)))
        for tid, role in roles.items():
            if not sk[tid].get("in_ring"):
                continue
            # 3D body joint rotations: same peak-preserving smoothing as the stick figure (head jitter)
            sk[tid]["mhr_params"] = _VD2.smooth_pose_params(sk[tid]["mhr_params"], fps_phys)
            _RG2.no_sink(sk[tid], fps_phys, name=role)      # a knee / hip / hand below the canvas: lift (going down)
            est_ik = est_ik or _ps2.load()
            oth = [t_ for t_ in roles if t_ != tid]      # the other fighter (already solved, or as is): no overlap
            LIK.solve(sk[tid], est_ik, fps_phys, name=role, other=sk[oth[0]] if oth else None)
        del est_ik
        if cam_ is not None and len(roles) == 2:
            from . import chaincheck as CC
            chain_ = CC.report("leg IK (last step)", sk, list(roles), cam_, tracks, fps)
            (out / "chain.json").write_text(json.dumps({(roles.get(k_, k_) if k_ != "_overlap" else k_): v_
                                                        for k_, v_ in chain_.items()}, indent=1, default=float),
                                            encoding="utf-8")       # final geometry numbers for ma/bench.py
        if cam_:
            CC.report("volume separation", sk, list(roles), cam_, tracks, fps)
    # ---- every measurement below runs on motion resampled to REAL time along the speed curve (slow motion):
    # fps_a samples per real second; 'frames' stay video frame numbers, so results point at the right video moment
    if tbase["slow_motion"]:
        skA = {t_: TB.warp(sk[t_], tb_real, fps) for t_ in roles}
        fps_a = fps
    else:
        skA, fps_a = sk, fps_phys
    # knockdowns: any body part other than the feet on the canvas (or going down out of sight)
    if args.backend == "sam3d":
        from . import knockdown as KD, pose3d_sam as _psn
        for tid, role in roles.items():
            sk[tid]["knockdowns"] = KD.detect(skA[tid]["kp3d"][:, :70], _psn.KP_NAMES, fps_a, skA[tid]["frames"])
            for e_ in sk[tid]["knockdowns"]:                 # times shown on the video's clock
                e_["t_start"] = round(e_["frame_start"] / fps, 2)
            for e_ in sk[tid]["knockdowns"]:
                print(f"      {e_['kind'].upper()}: {role} at {e_['t_start']:.2f} s ({', '.join(e_['parts'])})")
    # hits: a glove arriving fast at the opponent's head / torso, and what it did to him (provisional thresholds)
    if args.backend == "sam3d" and len(roles) == 2:
        from . import impacts as IMP, pose3d_sam as _psh
        if args.time_base == "unknown":             # no time base at all: speeds not physical, judge by contact + reaction
            IMP.PUNCH_SPEED = IMP.PUNCH_SPEED_2D = 0.0
        (ta, ra), (tb, rb) = list(roles.items())
        for x_, y_, r_ in ((ta, tb, ra), (tb, ta, rb)):
            sk[x_]["hits"] = IMP.detect(skA[x_]["kp3d"][:, :70], skA[y_]["kp3d"][:, :70], _psh.KP_NAMES, fps_a,
                                        skA[x_]["frames"], skA[y_]["frames"],
                                        kp2dA=skA[x_].get("kp2d"), kp2dB=skA[y_].get("kp2d"))
            for h_ in sk[x_]["hits"]:                         # times on the video's clock
                h_["t"] = round(h_["frame"] / fps, 2)
            for h_ in sk[x_]["hits"]:
                if h_["outcome"] == "landed":
                    print(f"      HIT {r_} {h_['t']:.2f} s: {'left' if h_['hand'] == 'l' else 'right'} glove -> {h_['target']}"
                          f" ({h_['glove_speed']:.0f} m/s, head moved {h_['head_shift_cm']:.0f} cm)")
    # overlay for the Labels tab: final 3D drawn onto the video from the solved TV camera
    if cam_ is not None:
        from . import chaincheck as _CC
        for tid in roles:
            sk[tid]["proj2d"] = _CC.project_all(sk[tid], cam_)
    # optional LLM review: our skeletons drawn on sampled frames -> feet on the canvas where it SEES them, flagged
    # frames, events as label suggestions (applied with our own rules; see ma/llm.py)
    if args.llm in ("review", "full") and args.backend == "sam3d":
        from . import llm as LLM
        try:
            fi_ = LLM.fighters_for_prompt(vp, tracks, roles, fighter_info)
            findings_ = LLM.findings_text(sk, roles, fps)
            info_ = (f"{vi['n_frames']} frames at {fps:.0f} fps" + (f", SLOW MOTION about x{tbase['factor']:.1f} (real time is "
                     f"{tbase['factor']:.1f}x faster than the video)" if tbase["slow_motion"] else ", real time"))
            extra_ = [h_["frame"] for t_ in roles for h_ in sk[t_].get("hits", [])] + \
                     [k_["frame_start"] for t_ in roles for k_ in sk[t_].get("knockdowns", [])]
            ans_, meta_ = LLM.review(vp, sk, roles, fi_, fps, info_, findings_, model=args.llm_model, extra_frames=extra_,
                                     tracks=tracks, fps_real=fps_phys)
            (out / "llm_review.json").write_text(json.dumps(dict(answer=ans_, **meta_), default=str, indent=1), encoding="utf-8")
            summary_ = LLM.apply_review(sk, roles, ans_, fps)
            sugg_ = LLM.suggestions_to_labels(ans_, fps)
            if sugg_:
                lab_ = ROOT / "data" / "labels" / f"{vp.stem}.llm.json"
                lab_.parent.mkdir(parents=True, exist_ok=True)
                lab_.write_text(json.dumps({"clip": vp.stem, "labels": sugg_, "model": meta_["model"]}, indent=1), encoding="utf-8")
                print(f"      LLM: {len(sugg_)} punch suggestions for the Labels tab")
            for t_ in roles:                                  # knockdowns the model saw
                sk[t_]["llm_knockdowns"] = [e_ for e_ in ans_.get("events", []) if e_.get("type") == "knockdown"
                                            and e_.get("who") == roles[t_]]
            if cam_ is not None:                              # overlay again after the feet correction
                for tid in roles:
                    sk[tid]["proj2d"] = _CC.project_all(sk[tid], cam_)
        except Exception as e_:
            print(f"      LLM review failed ({e_}) -> continuing without it")
    (out / "qa_report.json").write_text(json.dumps({r["role"]: r for r in qa_reports.values()}, indent=1),
                                        encoding="utf-8")

    # ---- camera motion per shot + static-camera calibration with foot locking
    from . import calibration as CAL
    boxes = {}
    for tr in tracks.values():
        for f_, b_ in zip(tr["frames"], tr["boxes"]):
            boxes.setdefault(int(f_), []).append(b_)
    cam_motion = video.camera_motion(vp, shots, boxes)
    static = all(c.get("kind") in ("static", "near-static", "static-assumed") for c in cam_motion)
    print(f"      camera per shot: {[c.get('kind') for c in cam_motion]}")
    calib = {}
    if args.calibrate == "on" or (args.calibrate == "auto" and static):
        focal = args.focal_px or CAL.focal_from_metadata(vp, vi["width"], vi["height"])
        for tid in roles:
            s_ = sk[tid]
            n_kp = None
            if "kp3d_cam" in s_ and "floor_rot" in s_:
                # older caches: reconstruct camera-frame joints/landmarks by inverting the stored world transform
                up_ = np.array([1.0, -1.0, -1.0])
                kw = (s_["kp3d_cam"] * up_) @ s_["floor_rot"].T
                fy = float(np.median(kw[..., 1] - s_["kp3d"][..., 1]))
                inv = lambda W_: ((W_ + np.array([0, fy, 0])) @ s_["floor_rot"]) * up_
                if "joints_cam" not in s_ and "joints" in s_:
                    s_["joints_cam"] = inv(s_["joints"])
                if "markers_cam" not in s_ and "markers" in s_:
                    s_["markers_cam"] = inv(s_["markers"])
            if "kp3d_cam" in s_:      # SAM 3D Body: translation already estimated
                names3, X3, has_t = list(s_["J"]), s_["kp3d_cam"], True
                n_kp = X3.shape[1]
                n_mk = 0
                if "markers_cam" in s_:   # landmarks + MHR joints go through the SAME transform as the keypoints
                    names3 = names3 + [f"m_{m}" for m in s_["marker_names"]]
                    X3 = np.concatenate([X3, s_["markers_cam"]], axis=1)
                    n_mk = s_["markers_cam"].shape[1]
                if "joints_cam" in s_:    # (the mesh is aligned to these joints)
                    names3 = names3 + [f"j_{i}" for i in range(s_["joints_cam"].shape[1])]
                    X3 = np.concatenate([X3, s_["joints_cam"]], axis=1)
            else:                     # MediaPipe placeholder: camera-oriented, hip-centred
                names3, X3, has_t = pose3d.NAMES, s_["xyz"] * np.array([1, -1, -1]), False
            res_ = CAL.calibrate(X3, names3, s_["kp2d"], fps, vi["width"], vi["height"], focal_px=focal,
                                 athlete_height_m=args.height_m if roles[tid] == "athlete" else None,
                                 has_translation=has_t)
            Wd = res_["xyz_world"]
            s_["xyz"] = Wd[:, :n_kp] if n_kp else Wd
            if n_kp and n_mk:
                s_["markers"] = Wd[:, n_kp:n_kp + n_mk]
            if n_kp and "joints_cam" in s_:
                s_["joints"] = Wd[:, n_kp + n_mk:]
            s_["root"] = np.zeros((len(s_["xyz"]), 3))
            calib[tid] = res_
        (out / "calibration.json").write_text(json.dumps({roles[t_]: {k: v for k, v in c_.items()
                                                          if k not in ("xyz_world", "contact")} for t_, c_ in calib.items()},
                                                         indent=1), encoding="utf-8")
    elif args.calibrate == "auto":
        print("      calibration skipped: camera is moving (use --calibrate on to force)")

    events_by_tid, combos_by_tid, meta = {}, {}, {}
    for tid in roles:
        evs, m = E.detect_punches(skA[tid], fps_a, stance_override=args.stance if roles[tid] == "athlete" else None,
                                  realtime=args.time_base in ("realtime", "slowmo"))
        from . import body_params, footwork as FW
        evs = body_params.augment(evs, skA[tid], fps_a)
        evs = QA.flag_events(evs, qa_reports[tid])
        sk_fw = dict(skA[tid], J=sk[tid].get("J", pose3d.J),
                     xyz=skA[tid]["xyz"] + skA[tid].get("root", np.zeros((len(skA[tid]["xyz"]), 3)))[:, None, :])
        fw = FW.analyse(sk_fw, fps_a, m.get("forward", [0, 0, 1]))
        m["footwork"] = fw
        print(f"      footwork: {fw['summary']}")
        events_by_tid[tid], meta[tid] = evs, m
        combos_by_tid[tid] = E.combinations(evs)
        from collections import Counter as _C
        rj = m.get("rejected", [])
        print(f"      rejected as non-punch: {len(rj)} ({dict(_C(r for x in rj for r in x['reasons']).most_common(4))})")
        print(f"[5/6] {roles[tid]}: stance {m.get('stance')}, {len(evs)} punches: "
              f"{' '.join(e['token'] for e in evs)} | combos: {[c['tokens'] for c in combos_by_tid[tid]]} "
              f"| flags: {m.get('quality_flags')}")

    kdir = out / "keyframes"
    kdir.mkdir(exist_ok=True)
    keys = render.render(vp, tracks, roles, events_by_tid, combos_by_tid, fps, out / "2_overlay.mp4", kdir)
    render.contact_sheet(keys[:9], out / "3_punch_keyframes.jpg")

    # ---- session analytics (athlete): overview, technique, strengths, weaknesses, consistency, balance, quality
    from . import analytics as AN
    analytics = {}
    for tid, role in roles.items():
        if role != "athlete":
            continue
        analytics[tid] = AN.analyse(skA[tid], fps_a, events_by_tid[tid], combos_by_tid[tid], meta[tid].get("footwork"),
                                    qa_reports.get(tid), cam_motion, args.time_base, calibrated=tid in calib)
        (out / "analytics.json").write_text(json.dumps(analytics[tid], indent=1, default=float), encoding="utf-8")
        w_ = [w["title"] for w in analytics[tid]["weaknesses"] if w.get("status") == "found"]
        s_ = [s["title"] for s in analytics[tid]["strengths"] if s.get("status") == "found"]
        print(f"      analytics: strengths {s_} | weaknesses {w_}")

    # ---- store (no video) ----
    con = db.connect()
    clip_id = db.insert(con, "clips", source=args.source or str(vp), fps=fps, width=vi["width"],
                        height=vi["height"], n_frames=vi["n_frames"])
    for a, b in shots:
        db.insert(con, "shots", clip_id=clip_id, frame_start=a, frame_end=b, time_base=args.time_base,
                  time_base_confirmed_by="user" if args.time_base != "unknown" else "auto")
    for tid, role in roles.items():
        aid = None
        if role == "athlete" and args.athlete_name:
            fi = fighter_info.get("athlete", {})
            con.execute("INSERT OR IGNORE INTO athletes(name, stance, height_m, reach_m) VALUES(?,?,?,?)",
                        (args.athlete_name, meta[tid].get("stance"), fi.get("height_m") or args.height_m,
                         fi.get("reach_m")))
            aid = con.execute("SELECT id FROM athletes WHERE name=?", (args.athlete_name,)).fetchone()[0]
        skf = out / f"skeleton_{role}.npz"
        kp_names = list(sk[tid]["J"]) if "J" in sk[tid] else pose3d.NAMES
        np.savez_compressed(skf, frames=sk[tid]["frames"], xyz=sk[tid]["xyz"],
                            root=sk[tid].get("root", np.zeros((len(sk[tid]["xyz"]), 3))),
                            kp2d=sk[tid].get("kp2d", tracks[tid]["kp"]), joints=np.array(kp_names, dtype=object),
                            mhr_params=sk[tid].get("mhr_params", np.zeros(0)), shape=sk[tid].get("shape", np.zeros(0)))
        track_id = db.insert(con, "tracks", clip_id=clip_id, tracker_id=tid, role=role, athlete_id=aid,
                             skeleton_file=str(skf.relative_to(ROOT)),
                             mean_conf=float(tracks[tid]["kp"][:, :, 2].mean()))
        ev_ids = []
        for ev in events_by_tid[tid]:
            eid = db.insert(con, "events", track_id=track_id, kind=ev["kind"], label=ev["label"], token=ev["token"],
                            hand=ev["hand"], target=ev["target"], frame_start=ev["frame_start"],
                            frame_peak=ev["frame_peak"], frame_end=ev["frame_end"], t_start=ev["t_start"],
                            t_peak=ev["t_peak"], t_end=ev["t_end"], descriptor=ev["descriptor"],
                            confidence=ev["confidence"], quality_flags=ev.get("quality_flags", []))
            ev_ids.append(eid)
            timed = args.time_base != "unknown"          # values are in real time (fps_phys) once the time base is known
            for name, (val, unit) in ev["params"].items():
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                if not timed and unit in ("m/s", "m/s2", "ms", "bool"):
                    continue  # no absolute time-based values without a confirmed time base
                con.execute("INSERT INTO parameters(event_id,name,value,unit) VALUES(?,?,?,?)",
                            (eid, name, val, unit))
        for fe in meta[tid].get("footwork", {}).get("events", []):
            db.insert(con, "events", track_id=track_id, kind="footwork", label=fe["label"], token=fe["token"],
                      frame_start=fe["frame_start"], frame_end=fe["frame_end"], t_start=fe["frame_start"] / fps,
                      t_end=fe["frame_end"] / fps, descriptor={"detail": fe["detail"]}, label_source="rules")
        for c in combos_by_tid[tid]:
            db.insert(con, "sequences", track_id=track_id, tokens=c["tokens"],
                      event_ids=[ev_ids[i] for i in c["idx"]], gaps_ms=c["gaps_ms"],
                      t_start=c["t_start"], t_end=c["t_end"])
    con.commit()
    glbs, rig = None, None
    if args.backend == "sam3d":
        from . import pose3d_sam, viewer_data as VD
        from . import bodyshape as BS
        glbs = {}
        for tid, role in roles.items():
            # body build from the fighter's published measurements (tale of the tape), not SAM's picture guess
            nm, other = ((args.fighter, args.opponent_fighter) if role == "athlete"
                         else (args.opponent_fighter, args.fighter))
            h = args.height_m if role == "athlete" else fighter_info.get("opponent", {}).get("height_m")
            ident = None
            try:
                ident, binfo = BS.identity_for(sk[tid], nm, h, clip=vp.stem, other=other,
                                               work=out / f"shape_basis_{role}.npz")
            except Exception as e:                  # noqa: BLE001 - never lose the run over the dummy's build
                print(f"      body build: fit failed ({e}); keeping SAM's estimate")
                binfo = None
            if binfo:
                (out / f"body_shape_{role}.json").write_text(json.dumps(binfo, indent=1), encoding="utf-8")
                f_, s_ = binfo["fitted"], binfo["sam"]
                print(f"      body build {role} ({nm}, {binfo['fight']}): waist {s_['waist']:.0f} -> {f_['waist']:.0f} cm "
                      f"(tape {binfo['target']['waist']:.0f}), chest {f_['chest']:.0f}, weight {f_['weight_kg']:.0f} kg "
                      f"(tape {binfo['target']['weight_kg']:.0f})")
            elif ident is None:
                print(f"      body build {role}: no published measurements for {nm!r}; SAM's estimate")
            glbs[tid] = {"path": VD.export_glb(sk[tid], out / f"body_{role}.glb", fps, identity=ident)}
        rig = json.loads((out / "body_athlete.rig.json").read_text(encoding="utf-8"))
        names = pose3d_sam.KP_NAMES
    else:
        names = pose3d.NAMES
    from . import viewer_data as VD
    VD.build(vp, fps, roles, sk, events_by_tid, combos_by_tid, meta, args.backend, names, glbs, rig,
             calib=calib, cam_motion=cam_motion, qa=qa_reports, analytics=analytics,
             title=VD.clip_title(vp.stem, args.fighter, args.opponent_fighter),
             names={"athlete": args.fighter, "opponent": args.opponent_fighter},
             timebase={"slowmo_factor": tbase["factor"], "slow_motion": tbase["slow_motion"], "method": tbase["method"],
                       "curve": tbase.get("curve"), "curve_every": tbase.get("curve_every")})
    print(f"[6/6] stored clip #{clip_id}; outputs in {out}; viewer data viewer/data/{vp.stem}.json "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
