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

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--athlete", type=int, default=1, help="number from the selection image")
    ap.add_argument("--opponent", type=int, default=None)
    ap.add_argument("--athlete-name", default=None)
    ap.add_argument("--time-base", default="unknown", choices=["realtime", "slowmo", "unknown"])
    ap.add_argument("--stance", default=None, choices=["orthodox", "southpaw"], help="override auto stance")
    ap.add_argument("--backend", default="mediapipe", choices=["mediapipe", "sam3d"], help="3D model")
    ap.add_argument("--source", default=None, help="original URL, stored instead of the video")
    args = ap.parse_args()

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
    track.selection_image(vp, tracks, out / "1_select_person.jpg", order)
    print(f"[3/6] {len(tracks)} people tracked -> {out / '1_select_person.jpg'}")

    roles = {order[args.athlete - 1]: "athlete"}
    ath = tracks[order[args.athlete - 1]]
    segs = quality.usable_segments(ath["frames"], quality.full_body_mask(ath["kp"]), fps)
    covered = sum(b - a + 1 for a, b in segs) / max(vi["n_frames"], 1)
    print(f"      full-body segments of the athlete: {[(round(a / fps, 1), round(b / fps, 1)) for a, b in segs]} s "
          f"({covered:.0%} of the clip usable)")
    if args.opponent:
        roles[order[args.opponent - 1]] = "opponent"
    cache3d = out / f"cache_3d_{args.backend}_{'_'.join(map(str, roles))}.pkl"
    if cache3d.exists():
        sk = pickle.loads(cache3d.read_bytes())
    elif args.backend == "sam3d":
        from . import pose3d_sam
        res = pose3d_sam.run(vp, tracks, list(roles), fps)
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

    events_by_tid, combos_by_tid, meta = {}, {}, {}
    for tid in roles:
        evs, m = E.detect_punches(sk[tid], fps, stance_override=args.stance if roles[tid] == "athlete" else None)
        events_by_tid[tid], meta[tid] = evs, m
        combos_by_tid[tid] = E.combinations(evs)
        print(f"[5/6] {roles[tid]}: stance {m.get('stance')}, {len(evs)} punches: "
              f"{' '.join(e['token'] for e in evs)} | combos: {[c['tokens'] for c in combos_by_tid[tid]]} "
              f"| flags: {m.get('quality_flags')}")

    kdir = out / "keyframes"
    kdir.mkdir(exist_ok=True)
    keys = render.render(vp, tracks, roles, events_by_tid, combos_by_tid, fps, out / "2_overlay.mp4", kdir)
    render.contact_sheet(keys[:9], out / "3_punch_keyframes.jpg")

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
            con.execute("INSERT OR IGNORE INTO athletes(name, stance) VALUES(?,?)",
                        (args.athlete_name, meta[tid].get("stance")))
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
            timed = args.time_base == "realtime"
            for name, (val, unit) in ev["params"].items():
                if not timed and unit in ("m/s", "m/s2", "ms"):
                    continue  # no absolute time-based values without a confirmed time base
                con.execute("INSERT INTO parameters(event_id,name,value,unit) VALUES(?,?,?,?)",
                            (eid, name, val, unit))
        for c in combos_by_tid[tid]:
            db.insert(con, "sequences", track_id=track_id, tokens=c["tokens"],
                      event_ids=[ev_ids[i] for i in c["idx"]], gaps_ms=c["gaps_ms"],
                      t_start=c["t_start"], t_end=c["t_end"])
    con.commit()
    glbs, rig = None, None
    if args.backend == "sam3d":
        from . import pose3d_sam, viewer_data as VD
        glbs = {tid: {"path": VD.export_glb(sk[tid], out / f"body_{role}.glb", fps)} for tid, role in roles.items()}
        rig = json.loads((out / "body_athlete.rig.json").read_text(encoding="utf-8"))
        names = pose3d_sam.KP_NAMES
    else:
        names = pose3d.NAMES
    from . import viewer_data as VD
    VD.build(vp, fps, roles, sk, events_by_tid, combos_by_tid, meta, args.backend, names, glbs, rig)
    print(f"[6/6] stored clip #{clip_id}; outputs in {out}; viewer data viewer/data/{vp.stem}.json "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
