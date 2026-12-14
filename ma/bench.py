"""Benchmark: one fixed table per pipeline version, so changes are judged the same way every time.

  .venv\\Scripts\\python -m ma.bench            # all benchmark clips, compared with the previous entry
  .venv\\Scripts\\python -m ma.bench --note "leg IK"

Two kinds of numbers:
  geometry (no ground truth, proxies): skeleton vs video (px), foot sliding, planted foot in the air, bodies
      overlapping, anything below the floor, head jitter - from out/<clip>/chain.json (written by every run);
  detection vs the user's labels (ground truth): data/labels/<clip>.json. A label is found when the pipeline has a
      punch (event) / landed hit of the same fighter within +-0.15 s of fight time; 'type' also needs the same punch
      type, 'hand' the same glove (orthodox: lead = left).
History: data/bench_history.jsonl (one line per run of this script, with the git commit).
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ["yt_0vnOfawuQF4_5-13", "yt_isLkzN3d7rA"]
HIST = ROOT / "data" / "bench_history.jsonl"
WIN_S = 0.15


def _fight_seconds(v, f0, f1):
    """Fight-clock seconds between two video frames (slow motion: along the speed curve)."""
    tb, fps = v.get("timebase") or {}, v["fps"]
    if not tb.get("slow_motion"):
        return abs(f1 - f0) / fps
    if tb.get("curve"):
        k = tb.get("curve_every") or 1
        c = tb["curve"]
        a, b = sorted((f0, f1))
        return sum(1.0 / (fps * c[min(len(c) - 1, int(f) // k)]) for f in range(int(a), int(b)))
    return abs(f1 - f0) / (fps * tb.get("slowmo_factor", 1.0))


def detection(clip):
    lp = ROOT / "data" / "labels" / f"{clip}.json"
    vp = ROOT / "viewer" / "data" / f"{clip}.json"
    if not lp.exists() or not vp.exists():
        return None
    labels = [l for l in json.loads(lp.read_text(encoding="utf-8"))["labels"] if l.get("label") != "knockdown"]
    v = json.loads(vp.read_text(encoding="utf-8"))
    people = {p["role"]: p for p in v["people"]}
    n = dict(labels=len(labels), event=0, type=0, hit=0, hand=0)
    for l in labels:
        p = people.get(l["role"])
        if not p:
            continue
        near = lambda f: _fight_seconds(v, f, l["frame"]) <= WIN_S
        ev = [e for e in p.get("events", []) if near(e["frame_peak"])]
        n["event"] += bool(ev)
        n["type"] += any(e["label"] == l["label"] for e in ev)
        hits = [h for h in p.get("hits", []) if h.get("outcome") == "landed" and near(h["frame"])]
        n["hit"] += bool(hits)
        lead = "l" if (p.get("stance") or "orthodox") == "orthodox" else "r"
        want = lead if l["label"] in ("jab", "lead_hook", "lead_upper") else ("r" if lead == "l" else "l")
        n["hand"] += any(h["hand"] == want for h in hits)
    n["events_total"] = sum(len(p.get("events", [])) for p in people.values())
    n["hits_total"] = sum(sum(h.get("outcome") == "landed" for h in p.get("hits", [])) for p in people.values())
    n["knockdowns"] = sum(len(p.get("knockdowns") or []) for p in people.values())
    return n


def feet(clip):
    """Feet against the user's clicks (data/labels/<clip>.feet.json): where he saw a foot ON the floor - is it on
    the floor in 3D (floating > 3 cm, sinking < -1 cm), does it stay put (slide, fight-time m/s), and do the
    pipeline's own contacts agree. Only frames he actually played over count."""
    import numpy as np
    gp = ROOT / "data" / "labels" / f"{clip}.feet.json"
    vp = ROOT / "viewer" / "data" / f"{clip}.json"
    if not gp.exists() or not vp.exists():
        return None
    gt = json.loads(gp.read_text(encoding="utf-8"))
    v = json.loads(vp.read_text(encoding="utf-8"))
    names = v["kp_names"]
    out = {}
    for p in v["people"]:
        role = p["role"]
        fr = np.asarray(p["frames"])
        k = np.asarray(p["kp3d"], float)
        con = np.asarray(p.get("contacts") or np.zeros((len(fr), 2)), bool)
        res = {}
        for j, q in enumerate("lr"):
            st = np.zeros(gt.get("n", 0) or (fr.max() + 1), np.uint8)
            for a, b, x in gt["feet"].get(role, {}).get(q, []):
                st[a:b + 1] = x
            idx = [i for i, f in enumerate(fr) if f < len(st) and st[f]]
            if len(idx) < 10:
                continue
            idx = np.array(idx)
            down = st[fr[idx]] == 1
            sole = k[:, [names.index(f"{q}_heel"), names.index(f"{q}_big_toe"), names.index(f"{q}_small_toe")], 1].min(1)
            h = sole[idx][down]
            ank = k[:, names.index(f"{q}_ankle")][:, [0, 2]]
            sl = []
            for i in idx[down]:
                if i + 1 < len(fr) and fr[i + 1] == fr[i] + 1 and st[fr[i + 1]] == 1:
                    sl.append(np.linalg.norm(ank[i + 1] - ank[i]) / max(_fight_seconds(v, fr[i], fr[i + 1]), 1e-6))
            res[q] = dict(frames=int(len(idx)), down=int(down.sum()),
                          floating=float(np.mean(h > 0.03)) if len(h) else None,
                          sinking=float(np.mean(h < -0.01)) if len(h) else None,
                          height_cm=float(np.median(h) * 100) if len(h) else None,
                          slide=float(np.median(sl)) if sl else None,
                          contact_agree=float(np.mean(con[idx, j] == down)))
        if res:
            agg = lambda key: (float(np.mean([r[key] for r in res.values() if r[key] is not None]))
                               if any(r[key] is not None for r in res.values()) else None)
            out[role] = dict(feet=res, floating=agg("floating"), sinking=agg("sinking"), slide=agg("slide"),
                             contact_agree=agg("contact_agree"), frames=sum(r["frames"] for r in res.values()))
    return out or None


def geometry(clip):
    p = ROOT / "out" / clip / "chain.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run(note=""):
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = "?"
    row = dict(time=time.strftime("%Y-%m-%d %H:%M"), commit=commit, note=note, clips={})
    for c in CLIPS:
        row["clips"][c] = dict(geometry=geometry(c), detection=detection(c), feet=feet(c))
    prev = None
    if HIST.exists():
        lines = [l for l in HIST.read_text(encoding="utf-8").splitlines() if l.strip()]
        prev = json.loads(lines[-1]) if lines else None
    with HIST.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    _print(row, prev)
    return row


def _fmt(cur, old, key, unit="", pct=False, nd=0):
    if cur is None:
        return "-"
    s = f"{cur:.0%}" if pct else f"{cur:.{nd}f}{unit}"
    if old is not None and old != cur:
        s += f" (was {old:.0%})" if pct else f" (was {old:.{nd}f})"
    return s


def _print(row, prev):
    print(f"benchmark {row['time']}  commit {row['commit']}  {row['note']}")
    for c, d in row["clips"].items():
        pd = (prev or {}).get("clips", {}).get(c, {}) if prev else {}
        print(f"\n  {c}")
        g, gp = d["geometry"] or {}, (pd.get("geometry") or {})
        for role in ("athlete", "opponent"):
            x, xp = g.get(role), gp.get(role) or {}
            if not x:
                continue
            gv = lambda k: xp.get(k)
            print(f"    {role:<9} video {_fmt(x['video_px'], gv('video_px'), 'v', ' px')} | slide "
                  f"{_fmt(x['slide'], gv('slide'), 's', ' m/s', nd=2)} | foot in the air {_fmt(x['flying'], gv('flying'), 'f', pct=True)}"
                  f" | below floor {_fmt(x.get('below_floor_share'), gv('below_floor_share'), 'b', pct=True)}"
                  f" (max {x.get('below_floor_max_cm', 0):.0f} cm) | head jitter {_fmt(x.get('head_jitter'), gv('head_jitter'), 'h')}")
        if g.get("_overlap"):
            o, op = g["_overlap"], gp.get("_overlap")
            print(f"    overlap   {o[0]}/{o[1]} frames" + (f" (was {op[0]}/{op[1]})" if op and op != o else ""))
        ft, fp = d.get("feet") or {}, pd.get("feet") or {}
        for role, x in ft.items():
            xp = fp.get(role) or {}
            pc = lambda key: _fmt(x[key], xp.get(key), key, pct=True) if x[key] is not None else "-"
            print(f"    feet vs your clicks ({role}, {x['frames']} foot-frames): truly down but floating {pc('floating')}, "
                  f"sinking {pc('sinking')}, slide {_fmt(x['slide'], xp.get('slide'), 's', ' m/s', nd=2) if x['slide'] is not None else '-'}, "
                  f"pipeline contacts agree {pc('contact_agree')}")
        if not ft:
            print("    feet: no clicks yet")
        det, dp = d["detection"], pd.get("detection") or {}
        if det:
            L = det["labels"]
            f = lambda k: f"{det[k]}/{L}" + (f" (was {dp[k]})" if dp.get(k) is not None and dp.get(k) != det[k] else "")
            print(f"    labels {L}: punch found {f('event')}, right type {f('type')}, landed hit found {f('hit')}, "
                  f"right glove {f('hand')} | pipeline total: {det['events_total']} punches, {det['hits_total']} landed hits, "
                  f"{det['knockdowns']} knockdowns")
        else:
            print("    labels: none yet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    run(a.note)
