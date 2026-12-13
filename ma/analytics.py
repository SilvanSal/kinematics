"""Session analytics for one athlete: overview, technique per punch type, strengths, weaknesses, consistency &
fatigue, balance & footwork, data quality. Deterministic (rules in sport_packs/boxing/assessment.yaml); the LLM
only turns this report into coaching language later.

Categories (UI tabs): overview · technique · strengths · weaknesses · consistency · balance & footwork ·
data quality · comparison (needs the pro reference library) · coaching (LLM, later).
"""
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
LABELS = {"jab": "Jab", "cross": "Cross", "lead_hook": "Lead hook", "rear_hook": "Rear hook",
          "lead_upper": "Lead uppercut", "rear_upper": "Rear uppercut"}
KEY_PARAMS = ["peak_fist_speed_fit", "time_to_extension", "return_time", "elbow_at_extension", "extension_reach",
              "pelvis_rotation_markers", "chest_rotation", "shoulder_lead_ms", "guard_drop_m", "chin_lift",
              "com_margin_at_extension", "seg_peak_speed_hand"]


def _baselines(sk, events, fps):
    """Idle-guard reference values from frames that are not part of any punch (± 0.15 s)."""
    X, J = sk["xyz"], sk["J"]
    n = len(X)
    idx = {int(f): i for i, f in enumerate(sk["frames"])}
    busy = np.zeros(n, bool)
    pad = int(0.15 * fps)
    for e in events:
        a, b = idx.get(e["frame_start"]), idx.get(e["frame_end"])
        if a is not None and b is not None:
            busy[max(0, a - pad):b + pad + 1] = True
    idle = ~busy if (~busy).sum() > 0.1 * n else np.ones(n, bool)
    chin = X[:, J["m_chin"]] if "m_chin" in J else X[:, J["nose"]]
    guard = {s: np.linalg.norm(X[:, J[f"{s}_fist"]] - chin, axis=1) for s in "lr"}
    base = {f"guard_{s}": float(np.median(guard[s][idle])) for s in "lr"}
    if "markers" in sk:
        from .body_metrics import shoulder_metrics
        bm = shoulder_metrics(sk["markers"], sk["marker_names"])
        base["chin_above_shoulders"] = float(np.median(bm["chin_above_shoulders"][idle]))
    return base, guard, idx


def _eval(expr, env):
    try:
        return bool(eval(expr, {"__builtins__": {}}, env))   # rules are our own config, not user input
    except Exception:
        return None


def analyse(sk, fps, events, combos, footwork=None, qa=None, cam_motion=None, time_base="unknown",
            calibrated=False):
    rules = yaml.safe_load((ROOT / "sport_packs" / "boxing" / "assessment.yaml").read_text(encoding="utf-8"))
    J = dict(sk["J"])
    if "markers" in sk:                                   # landmarks addressable as m_<name>
        off = sk["xyz"].shape[1]
        for i, nme in enumerate(sk["marker_names"]):
            J[f"m_{nme}"] = off + i
        sk = dict(sk, xyz=np.concatenate([sk["xyz"], sk["markers"]], axis=1), J=J)
    base, guard, idx = _baselines(sk, events, fps)
    timed = time_base == "realtime"
    dur = len(sk["frames"]) / fps
    # ---- per-punch variables
    rows = []
    for e in events:
        v = {k: val for k, (val, unit) in e.get("params", {}).items() if val is not None and not
             (isinstance(val, float) and np.isnan(val))}
        p = idx.get(e["frame_peak"])
        o = "r" if e["side"] == "l" else "l"
        if p is not None:
            v["guard_drop_m"] = float(guard[o][p] - base[f"guard_{o}"])
            if "chin_above_shoulders" in v and "chin_above_shoulders" in base:
                v["chin_lift"] = float(v["chin_above_shoulders"] - base["chin_above_shoulders"])
        v.update(label=e["label"], hand=e["hand"], family=e.get("family", ""), target=e["target"],
                 token=e["token"], t=e["t_start"], frame=e["frame_start"],
                 untrusted="qa_untrusted_frames" in e.get("quality_flags", []))
        rows.append(v)
    trusted = [r for r in rows if not r["untrusted"]]

    # ---- overview
    mix = Counter(r["label"] for r in rows)
    ngrams = Counter()
    for c in combos:
        toks = c["tokens"].split("-")
        for k in (2, 3):
            for i in range(len(toks) - k + 1):
                ngrams["-".join(toks[i:i + k])] += 1
    in_combo = sum(len(c["tokens"].split("-")) for c in combos)
    overview = dict(duration_s=round(dur, 1), punches=len(rows), punches_per_min=round(len(rows) / dur * 60, 1),
                    mix={LABELS.get(k, k): n for k, n in mix.most_common()},
                    head_share=round(np.mean([r["target"] == "head" for r in rows]), 2) if rows else None,
                    combos=len(combos), share_in_combos=round(in_combo / max(len(rows), 1), 2),
                    top_sequences=[{"seq": s, "n": n} for s, n in ngrams.most_common(5)],
                    stance=(footwork or {}).get("summary", {}).get("stance_share"),
                    footwork=(footwork or {}).get("summary"))

    # ---- technique per punch type (medians)
    technique = []
    for lab, _ in mix.most_common():
        rs = [r for r in trusted if r["label"] == lab]
        med = {}
        for k in KEY_PARAMS:
            vals = [r[k] for r in rs if k in r]
            if vals and (timed or k not in ("peak_fist_speed_fit", "time_to_extension", "return_time",
                                             "shoulder_lead_ms", "seg_peak_speed_hand")):
                med[k] = round(float(np.median(vals)), 3)
        technique.append(dict(label=LABELS.get(lab, lab), n=len(rs), median=med))

    # ---- rules
    def applies(rule, r):
        at = rule.get("applies_to") or {}
        return all(r.get(k) == v for k, v in at.items())

    def run(rule):
        if rule.get("kind") == "tactical":
            return None
        if rule.get("needs_time_base") and not timed:
            return dict(id=rule["id"], title=rule["title"], status="skipped", reason="time base not confirmed")
        if rule.get("fps_min") and fps < rule["fps_min"]:
            return dict(id=rule["id"], title=rule["title"], status="skipped",
                        reason=f"needs >= {rule['fps_min']} fps footage (this clip: {fps:.0f})")
        cand = [r for r in trusted if applies(rule, r)]
        hits = [r for r in cand if _eval(rule["when"], r)]
        evaluated = [r for r in cand if _eval(rule["when"], r) is not None]
        if not evaluated:
            return dict(id=rule["id"], title=rule["title"], status="skipped", reason="parameter not available")
        share = len(hits) / len(evaluated)
        return dict(id=rule["id"], title=rule["title"], share=round(share, 2), n=len(hits), of=len(evaluated),
                    status="found" if share >= rule.get("min_share", 0.3) else
                    ("watch" if share >= 0.6 * rule.get("min_share", 0.3) else "not_found"),
                    min_share=rule.get("min_share", 0.3),
                    examples=[{"t": round(h["t"], 2), "frame": h["frame"], "label": LABELS.get(h["label"], h["label"])}
                              for h in hits[:6]],
                    why=rule.get("why"), cue=rule.get("cue"), scope=rule.get("scope", "fundamental"))
    weaknesses = [x for x in (run(r) for r in rules["weaknesses"]) if x]
    strengths = [x for x in (run(r) for r in rules["strengths"]) if x]
    # tactical rules
    if rows:
        top_lab, top_n = mix.most_common(1)[0]
        share = top_n / len(rows)
        weaknesses.append(dict(id="one_dimensional", title="Output dominated by one punch type",
                               status="found" if share > 0.7 else "not_found", share=round(share, 2),
                               detail=f"{LABELS.get(top_lab, top_lab)} = {share:.0%} of punches",
                               cue="Mix in the rear hand and body shots; vary levels.", scope="fundamental"))
        strengths.append(dict(id="combinations", title="Punches in combinations",
                              status="found" if overview["share_in_combos"] >= 0.5 else "not_found",
                              share=overview["share_in_combos"]))

    # ---- consistency & fatigue
    consistency = {}
    if timed:
        for lab, _ in mix.most_common(3):
            sp = [r["peak_fist_speed_fit"] for r in trusted if r["label"] == lab and "peak_fist_speed_fit" in r]
            if len(sp) >= 4:
                consistency[LABELS.get(lab, lab)] = dict(speed_cv=round(float(np.std(sp) / np.mean(sp)), 2), n=len(sp))
    fatigue = None
    if len(rows) >= 6 and timed:
        t0 = sk["frames"][0] / fps
        third_d = dur / 3
        rate = [sum(t0 + i * third_d <= r["t"] < t0 + (i + 1) * third_d for r in rows) / third_d * 60 for i in range(3)]
        sp_by = []
        for i in range(3):
            lo, hi = t0 + i * third_d, t0 + (i + 1) * third_d
            v = [r["peak_fist_speed_fit"] for r in trusted if lo <= r["t"] < hi and "peak_fist_speed_fit" in r]
            sp_by.append(round(float(np.median(v)), 2) if v else None)
        fatigue = dict(punches_per_min_by_third=[round(x, 1) for x in rate], median_speed_by_third=sp_by)

    # ---- balance & footwork
    margins = [r["com_margin_at_extension"] for r in trusted if "com_margin_at_extension" in r]
    balance = dict(off_balance_share=round(float(np.mean(np.array(margins) < 0)), 2) if margins else None,
                   median_margin_cm=round(float(np.median(margins)) * 100, 1) if margins else None)

    # ---- data quality & trust
    dq = dict(qa=(qa or {}).get("status"), quality_score=(qa or {}).get("quality_score"),
              untrusted_punches=sum(r["untrusted"] for r in rows), fps=round(fps, 1), time_base=time_base,
              camera=[c.get("kind") for c in (cam_motion or [])], calibrated=calibrated,
              notes=[n for n in [
                  "Chain order and shoulder lead need >= 50-60 fps footage." if fps < 50 else None,
                  "Speeds and durations hidden: time base not confirmed." if not timed else None,
                  "Moving camera: no absolute distances through the room." if not calibrated else None,
                  "Thresholds are draft coaching rules; pro comparison needs the reference library."] if n])
    return dict(overview=overview, technique=technique, strengths=strengths, weaknesses=weaknesses,
                consistency=dict(speed=consistency, fatigue=fatigue), balance=balance, data_quality=dq,
                baselines={k: round(v, 3) for k, v in base.items()},
                comparison=dict(status="needs reference library", modes=["profile", "signature", "weakness"]),
                coaching=dict(status="LLM interpretation not run yet"))
