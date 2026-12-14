"""Optional LLM step (DeepSeek API): a vision model looks at the video frames and fixes what the geometry pipeline
cannot decide on its own. It never produces 3D coordinates; it answers fixed questions in a fixed JSON format and
the pipeline applies the answers with its own rules.

Two calls per clip:
  FIND    (after tracking, before 3D)  frames where a selected fighter is missing / hidden -> his box in the image,
          so SAM 3D Body can reconstruct him there too (e.g. Frazier behind Ali).
  REVIEW  (after 3D)  our fitted skeletons drawn onto sampled frames -> per frame: skeleton on the right person?
          which foot is on the canvas (or not visible)? posture (standing ... lying)? referee in front? shot type;
          plus events (punches with outcome, knockdowns, clinches) as SUGGESTIONS for the user's labels.

Models (DeepSeek API, Dec 2026, api-docs.deepseek.com/quick_start/pricing):
  deepseek-flash   DeepSeek-V4.1-Flash  - reads images  -> FIND + REVIEW with frames
  deepseek-v4-pro  DeepSeek-V4-Pro      - text only     -> REVIEW from our numbers only (no frames)
Key: environment variable DEEPSEEK_API_KEY or data/llm_config.json {"api_key": ..., "model": ...} (git-ignored).
Frames of the clip are sent to DeepSeek's servers when this step is used.
"""
import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "data" / "llm_config.json"
BASE_URL = "https://api.deepseek.com"
MODELS = {
    "deepseek-flash": dict(label="DeepSeek V4.1 Flash (sees images)", vision=True, price_in=0.15, price_out=0.60),
    "deepseek-v4-pro": dict(label="DeepSeek V4 Pro (text only: reviews the numbers, no frames)", vision=False,
                            price_in=0.66, price_out=1.98),
}
DEFAULT_MODEL = "deepseek-flash"
PROMPT_VERSION = "2026-12-14.1"


# ---------------------------------------------------------------------------------------------- config / client
def load_config():
    cfg = {"model": DEFAULT_MODEL}
    if CONFIG.exists():
        try:
            cfg.update(json.loads(CONFIG.read_text(encoding="utf-8")))
        except ValueError:
            pass
    if os.environ.get("DEEPSEEK_API_KEY"):
        cfg["api_key"] = os.environ["DEEPSEEK_API_KEY"]
    return cfg


def save_config(**kw):
    cfg = load_config()
    cfg.update({k: v for k, v in kw.items() if v is not None})
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps({k: v for k, v in cfg.items()}, indent=1), encoding="utf-8")
    return cfg


DRY_RUN_DIR = None      # set to a folder: requests are written there (prompt + images) instead of being sent


def _dump_request(messages, model, folder):
    """Readable copy of a request: request.md (all text, image placeholders) + the images as JPEG files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    k = len(list(folder.glob("request_*.md"))) + 1
    lines, n_img = [f"# Request {k} to {model}\n"], 0
    for m in messages:
        lines.append(f"\n## {m['role']}\n")
        parts = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        for part in parts:
            if part["type"] == "text":
                lines.append(part["text"])
            else:
                n_img += 1
                name = f"request_{k}_img{n_img:02d}.jpg"
                (folder / name).write_bytes(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))
                lines.append(f"![]({name})")
    (folder / f"request_{k}.md").write_text("\n".join(lines), encoding="utf-8")
    return folder / f"request_{k}.md", n_img


def chat(messages, model=None, api_key=None, max_tokens=8000, temperature=0.1, timeout=300, retries=3):
    """OpenAI-compatible chat completion with JSON output. Returns (parsed_json, usage, raw_text)."""
    cfg = load_config()
    if DRY_RUN_DIR:
        path, n_img = _dump_request(messages, model or cfg.get("model", DEFAULT_MODEL), DRY_RUN_DIR)
        return {}, {"dry_run": str(path), "images": n_img}, ""
    model = model or cfg.get("model", DEFAULT_MODEL)
    api_key = api_key or cfg.get("api_key")
    if not api_key:
        raise RuntimeError("no DeepSeek API key (set it in the app's settings or DEEPSEEK_API_KEY)")
    body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                       "response_format": {"type": "json_object"}}).encode("utf-8")
    req = urllib.request.Request(BASE_URL + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read().decode("utf-8"))
            text = resp["choices"][0]["message"]["content"] or ""
            return _parse_json(text), resp.get("usage", {}), text
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}"
            if e.code in (400, 401, 402, 403, 404):
                break                                   # wrong key / model / request: retrying will not help
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
            last = str(e)
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"DeepSeek request failed: {last}")


def _parse_json(text):
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    i, j = t.find("{"), t.rfind("}")
    return json.loads(t[i:j + 1]) if i >= 0 and j > i else {}


def cost_usd(usage, model):
    m = MODELS.get(model, MODELS[DEFAULT_MODEL])
    return (usage.get("prompt_tokens", 0) * m["price_in"] + usage.get("completion_tokens", 0) * m["price_out"]) / 1e6


# ---------------------------------------------------------------------------------------------- images
def _jpeg_data_url(img, width=896, quality=80):
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _read_frames(video, frames):
    cap = cv2.VideoCapture(str(video))
    out = {}
    for f in sorted(set(int(x) for x in frames)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if ok:
            out[f] = im
    cap.release()
    return out


BONES = [(5, 6), (5, 7), (7, 62), (6, 8), (8, 41), (9, 10), (5, 9), (6, 10), (9, 11), (11, 13), (10, 12), (12, 14),
         (13, 17), (13, 15), (14, 20), (14, 18), (0, 1), (0, 2), (1, 3), (2, 4)]
COLOURS = {"athlete": (60, 60, 255), "opponent": (80, 220, 80)}          # BGR: red athlete, green opponent


# ---------------------------------------------------------------------------------------------- prompts
SYSTEM = """You are a meticulous boxing video analyst working inside an automatic 3D motion-analysis pipeline.
You receive single frames from a boxing clip (TV broadcast or training video), each stamped with its frame number.
Your answers are read by a program, not by a person: answer ONLY with one JSON object in exactly the requested format.

Rules:
- Report only what you can SEE in the frame. If something is not visible or you are unsure, say so with the
  dedicated value ("not_visible", "unclear", null) instead of guessing. A wrong confident answer is worse than "unclear".
- The two fighters are identified by the description given (trunks colour, skin, name); the referee is never a fighter.
- Coordinates are normalised image coordinates of the frame: x from 0 (left edge) to 1 (right edge),
  y from 0 (top edge) to 1 (bottom edge).
- "Rear hand" is the back hand of the stance (the right hand for an orthodox fighter, left for a southpaw);
  "lead hand" is the front hand.
- Keep "note" fields short (max 12 words)."""

FIND_TASK = """TASK: FIND THE FIGHTERS. In these frames our person tracker lost one or both fighters (they are hidden
behind the other fighter or the referee, partly out of the picture, or lying on the canvas).
Fighters: {fighters}
For EVERY frame return where each fighter is, even if only partly visible.

Answer format:
{{"frames": [
  {{"frame": <frame number>,
    "athlete":  {{"visible": "full|partial|hidden|absent", "box": [x1, y1, x2, y2] or null,
                 "posture": "standing|crouching|kneeling|sitting|lying|falling|unclear", "note": "..."}},
    "opponent": {{ same fields }} }}
]}}
"box" = tightest box around ALL visible parts of that fighter's body (if hidden: the box where his body must be,
judged from visible parts such as a glove, the head or the legs, and set "visible" to "hidden"; if he is not in
the picture at all: null and "absent")."""

REVIEW_TASK = """TASK: CHECK OUR 3D RECONSTRUCTION. On every frame our fitted skeletons are drawn:
RED = athlete, GREEN = opponent. Fighters: {fighters}
Clip: {clip_info}
Our pipeline's own findings so far (may be wrong, check them against the frames):
{pipeline_findings}

For EVERY frame answer:
- skeleton_ok: does the RED skeleton lie on the athlete's body (and GREEN on the opponent's)? true / false
  (false if it lies on the wrong person, the referee, or clearly off the body) / "not_visible".
- feet: which of that fighter's feet are on the canvas: "both_down" | "left_down" | "right_down" | "none_down"
  (both in the air: jumping, falling) | "not_visible" (feet out of the picture or hidden).
- posture: "standing" | "crouching" | "kneeling" | "sitting" | "lying" | "falling" | "unclear".
- referee_blocks: whom the referee hides: "none" | "athlete" | "opponent" | "both".
- shot: "wide" | "medium" | "closeup" | "replay" | "other".
Then list EVENTS you can see across the frames (use the frame numbers):
- punches: who throws, which hand (lead/rear), type (jab, cross, lead_hook, rear_hook, lead_upper, rear_upper),
  target (head/body), outcome (landed / blocked / missed / unclear), your confidence 0-1.
- knockdowns: who, frame where he goes down, which body part touches the canvas first (if visible).
- clinches: first and last frame.

Answer format:
{{"frames": [
   {{"frame": <n>, "referee_blocks": "...", "shot": "...",
     "athlete":  {{"skeleton_ok": true|false|"not_visible", "feet": "...", "posture": "..."}},
     "opponent": {{"skeleton_ok": true|false|"not_visible", "feet": "...", "posture": "..."}} }}
 ],
 "events": [
   {{"type": "punch", "frame": <n>, "by": "athlete|opponent", "hand": "lead|rear", "punch": "...",
     "target": "head|body", "outcome": "landed|blocked|missed|unclear", "confidence": 0.0-1.0}},
   {{"type": "knockdown", "frame": <n>, "who": "athlete|opponent", "first_contact": "glove|knee|hip|back|head|unclear",
     "confidence": 0.0-1.0}},
   {{"type": "clinch", "frame": <first>, "frame_end": <last>}}
 ],
 "overall": {{"identity_swapped": true|false, "note": "..."}}}}"""

REVIEW_TEXT_ONLY = """TASK: CHECK OUR 3D RECONSTRUCTION FROM ITS NUMBERS (you cannot see the video).
Fighters: {fighters}
Clip: {clip_info}
Per sampled frame you get, for each fighter: height of his lowest foot above the floor (cm), height of his pelvis
above the floor (cm), whether our 2D detector saw his ankles, distance to the other fighter (m) and our flags.
{table}
Decide from physical plausibility only (a boxer normally has at least one foot on the canvas; pelvis 70-100 cm when
standing; a fighter whose pelvis drops below 40 cm is going down):
Answer format:
{{"frames": [{{"frame": <n>, "athlete": {{"feet": "both_down|left_down|right_down|none_down|not_visible",
   "posture": "standing|crouching|kneeling|sitting|lying|falling|unclear"}}, "opponent": {{ same }} }}],
 "events": [{{"type": "knockdown", "frame": <n>, "who": "athlete|opponent", "confidence": 0.0-1.0}}],
 "overall": {{"note": "..."}}}}"""


def fighters_text(info):
    """info: {"athlete": {...}, "opponent": {...}} with name, trunks, stance, height."""
    out = []
    for role in ("athlete", "opponent"):
        f = info.get(role) or {}
        if not f:
            continue
        bits = [f.get("name") or role]
        if f.get("trunks"):
            bits.append(f"{f['trunks']} trunks")
        if f.get("stance"):
            bits.append(f"{f['stance']} stance")
        if f.get("height_m"):
            bits.append(f"{f['height_m']:.2f} m tall")
        out.append(f"{role.upper()} = " + ", ".join(bits))
    return "; ".join(out)


# ---------------------------------------------------------------------------------------------- FIND
def find_fighters(video, tracks, roles, fighters, fps, model=None, max_frames=24, log=print):
    """Ask where the selected fighters are in frames where our tracker lost them. Returns
    {role: {frame: [x1, y1, x2, y2] in pixels}} (only frames the model could place) + usage info."""
    cfg = load_config()
    model = model or cfg.get("model", DEFAULT_MODEL)
    if not MODELS.get(model, {}).get("vision"):
        log(f"      LLM find: {model} cannot see images -> skipped")
        return {}, {}
    n = max(int(t["frames"].max()) for t in tracks.values()) + 1
    have = {role: set(map(int, tracks[tid]["frames"])) for tid, role in roles.items()}
    first = min(min(v) for v in have.values())
    last = max(max(v) for v in have.values())
    missing = [f for f in range(first, last + 1) if any(f not in v for v in have.values())]
    if not missing:
        return {}, {}
    pick = sorted(set(np.linspace(0, len(missing) - 1, min(max_frames, len(missing))).astype(int)))
    frames = [missing[i] for i in pick]
    imgs = _read_frames(video, frames)
    content = [{"type": "text", "text": FIND_TASK.format(fighters=fighters_text(fighters))}]
    h, w = next(iter(imgs.values())).shape[:2] if imgs else (1080, 1920)
    for f in frames:
        if f in imgs:
            content.append({"type": "text", "text": f"Frame {f} - hint: {_position_hint(tracks, roles, f, w)}:"})
            content.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(imgs[f])}})
    ans, usage, raw = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], model=model)
    out = {"athlete": {}, "opponent": {}}
    for fr in ans.get("frames", []):
        for role in ("athlete", "opponent"):
            r = fr.get(role) or {}
            b = r.get("box")
            if b and len(b) == 4 and r.get("visible") in ("full", "partial", "hidden"):
                x1, y1, x2, y2 = [float(v) for v in b]
                if 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
                    out[role][int(fr["frame"])] = [x1 * w, y1 * h, x2 * w, y2 * h]
    log(f"      LLM find ({model}): {len(frames)} frames asked, boxes for athlete {len(out['athlete'])}, "
        f"opponent {len(out['opponent'])}, cost ${cost_usd(usage, model):.3f}")
    return out, dict(usage=usage, model=model, frames=frames, raw=raw[:20000], prompt_version=PROMPT_VERSION)


def add_boxes_to_tracks(tracks, roles, boxes, fps, max_gap_s=1.5):
    """Fill a fighter's missing frames between LLM boxes (interpolated) and next to his track; those frames get
    zero-confidence 2D keypoints and the 'occluded' flag, so the 3D step uses the box only."""
    added = {}
    for tid, role in roles.items():
        b = boxes.get(role) or {}
        if not b:
            continue
        t = tracks[tid]
        fr = list(map(int, t["frames"]))
        known = {f: t["boxes"][i] for i, f in enumerate(fr)}
        known_llm = {f: np.array(v) for f, v in b.items()}
        allk = sorted(set(known) | set(known_llm))
        new = []
        for f0, f1 in zip(allk, allk[1:]):
            if f1 - f0 <= 1 or (f1 - f0) > max_gap_s * fps * 4:
                continue
            for f in range(f0 + 1, f1):
                if f in known:
                    continue
                a0 = known.get(f0, known_llm.get(f0))
                a1 = known.get(f1, known_llm.get(f1))
                if f0 not in known_llm and f1 not in known_llm:
                    continue                            # only fill gaps the LLM actually touched
                w = (f - f0) / (f1 - f0)
                new.append((f, (1 - w) * np.asarray(a0, float) + w * np.asarray(a1, float)))
        for f, box in known_llm.items():
            if f not in known:
                new.append((f, box))
        if not new:
            continue
        new = sorted({f: bx for f, bx in new}.items())
        occ = t.get("occluded", np.zeros(len(fr), bool))
        F = np.r_[t["frames"], [f for f, _ in new]]
        B = np.r_[t["boxes"], np.stack([bx for _, bx in new])]
        Kp = np.r_[t["kp"], np.zeros((len(new),) + t["kp"].shape[1:])]
        O = np.r_[occ, np.ones(len(new), bool)]
        o = np.argsort(F, kind="stable")
        tracks[tid] = {"frames": F[o], "boxes": B[o], "kp": Kp[o], "occluded": O[o]}
        added[role] = len(new)
    return added


# ---------------------------------------------------------------------------------------------- REVIEW
def _draw_skeletons(img, sk, roles, frame):
    for tid, role in roles.items():
        s = sk[tid]
        p2 = s.get("proj2d")
        if p2 is None:
            continue
        fr = list(map(int, s["frames"]))
        if frame not in fr:
            continue
        P = np.asarray(p2[fr.index(frame)])
        h, w = img.shape[:2]
        for a, b in BONES:
            pa, pb = P[a] * [w, h], P[b] * [w, h]
            cv2.line(img, tuple(pa.astype(int)), tuple(pb.astype(int)), COLOURS[role], 3, cv2.LINE_AA)
    return img


def review(video, sk, roles, fighters, fps, clip_info, findings, model=None, max_frames=40, extra_frames=(),
           log=print):
    """Our fitted skeletons drawn on sampled frames -> per-frame checks + events (see REVIEW_TASK)."""
    cfg = load_config()
    model = model or cfg.get("model", DEFAULT_MODEL)
    common = sorted(set.intersection(*[set(map(int, sk[t]["frames"])) for t in roles])) or \
        sorted(set(map(int, sk[next(iter(roles))]["frames"])))
    pick = list(np.linspace(0, len(common) - 1, min(max_frames, len(common))).astype(int))
    frames = sorted(set(common[i] for i in pick) | {int(f) for f in extra_frames if f in set(common)})[:max_frames + 12]
    if MODELS.get(model, {}).get("vision"):
        imgs = _read_frames(video, frames)
        content = [{"type": "text", "text": REVIEW_TASK.format(fighters=fighters_text(fighters), clip_info=clip_info,
                                                               pipeline_findings=findings)}]
        for f in frames:
            if f in imgs:
                im = _draw_skeletons(imgs[f].copy(), sk, roles, f)
                content.append({"type": "text", "text": f"Frame {f} (t = {f / fps:.2f} s):"})
                content.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(im)}})
    else:
        content = REVIEW_TEXT_ONLY.format(fighters=fighters_text(fighters), clip_info=clip_info,
                                          table=_numbers_table(sk, roles, frames))
    ans, usage, raw = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], model=model)
    log(f"      LLM review ({model}): {len(frames)} frames, {len(ans.get('events', []))} events, "
        f"cost ${cost_usd(usage, model):.3f}")
    return ans, dict(usage=usage, model=model, frames=frames, raw=raw[:40000], prompt_version=PROMPT_VERSION)


def _numbers_table(sk, roles, frames):
    from .pose3d_sam import K
    soles = [K[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe")]
    rows = ["frame | " + " | ".join(f"{r}: lowest foot cm, pelvis cm, ankles seen" for r in roles.values())]
    for f in frames:
        cells = []
        for tid in roles:
            s = sk[tid]
            fr = list(map(int, s["frames"]))
            if f not in fr:
                cells.append("absent")
                continue
            i = fr.index(f)
            k = s["kp3d"][i]
            seen = bool(np.asarray(s.get("kp2d", np.zeros((len(fr), 17, 3))))[i][[15, 16], 2].min() > 0.4)
            cells.append(f"{k[soles, 1].min() * 100:.0f}, {k[[K['l_hip'], K['r_hip']], 1].mean() * 100:.0f}, {seen}")
        rows.append(f"{f} | " + " | ".join(cells))
    return "\n".join(rows)


def apply_review(sk, roles, ans, fps, log=print):
    """Use the review: (1) feet - where the model SEES a foot on the canvas, that fighter's lowest foot is put on
    the floor (vertical, interpolated between checked frames, only where it saw the feet); (2) frames whose
    skeleton is on the wrong person are flagged; (3) knockdowns it saw are kept as confirmations; events -> labels."""
    from .ring import shift_cam
    from .pose3d_sam import K
    soles = [K[n] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe")]
    rows = {int(r["frame"]): r for r in ans.get("frames", []) if "frame" in r}
    summary = {}
    for tid, role in roles.items():
        s = sk[tid]
        fr = np.asarray(s["frames"]).astype(int)
        k = s["kp3d"]
        down_f, down_dy, bad = [], [], []
        for f, r in rows.items():
            rr = r.get(role) or {}
            if f not in set(fr):
                continue
            i = int(np.flatnonzero(fr == f)[0])
            if rr.get("skeleton_ok") is False:
                bad.append(f)
            if rr.get("feet") in ("both_down", "left_down", "right_down"):
                down_f.append(f)
                down_dy.append(-float(k[i, soles, 1].min()))
        if len(down_f) >= 2:
            dy = np.interp(fr, down_f, down_dy)                   # vertical correction from the seen contacts
            d = np.zeros((len(fr), 3))
            d[:, 1] = dy
            for key in ("kp3d", "joints", "markers"):
                if key in s and s[key] is not None and len(s[key]) == len(fr):
                    s[key] = s[key] + d[:, None, :]
            s["xyz"] = s["kp3d"]
            if "ring_M" in s:
                shift_cam(s, d)
        s["llm_bad_frames"] = sorted(bad)
        summary[role] = dict(feet_seen_down=len(down_f), skeleton_off=len(bad),
                             median_feet_correction_cm=float(np.median(np.abs(down_dy)) * 100) if down_dy else 0.0)
    log(f"      LLM review applied: " + "; ".join(f"{r}: feet on canvas in {v['feet_seen_down']} checked frames "
        f"(correction median {v['median_feet_correction_cm']:.0f} cm), skeleton off in {v['skeleton_off']}"
        for r, v in summary.items()))
    return summary


def suggestions_to_labels(ans, fps):
    """Punch events -> the Labels tab's format, marked as suggestions (the user confirms or deletes them)."""
    out = []
    for e in ans.get("events", []):
        if e.get("type") != "punch" or e.get("punch") not in ("jab", "cross", "lead_hook", "rear_hook", "lead_upper", "rear_upper"):
            continue
        f = int(e.get("frame", 0))
        out.append(dict(label=e["punch"], t=round(f / fps, 3), frame=f, target=e.get("target", "head"),
                        role=e.get("by", "athlete"), outcome=e.get("outcome") if e.get("outcome") != "unclear" else None,
                        source="llm", confidence=e.get("confidence")))
    return out


# ---------------------------------------------------------------------------------------------- package helpers
def colour_name(bgr):
    """Rough colour word for a BGR mean (trunks), good enough to tell two fighters apart."""
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    h, s_, v = hsv
    if v < 60:
        return "black"
    if s_ < 45:
        return "white" if v > 170 else "grey"
    names = [(10, "red"), (22, "orange"), (34, "yellow"), (78, "green"), (96, "turquoise"), (130, "blue"),
             (150, "purple"), (170, "pink"), (180, "red")]
    return next(n for lim, n in names if h <= lim)


def trunks_colour(video, track, n=8):
    """Mean colour of the patch between hips and knees over a few good frames -> colour word."""
    cap = cv2.VideoCapture(str(video))
    cols = []
    sel = np.linspace(0, len(track["frames"]) - 1, min(30, len(track["frames"]))).astype(int)
    for i in sel:
        if len(cols) >= n:
            break
        k = track["kp"][i]
        if k[[11, 12], 2].min() < 0.5:
            continue
        hm = k[[11, 12], :2].mean(0)
        down = k[[13, 14], :2].mean(0) - hm if k[[13, 14], 2].min() >= 0.3 else np.array([0, np.linalg.norm(k[11, :2] - k[12, :2])])
        c = hm + 0.3 * down
        r = max(4, int(0.35 * np.linalg.norm(k[11, :2] - k[12, :2])))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(track["frames"][i]))
        ok, im = cap.read()
        if ok:
            patch = im[max(0, int(c[1]) - r):int(c[1]) + r, max(0, int(c[0]) - r):int(c[0]) + r]
            if patch.size:
                cols.append(patch.reshape(-1, 3).mean(0))
    cap.release()
    return colour_name(np.median(cols, 0)) if cols else None


def fighters_for_prompt(video, tracks, roles, fighter_info):
    out = {}
    for tid, role in roles.items():
        f = dict(fighter_info.get(role) or {})
        f.setdefault("name", role)
        try:
            f["trunks"] = trunks_colour(video, tracks[tid])
        except Exception:
            pass
        out[role] = f
    tr = [f.get("trunks") for f in out.values()]
    if len(tr) == 2 and tr[0] == tr[1]:                      # same colour word -> useless (or misleading): drop
        for f in out.values():
            f.pop("trunks", None)
    return out


def _position_hint(tracks, roles, frame, w):
    """'athlete last seen around x=0.31 (frame 260), opponent around x=0.62 (frame 263)' from the nearest
    tracked frames - the strongest cue for who is who when one is hidden."""
    bits = []
    for tid, role in roles.items():
        fr = np.asarray(tracks[tid]["frames"]).astype(int)
        if not len(fr):
            continue
        i = int(np.argmin(np.abs(fr - frame)))
        b = tracks[tid]["boxes"][i]
        bits.append(f"{role} tracked around x={((b[0] + b[2]) / 2) / w:.2f} (frame {fr[i]})")
    return "; ".join(bits)


def findings_text(sk, roles, fps):
    lines = []
    for tid, role in roles.items():
        s = sk[tid]
        for k in s.get("knockdowns", []):
            lines.append(f"- {role}: {k.get('kind', 'knockdown')} at frame {k['frame_start']} ({', '.join(k.get('parts', []))})")
        for h in s.get("hits", []):
            if h.get("outcome") == "landed":
                lines.append(f"- {role}: {('left' if h['hand'] == 'l' else 'right')} glove hit the {h['target']} at frame "
                             f"{h['frame']} (opponent's head moved {h['head_shift_cm']:.0f} cm)")
        bad = s.get("occluded")
        if bad is not None and np.any(bad):
            fr = np.asarray(s["frames"])[np.asarray(bad, bool)]
            lines.append(f"- {role}: hidden (interpolated) frames {int(fr.min())}-{int(fr.max())}")
    return "\n".join(lines) if lines else "- (none)"
