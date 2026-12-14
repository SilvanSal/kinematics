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
PROMPT_VERSION = "2026-12-14.3"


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


def chat(messages, model=None, api_key=None, max_tokens=16000, temperature=0.1, timeout=300, retries=3, thinking=None):
    """OpenAI-compatible chat completion with JSON output. Returns (parsed_json, usage, raw_text)."""
    cfg = load_config()
    if DRY_RUN_DIR:
        path, n_img = _dump_request(messages, model or cfg.get("model", DEFAULT_MODEL), DRY_RUN_DIR)
        return {}, {"dry_run": str(path), "images": n_img}, ""
    model = model or cfg.get("model", DEFAULT_MODEL)
    api_key = api_key or cfg.get("api_key")
    if not api_key:
        raise RuntimeError("no DeepSeek API key (set it in the app's settings or DEEPSEEK_API_KEY)")
    # DeepSeek reasons by default and the reasoning counts against max_tokens: with 8000 tokens the first real call
    # spent all of them thinking and returned no answer. Default off (our questions are visual yes/no + boxes);
    # config 'thinking': 'low' | 'high' turns it on with that effort.
    thinking = thinking or load_config().get("thinking", "off")
    req_body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "response_format": {"type": "json_object"}}
    if thinking == "off":
        req_body["thinking"] = {"type": "disabled"}
    else:
        req_body["thinking"] = {"type": "enabled"}
        req_body["reasoning_effort"] = thinking
    body = json.dumps(req_body).encode("utf-8")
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

WHO IS WHO - the most important part. The first picture(s), "REF", are frames where we know for sure who is who:
the athlete has a box labelled ATHLETE, the opponent a box labelled OPPONENT. First study both fighters in REF and
describe how to tell them apart (trunks colour and pattern, shoes, skin tone, hair, build, headgear). Then, in every
frame, identify each fighter by that APPEARANCE - never by position: fighters swap sides, fall and turn around.
The position hints we give are only where our tracker saw him last and can be wrong. If you cannot tell who is who
in a frame, set "identity": "unsure" for that fighter and do not guess.
For EVERY frame return where each fighter is, even if only partly visible.

Answer format:
{{"appearance": {{"athlete": "<how to recognise him>", "opponent": "<how to recognise him>"}},
"frames": [
  {{"frame": <frame number>,
    "athlete":  {{"visible": "full|partial|hidden|absent", "box": [x1, y1, x2, y2] or null,
                 "identity": "sure|unsure", "seen": "<what you see that shows it is him, e.g. red trunks, white shoes>",
                 "posture": "standing|crouching|kneeling|sitting|lying|falling|unclear", "note": "..."}},
    "opponent": {{ same fields }} }}
]}}
"box" = tightest box around ALL visible parts of that fighter's body (if hidden: the box where his body must be,
judged from visible parts such as a glove, the head or the legs, and set "visible" to "hidden"; if he is not in
the picture at all: null and "absent")."""

REVIEW_TASK = """TASK: CHECK OUR 3D RECONSTRUCTION AND SAY WHAT HAPPENS. Our fitted skeletons are drawn on the frames:
RED = athlete, GREEN = opponent. Fighters: {fighters}
Clip: {clip_info}
Our pipeline's own findings so far (may be wrong - check them against the pictures):
{pipeline_findings}

You get two kinds of pictures, each announced with its id:
- CHECK pictures (one frame, id "F<frame>"): chosen where our reconstruction may be wrong (a fighter lost or hidden,
  skeleton far from the body, feet floating or sinking, bodies overlapping) plus some spread over the clip.
- STRIP pictures (id "S<n>", three frames side by side: BEFORE | MOMENT | AFTER, frame numbers printed above each
  part): chosen at moments where something may happen (a fist extends, a glove reaches the other fighter, a fighter
  drops). Judge the MOVEMENT across the three parts.
Pictures are crops around the two fighters.

For EVERY CHECK picture answer per fighter:
- skeleton_ok: does the RED skeleton lie on the athlete's body (GREEN on the opponent's)? true / false (on the wrong
  person, the referee, or clearly off the body) / "not_visible".
- feet: which of that fighter's feet are on the canvas: "both_down" | "left_down" | "right_down" | "none_down"
  (both in the air) | "not_visible" (out of the picture or hidden).
- posture: "standing" | "crouching" | "kneeling" | "sitting" | "lying" | "falling" | "unclear".
plus referee_blocks ("none" | "athlete" | "opponent" | "both").

For EVERY STRIP answer what happens in the MOMENT part:
- what: "punch" | "no_punch" (guard, feint, push, clinch, stretching) | "knockdown" | "clinch" | "unclear".
- for a punch: by (athlete/opponent), hand (lead/rear), punch (jab, cross, lead_hook, rear_hook, lead_upper,
  rear_upper), target (head/body), outcome (landed / blocked / missed / unclear), confidence 0-1.
- for a knockdown: who, first_contact (glove/knee/hip/back/head/unclear), confidence.
- feet of both fighters in the MOMENT part (same values as above).

Answer format:
{{"frames": [
   {{"id": "F<frame>", "frame": <frame>, "referee_blocks": "...",
     "athlete": {{"skeleton_ok": true|false|"not_visible", "feet": "...", "posture": "..."}},
     "opponent": {{"skeleton_ok": true|false|"not_visible", "feet": "...", "posture": "..."}} }} ],
 "strips": [
   {{"id": "S<n>", "frame": <the MOMENT frame>, "what": "...", "by": "athlete|opponent|null", "hand": "lead|rear|null",
     "punch": "...|null", "target": "head|body|null", "outcome": "landed|blocked|missed|unclear|null",
     "who": "athlete|opponent|null", "first_contact": "...|null", "confidence": 0.0-1.0,
     "athlete_feet": "...", "opponent_feet": "..."}} ],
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
def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def reference_frames(tracks, roles, n_ref=2, min_conf=0.5):
    """Frames where we are sure who is who: both fighters tracked, keypoints confident, boxes apart and large.
    One near the start and one later (appearance from two moments)."""
    ids = list(roles)
    if len(ids) != 2:
        return []
    A, B = tracks[ids[0]], tracks[ids[1]]
    ia = {int(f): i for i, f in enumerate(A["frames"])}
    ib = {int(f): i for i, f in enumerate(B["frames"])}
    cands = []
    for f in sorted(set(ia) & set(ib)):
        ba, bb = np.asarray(A["boxes"][ia[f]], float), np.asarray(B["boxes"][ib[f]], float)
        ca = float(np.mean(np.asarray(A["kp"][ia[f]])[:, 2]))
        cb = float(np.mean(np.asarray(B["kp"][ib[f]])[:, 2]))
        if min(ca, cb) < min_conf or _iou(ba, bb) > 0.05:
            continue
        size = min(ba[3] - ba[1], bb[3] - bb[1])
        cands.append((f, size * min(ca, cb)))
    if not cands:
        return []
    fr = np.array([c[0] for c in cands])
    sc = np.array([c[1] for c in cands])
    out = []
    for part in np.array_split(np.arange(len(fr)), n_ref):
        if len(part):
            out.append(int(fr[part[np.argmax(sc[part])]]))
    return out


def _reference_image(img, tracks, roles, frame, fighters):
    """Frame with both fighters boxed and labelled ATHLETE / OPPONENT (+ name)."""
    im = img.copy()
    for tid, role in roles.items():
        t = tracks[tid]
        i = list(map(int, t["frames"])).index(frame)
        x1, y1, x2, y2 = [int(v) for v in t["boxes"][i]]
        col = (255, 255, 255) if role == "athlete" else (0, 215, 255)       # white / yellow: not trunk colours
        cv2.rectangle(im, (x1, y1), (x2, y2), col, 4)
        name = (fighters.get(role) or {}).get("name") or ""
        cv2.putText(im, f"{role.upper()} {name}".strip(), (x1, max(30, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(im, f"{role.upper()} {name}".strip(), (x1, max(30, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    col, 2, cv2.LINE_AA)
    return im


def gate_boxes(boxes, sure, tracks, roles, h, w, log=print):
    """Reject AI boxes that cannot be right: on top of the OTHER fighter's tracked box in that frame (the AI took
    the wrong man - happened on Ali-Frazier after the knockdown), both fighters' boxes on the same spot, or the AI
    itself unsure who it is."""
    other = {r: [t for t, rr in roles.items() if rr != r] for r in roles.values()}
    tbox = {}
    for tid, role in roles.items():
        t = tracks[tid]
        tbox[role] = {int(f): np.asarray(t["boxes"][i], float) for i, f in enumerate(t["frames"])}
    out, why = {r: {} for r in boxes}, {"on the other fighter": 0, "both on one spot": 0, "unsure who": 0}
    for role, bb in boxes.items():
        orole = "opponent" if role == "athlete" else "athlete"
        for f, b in bb.items():
            if not sure.get(role, {}).get(f, True):
                why["unsure who"] += 1
                continue
            ob = tbox.get(orole, {}).get(f)
            if ob is not None and _iou(b, ob) > 0.3:
                why["on the other fighter"] += 1
                continue
            ab = boxes.get(orole, {}).get(f)
            if ab is not None and _iou(b, ab) > 0.6:
                why["both on one spot"] += 1
                continue
            out[role][f] = b
    rej = {k: v for k, v in why.items() if v}
    if rej:
        log(f"      LLM find: rejected boxes {rej}")
    return out, rej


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
    refs = reference_frames(tracks, roles)
    imgs = _read_frames(video, frames + refs)
    content = [{"type": "text", "text": FIND_TASK.format(fighters=fighters_text(fighters))}]
    h, w = next(iter(imgs.values())).shape[:2] if imgs else (1080, 1920)
    for f in refs:
        if f in imgs:
            content.append({"type": "text", "text": f"REF (frame {f}) - who is who, for sure:"})
            content.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(
                _reference_image(imgs[f], tracks, roles, f, fighters), width=1100)}})
    for f in frames:
        if f in imgs:
            content.append({"type": "text", "text": f"Frame {f} - hint: {_position_hint(tracks, roles, f, w)}:"})
            content.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(imgs[f])}})
    ans, usage, raw = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], model=model)
    out = {"athlete": {}, "opponent": {}}
    sure = {"athlete": {}, "opponent": {}}
    for fr in ans.get("frames", []):
        for role in ("athlete", "opponent"):
            r = fr.get(role) or {}
            b = r.get("box")
            if b and len(b) == 4 and r.get("visible") in ("full", "partial", "hidden"):
                x1, y1, x2, y2 = [float(v) for v in b]
                if 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
                    out[role][int(fr["frame"])] = [x1 * w, y1 * h, x2 * w, y2 * h]
                    sure[role][int(fr["frame"])] = r.get("identity", "sure") != "unsure"
    asked = {r: len(v) for r, v in out.items()}
    out, rejected = gate_boxes(out, sure, tracks, roles, h, w, log=log)
    log(f"      LLM find ({model}): {len(frames)} frames + {len(refs)} reference, boxes kept for athlete "
        f"{len(out['athlete'])}/{asked['athlete']}, opponent {len(out['opponent'])}/{asked['opponent']}, "
        f"cost ${cost_usd(usage, model):.3f}")
    if ans.get("appearance"):
        log(f"      LLM find: how to tell them apart: {ans['appearance']}")
    return out, dict(usage=usage, model=model, frames=frames, refs=refs, appearance=ans.get("appearance"),
                     rejected=rejected, raw=raw[:20000], prompt_version=PROMPT_VERSION)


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


def _crop_box(sk, roles, frames, w, h, tracks=None, pad=0.25):
    """One crop rectangle around both fighters over the given frames (from the overlay points or the 2D boxes)."""
    xs, ys = [], []
    for tid in roles:
        s_ = sk[tid]
        fr = list(map(int, s_["frames"]))
        for f in frames:
            if f in fr and s_.get("proj2d") is not None:
                P = np.asarray(s_["proj2d"][fr.index(f)])[:70]
                ok = (P[:, 0] > -0.2) & (P[:, 0] < 1.2) & (P[:, 1] > -0.2) & (P[:, 1] < 1.2)
                xs += list(P[ok, 0] * w)
                ys += list(P[ok, 1] * h)
            elif tracks is not None and tid in tracks:
                tf = list(map(int, tracks[tid]["frames"]))
                if f in tf:
                    b = tracks[tid]["boxes"][tf.index(f)]
                    xs += [b[0], b[2]]
                    ys += [b[1], b[3]]
    if not xs:
        return 0, 0, w, h
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    px, py = (x2 - x1) * pad + 40, (y2 - y1) * pad + 40
    x1, x2, y1, y2 = max(0, x1 - px), min(w, x2 + px), max(0, y1 - py), min(h, y2 + py)
    if (x2 - x1) < 0.35 * w:                                     # never crop tighter than a third of the frame
        c = (x1 + x2) / 2
        x1, x2 = max(0, c - 0.175 * w), min(w, c + 0.175 * w)
    return int(x1), int(y1), int(x2), int(y2)


def select_review_items(sk, roles, fps, fps_real, tracks=None, budget=40, size=(1920, 1080)):
    """Pictures for the REVIEW, by need (the pipeline's own signals), within a budget of pictures:
      strips  (before | moment | after, +-0.08 s REAL time): our hits and knockdowns, then punch candidates
              (fist extension peaks), pelvis dropping
      checks  (single frames): hidden / lost stretches, skeleton far from the 2D detection, feet floating or
              sinking, bodies overlapping; the rest of the budget spread over the clip.
    Returns (strips [(moment, [before, moment, after], reason)], checks [(frame, reason)])."""
    from .pose3d_sam import K
    tids = list(roles)
    frs = {t: np.asarray(sk[t]["frames"]).astype(int) for t in tids}
    common = sorted(set.intersection(*[set(v) for v in frs.values()])) if len(tids) > 1 else sorted(frs[tids[0]])
    allf = sorted(set().union(*[set(v) for v in frs.values()]))
    if not allf:
        return [], []
    d = max(2, int(round(0.08 * fps_real)))                      # 0.08 s of REAL time (slow motion: more frames)
    strips, used = [], set()

    def add_strip(f, why):
        if any(abs(f - u) < 2 * d for u in used):
            return
        ref = common if common else allf
        trip = [min(ref, key=lambda x: abs(x - g)) for g in (f - d, f, f + d)]
        strips.append((trip[1], trip, why))
        used.add(f)

    # 1. our own hits and knockdowns
    for t in tids:
        for h in sk[t].get("hits", []):
            if h.get("outcome") == "landed":
                add_strip(int(h["frame"]), f"our hit: {roles[t]} {h['hand']} glove -> {h['target']}")
        for k in sk[t].get("knockdowns", []):
            add_strip(int(k["frame_start"]), f"our knockdown: {roles[t]}")
    # 2. punch candidates: peaks of the fist's distance from the shoulder (both hands, both fighters)
    cands = []
    for t in tids:
        k = sk[t]["kp3d"]
        for s_ in "lr":
            reach = np.linalg.norm(k[:, K[f"{s_}_wrist"]] - k[:, K[f"{s_}_shoulder"]], axis=1)
            if len(reach) < 7:
                continue
            from scipy.signal import find_peaks
            pk, pr = find_peaks(reach, prominence=0.12, distance=max(3, int(0.25 * fps_real)))
            cands += [(float(pr["prominences"][i]), int(frs[t][p]), f"fist extends: {roles[t]} {s_}") for i, p in enumerate(pk)]
    for _, f, why in sorted(cands, reverse=True):
        if len(strips) >= budget * 0.55:
            break
        add_strip(f, why)
    # 3. a fighter dropping (pelvis falling fast)
    for t in tids:
        pel = sk[t]["kp3d"][:, [K["l_hip"], K["r_hip"]], 1].mean(1)
        if len(pel) > 10:
            drop = pel[:-int(0.2 * fps_real) or None] - pel[int(0.2 * fps_real):]
            if len(drop) and drop.max() > 0.25:
                add_strip(int(frs[t][int(np.argmax(drop)) + int(0.2 * fps_real)]), f"{roles[t]} drops")

    checks, cused = [], set()

    def add_check(f, why):
        if any(abs(f - u) < max(2, d) for u in cused) or len(checks) >= budget - len(strips):
            return
        checks.append((int(f), why))
        cused.add(f)

    for t in tids:
        s_ = sk[t]
        fr = frs[t]
        occ = np.asarray(s_.get("occluded", np.zeros(len(fr), bool)), bool)
        if occ.any():                                             # hidden stretches: their middle
            runs, start = [], None
            for i, v in enumerate(list(occ) + [False]):
                if v and start is None:
                    start = i
                if not v and start is not None:
                    runs.append((start, i - 1))
                    start = None
            for a, b in runs:
                add_check(int(fr[(a + b) // 2]), f"{roles[t]} hidden / interpolated")
        if s_.get("proj2d") is not None and s_.get("kp2d") is not None:   # skeleton far from the 2D detection
            P = np.asarray(s_["proj2d"])[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]]
            kp = np.asarray(s_["kp2d"])
            if len(kp) == len(P):
                err = np.where(kp[..., 2] > 0.5, np.linalg.norm(P * list(size) - kp[..., :2], axis=-1), np.nan)
                e = np.nanmedian(err, axis=1)
                if np.isfinite(e).any():
                    thr = max(3 * np.nanmedian(e), 60)
                    for i in np.argsort(np.nan_to_num(-e))[:4]:
                        if np.isfinite(e[i]) and e[i] > thr:
                            add_check(int(fr[i]), f"{roles[t]} skeleton {e[i]:.0f} px from the 2D detection")
        k = s_["kp3d"]                                            # feet floating / sinking
        sole = k[:, [K["l_heel"], K["r_heel"], K["l_big_toe"], K["r_big_toe"]], 1].min(1)
        for i in np.argsort(-np.abs(sole))[:3]:
            if abs(sole[i]) > 0.08:
                add_check(int(fr[i]), f"{roles[t]} lowest foot {sole[i] * 100:+.0f} cm from the floor")
    if len(tids) == 2 and common:                                 # bodies overlapping
        from . import collide
        a, b = tids
        ia = [int(np.flatnonzero(frs[a] == f)[0]) for f in common]
        ib = [int(np.flatnonzero(frs[b] == f)[0]) for f in common]
        pen, _ = collide.penetration(collide.points(sk[a]["kp3d"][ia], K), collide.points(sk[b]["kp3d"][ib], K))
        for i in np.argsort(-pen)[:3]:
            if pen[i] > 0.03:
                add_check(int(common[i]), f"bodies overlap {pen[i] * 100:.0f} cm")
    # fill: spread over the clip
    rest = budget - len(strips) - len(checks)
    if rest > 0:
        ref = common or allf
        for i in np.linspace(0, len(ref) - 1, rest + 2)[1:-1].astype(int):
            add_check(ref[i], "spread over the clip")
    return sorted(strips), sorted(checks)


def review(video, sk, roles, fighters, fps, clip_info, findings, model=None, max_images=40, extra_frames=(),
           log=print, tracks=None, fps_real=None):
    """Pictures chosen by need (select_review_items): strips for events, single frames for checks; our skeletons
    drawn, cropped around the fighters. Text-only models get the numbers instead."""
    cfg = load_config()
    model = model or cfg.get("model", DEFAULT_MODEL)
    max_images = int(cfg.get("max_images", max_images))
    cap = cv2.VideoCapture(str(video))
    size = (int(cap.get(3)) or 1920, int(cap.get(4)) or 1080)
    cap.release()
    strips, checks = select_review_items(sk, roles, fps, fps_real or fps, tracks, budget=max_images, size=size)
    frames = sorted({f for _, trip, _ in strips for f in trip} | {f for f, _ in checks})
    if MODELS.get(model, {}).get("vision"):
        imgs = _read_frames(video, frames)
        h, w = next(iter(imgs.values())).shape[:2] if imgs else (1080, 1920)
        content = [{"type": "text", "text": REVIEW_TASK.format(fighters=fighters_text(fighters), clip_info=clip_info,
                                                               pipeline_findings=findings)}]
        for f, why in checks:
            if f not in imgs:
                continue
            x1, y1, x2, y2 = _crop_box(sk, roles, [f], w, h, tracks)
            im = _draw_skeletons(imgs[f].copy(), sk, roles, f)[y1:y2, x1:x2]
            content.append({"type": "text", "text": f"CHECK picture F{f} (frame {f}, t = {f / fps:.2f} s; selected because: {why}):"})
            content.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(im, width=896)}})
        for n, (mid, trip, why) in enumerate(strips, 1):
            if not all(f in imgs for f in trip):
                continue
            x1, y1, x2, y2 = _crop_box(sk, roles, trip, w, h, tracks)
            parts = []
            for lab, f in zip(("BEFORE", "MOMENT", "AFTER"), trip):
                im = _draw_skeletons(imgs[f].copy(), sk, roles, f)[y1:y2, x1:x2]
                th = max(30, im.shape[0] // 14)
                im = cv2.copyMakeBorder(im, th, 0, 4, 4, cv2.BORDER_CONSTANT, value=(25, 25, 25))
                cv2.putText(im, f"{lab}  frame {f}", (10, int(th * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, th / 40, (255, 255, 255), 2)
                parts.append(im)
            hh = min(p_.shape[0] for p_ in parts)
            strip = np.hstack([cv2.resize(p_, (int(p_.shape[1] * hh / p_.shape[0]), hh)) for p_ in parts])
            content.append({"type": "text", "text": f"STRIP picture S{n} (frames {trip[0]} | {trip[1]} | {trip[2]}; "
                                                    f"selected because: {why}):"})
            content.append({"type": "image_url", "image_url": {"url": _jpeg_data_url(strip, width=1500)}})
    else:
        content = REVIEW_TEXT_ONLY.format(fighters=fighters_text(fighters), clip_info=clip_info,
                                          table=_numbers_table(sk, roles, frames))
    ans, usage, raw = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], model=model)
    ans = _strips_to_events(ans)
    log(f"      LLM review ({model}): {len(checks)} check pictures + {len(strips)} strips, "
        f"{len(ans.get('events', []))} events, cost ${cost_usd(usage, model):.3f}")
    return ans, dict(usage=usage, model=model, checks=checks, strips=[(m, t, w_) for m, t, w_ in strips], raw=raw[:40000],
                     prompt_version=PROMPT_VERSION)


def _strips_to_events(ans):
    """Strip answers -> the events list + per-frame feet entries the rest of the code expects."""
    ev = list(ans.get("events", []))
    frames = list(ans.get("frames", []))
    for st in ans.get("strips", []) or []:
        f = st.get("frame")
        if f is None:
            continue
        if st.get("what") == "punch" and st.get("punch"):
            ev.append(dict(type="punch", frame=f, by=st.get("by"), hand=st.get("hand"), punch=st.get("punch"),
                           target=st.get("target") or "head", outcome=st.get("outcome"), confidence=st.get("confidence")))
        elif st.get("what") == "knockdown":
            ev.append(dict(type="knockdown", frame=f, who=st.get("who"), first_contact=st.get("first_contact"),
                           confidence=st.get("confidence")))
        frames.append({"frame": f, "athlete": {"feet": st.get("athlete_feet")}, "opponent": {"feet": st.get("opponent_feet")}})
    ans["events"], ans["frames"] = ev, frames
    return ans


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
