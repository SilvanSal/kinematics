# AI check (DeepSeek): what is sent, what comes back, what is done with it

Optional step (`ma/llm.py`). A vision model answers **fixed questions in a fixed JSON format**; the pipeline applies
the answers with its own rules. The model never produces 3D coordinates.

## Models (DeepSeek API, Dec 2026)

| Model id | What | Sees images | Price in / out per 1M tokens (off-peak) | Used for |
|---|---|---|---|---|
| `deepseek-flash` | DeepSeek V4.1 Flash | yes | $0.15 / $0.60 | FIND + REVIEW with frames (default) |
| `deepseek-v4-pro` | DeepSeek V4 Pro | no | $0.66 / $1.98 | REVIEW from our numbers only |

Peak hours (01-04 and 06-10 UTC, Mon-Fri) cost twice as much. Choose the model in the app: **AI check settings**.
Key: stored only on this computer in `data/llm_config.json` (git-ignored) or the `DEEPSEEK_API_KEY` variable.
**Frames of the clip are sent to DeepSeek's servers** when the check runs.

## Call 1 - FIND (after tracking, before the 3D step)

*Problem it solves:* our person tracker loses a fighter who is hidden behind the other fighter or the referee, partly
out of the picture, or lying on the canvas. Without a box there is no 3D body for those frames.

**Package:** system prompt (role, rules: only what is visible, "unclear" instead of guessing, normalised
coordinates, lead/rear definition) + task + fighter descriptions (name, trunks colour measured from the video,
stance, height) + up to 24 frames where a selected fighter is missing, each preceded by
`Frame n - hint: athlete tracked around x=0.31 (frame 260); opponent ... (frame 263)`.

**Answer:** per frame and fighter `visible` (full/partial/hidden/absent), `box` [x1,y1,x2,y2] (normalised),
`posture`, short `note`.

**Applied:** boxes are added to that fighter's track (interpolated between answered frames, only in gaps the model
touched), flagged as hidden, with no 2D keypoints -> SAM 3D Body reconstructs him from the box; the optimiser
ignores 2D there and the occlusion step keeps the motion continuous.

## Call 2 - REVIEW (after the 3D step)

*Problem it solves:* things the geometry cannot decide reliably - is the reconstruction on the right person, which
foot really stands on the canvas (floating / sinking), what happened (punches, outcomes, knockdowns).

**Package:** same system prompt + task + fighter descriptions + clip info (frames, fps, real time or slow motion)
+ **our own findings** as text (hits with head movement, knockdowns, hidden stretches - "may be wrong, check them")
+ pictures chosen **by need**, not spread evenly (budget 40, setting "pictures per clip" 8-120):
  - **STRIP pictures** (`S<n>`): three frames side by side - BEFORE | MOMENT | AFTER, +-0.08 s of *real* time
    (so in slow motion the frames are further apart) - for each of our landed hits, knockdowns, fist-extension
    peaks (punch candidates, up to 55 % of the budget) and pelvis drops. One frame cannot show whether a punch
    landed; the head snapping between MOMENT and AFTER can.
  - **CHECK pictures** (`F<frame>`): one frame where our 3D may be wrong - middle of hidden stretches, skeleton far
    from the 2D detection, lowest foot more than 8 cm above/below the floor, bodies overlapping - the rest of the
    budget spread over the clip.
  - all cropped around both fighters, **our fitted skeletons drawn on the real frame** (red athlete, green opponent).
With a text-only model: the same questions over a per-frame table (lowest foot height, pelvis height, ankles seen).

**Answer:** per CHECK picture: `referee_blocks` and per fighter `skeleton_ok`, `feet`
(both_down / left_down / right_down / none_down / not_visible), `posture`; per STRIP picture `what`
(punch / knockdown / nothing / unclear) with punch fields (by, hand, type, target, outcome, confidence) or
knockdown fields (who, first contact), plus feet; and `overall`.

**Applied:**
- **Feet:** where the model *sees* a foot on the canvas, that fighter's lowest foot is put on the floor; between
  checked frames the correction is interpolated; frames with feet out of sight are not forced (that is what made
  bodies wobble or slide off the video before).
- **Skeleton off the body:** frames are flagged (shown in the Analysis tab).
- **Knockdowns:** shown as "seen by the AI check".
- **Punches:** written as suggestions (`data/labels/<clip>.llm.json`); in the Labels tab *Add them as AI
  suggestions* puts them in the list marked **AI** - delete wrong ones, then save. They never count as ground truth
  until saved by the user.

## Dry run (no key, no cost)

`ma.llm.DRY_RUN_DIR = "<folder>"` writes every request as `request_k.md` + the JPEG frames instead of sending it,
to inspect exactly what the model would see (example: `out/yt_0vnOfawuQF4_5-13/llm_dry_run/`).

Prompt version: see `PROMPT_VERSION` in `ma/llm.py` (stored with every answer in `out/<clip>/llm_*.json`).
