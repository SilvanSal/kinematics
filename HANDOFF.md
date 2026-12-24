# HANDOFF: state of the project and what to do next

*Keep this file current. Any Claude session/account can continue from here. Last update: 2026-12-14 (late evening).*

## 00. CURRENT STATE + NEXT (2026-12-14 late evening) - start here
Full step-back review with before/after tables: **docs/REVIEW_2026-12-14.md**.
**New direction (2026-12-24, design, waiting for the user's OK per step): docs/PLAN_ASTRA.md** - whole fights in about 1 h:
cheap 2D + ring geometry on everything, a vision model reads contact sheets of the exchanges, SAM only on punch frames.
**The present ring fit is wrong** (camera 5 m instead of about 40 m away, see section 3 there): do not trust ring positions.
No paid AI model may be called for this without the user's explicit yes.
**New core (user, 24 Dec): no patches to the old pipeline, build `core/` from scratch; quality on 10-20 s snippets first, then cheaper
and faster, whole fights last; limit $15 per fight for now.** Parts: camera from the ropes, one joint fit per shot (prototype
`research/scale/precision/fit.py`), fast solver.
**Do not trust "px off YOLO" as quality:** in Tyson f399-404 YOLO puts the right wrist on the left wristband with 0.93 confidence while the
right glove hits the head. Confirmed hard cases: `data/hard_frames/cases.json`.
**Rule from now on:** a change stays only if `python -m ma.bench` is better on at least one clip and not worse on
any - judged against GROUND TRUTH first (user labels), stand-in numbers (px off the video, % feet in the air,
overlaps) second. We went in circles for two days because every fix was judged on stand-ins that pull against
each other, on one clip at a time.

### State (both clips re-run tonight, commit 584bc21 + later)
- Chain: tracking (+ backwards re-joining) -> speed curve -> [AI FIND] -> SAM 3D Body -> refine -> camera comp ->
  ring fit / estimated floor (`raise_floor`: floor moves, not the bodies) -> placement -> smoothing (real time) ->
  local no-overlap -> QA -> no-overlap -> **leg IK** (`ma/legik.py`: feet on the floor, never below, legs stay out
  of the other fighter) -> analysis on motion resampled to REAL time along the speed curve (`timebase.warp`) ->
  hits / knockdowns / punches / footwork / analytics -> body build from the **tale of the tape** (`ma/bodyshape.py`)
  -> viewer. [AI REVIEW] at the end.
- Benchmark (data/bench_history.jsonl, first entry): Tyson video 29/36 px, feet in the air 41/24 %, never below,
  overlap 0, labels: punch found 3/6, right type 2/6, landed hit 3/6. Ali-Frazier video 20/20 px, in the air
  35/29 %, never below, overlap 32/1438, no labels yet.
- AI check (DeepSeek Flash, key in data/llm_config.json, < 1 cent per clip): identity now right (reference
  picture with both fighters labelled, appearance not position, gate rejects boxes on the other fighter).
  Reasoning is OFF (it used the whole answer budget). Review: good at identity / knockdowns / "skeleton wrong"
  (flags Ali lying after the knockdown: our 3D there is wrong), useless for feet on old film (apron hides them),
  punch answers generic (uniform confidence, no types) -> turn reasoning ON (low) for the REVIEW step only.
- Viewer: speed buttons incl. 'real time x' (follows the speed curve; the x field scales it, saved per clip),
  Labels tab: punches (keys J C H K U I, B body, N not a punch; outcome 1 landed / 2 blocked / 3 missed),
  **Feet on the floor** mode, larger video (V), full screen (G), stick figure on/off (X).
- App: start with the desktop shortcut or `.venv\Scripts\python -m ma.app` (it was run in a terminal tab tonight).

### USER to do (ground truth - the bottleneck)
1. **Label punches** for Ali-Frazier and complete Tyson: type, glove, target, outcome (landed / blocked / missed).
   Label EVERY punch in a stretch (unlabelled = "not a punch").
2. **Foot labels WITH TIME:** Labels tab -> "Feet on the floor", play at 1/4x, **hold key 1 for as long as the LEFT
   foot stays on the floor, key 2 for the RIGHT foot**, let go when it lifts - so every contact is an interval
   (start + duration), not a click. One pass per fighter (O switches). Playing over a stretch again overwrites it.
   Saved to data/labels/<clip>.feet.json; scored by ma/bench.py (truly down but floating / sinking / sliding /
   does the pipeline's own contact detection agree).
3. Later: own phone training videos (the real target) into the test set.

### CLAUDE to do (in this order)
1. **Test-set runner** (`python -m ma.bench --rerun`): one command re-analyses every clip of the test set
   (data/bench_suite.json: clip, video, fighters, athlete/opponent track ids, time base) with the current code,
   then prints the benchmark table with history and the difference to the previous entry; ~1 h on the laptop,
   overnight. Test set: Tyson (TV), Ali-Frazier (old film, speed-ramped slow motion), pexels_7187515 (one person,
   gym - the day-one '55-105' clip that looked nearly perfect), one more stock clip, later the user's phone videos.
   Videos are moved to out/<clip>/video.mp4 by the app - the runner must copy them back.
2. **Step switches + ablation** (`--profile simple|full|-<step>`): every fancy step (ring fit, floor, leg IK,
   no-overlap, smoothing, AI check, ...) can be switched off; the runner compares simple vs full on the whole set.
   Answers whether the day-one version was better or the clip just easier. A step that does not earn its place on
   the benchmark goes.
3. AI REVIEW with reasoning on (low) + compare its punch suggestions with the user's labels in the benchmark.
4. Punch detection tuned against the labels (`ma/learn_punches.py`), not by hand.
5. Open: 3D of a fighter lying on the canvas (Ali after the knockdown, AI-boxed frames: SAM fails), Tyson ring edge
   in the Corona corner (37 % "outside the ropes"), trunk-colour words (called Frazier's pale green "red").

## 0. MASTER PLAN (user-confirmed order, 2026-12-13 evening) — execute top to bottom, commit + push after each
1. ✅ v1 DONE **Per-clip optimisation** (`ma/refine.py`, ~6 min/531 frames on RTX 2000): jitter (joint acc median 27→6),
   2D fit 21.6→15.9 px, stance-foot slide median 45→3 cm/s (p90 still ~55: weight transfer, lead-foot steps).
   Next: stronger double-support coupling, contact detection from 2D ankles, speed (windowed batches).
   Original spec: SMPLify-style temporal refinement of SAM output (2D fit, 3D prior,
   smoothness, fixed shape/scales, foot contacts). Eval: `PYTHONPATH=. python research/refine_eval.py <clip>`.
   Fixes sliding + leg jitter. Never smooth MHR Euler params directly (wrap at ±180° caused the old root jumps).
2. ✅ v1 DONE (synthetic 4/4, `ma/replay.py`, `research/replay_test.py`) **Slow-mo close-up → live mapper**: detect replays/close-ups, match them to the live action by pose-sequence
   alignment (DTW on view-invariant 3D features), estimate slow-mo factor + offset, fuse data (more samples per
   punch, e.g. knockouts). v1 + synthetic test, then real broadcast footage.
3. **Tests on other videos**: steady-cam full-body first (Pexels/own tripod), then broadcast fights.
4. ✅ DONE (`ma/fighters.py`, `--fighter`) **Fighter stats lookup step**: for known fighters fetch height/reach (public records, cited) → athlete table →
   fixed body scale/limb proportions in SAM refinement.
5. **Deep analytics** (research first): punches thrown/landed-style output stats, distance covered in the ring
   (e.g. Ali's movement), ring position/centre control, rhythm & bursts, predictability (transition entropy),
   tells (pre-punch movements), exposure windows, fatigue signatures, profiles that give non-obvious insights.
   Source to study for the structure of boxing analytics (user tip): YouTube channel "The Modern Martial Artist".
   **Schema: docs/ANALYTICS_SCHEMA.md** (layers L0 signals → L1 actions → L2 exchanges → L3 patterns → L4 phases →
   L5 insights). User adds: shots per target region, defence stats vs the attacker (how many defended, which
   defence), guard types + tightness (close/distant), commentator audio as time-aligned input (delay), analyst
   concepts → reusable signatures for every boxer.
6. **Library panel (right side)**: views by style, trainer lineage tree (fighters who became trainers), fighters;
   comparisons (e.g. Lewis jab vs Klitschko jab: parameters + overlaid 3D ghosts).
7. **Knowledge tree + tutorials** (`docs/KNOWLEDGE_SCHEMA.md`): Discipline → Style → Trainers (lineage) / Fighters
   → Techniques & combinations in the style's own numbering (e.g. peek-a-boo) → variants → phases with intention,
   execution, what to think, checkpoints; sources attributed (trainer, fighter, analyst, science); step-by-step
   tutorials with pro 3D ghost + user attempt comparison. Feeds the library panel (step 6).
8. ✅ v1 DONE (`ma/app.py`, `app/index.html`, `ma/research.py`; user starts it with `python -m ma.app`) **UI input (user asked)**: in the app, "Add clip": paste a link (or upload), choose start/end time(s) on a
   timeline, click athlete/opponent, optional fighter name -> stats lookup, then process. Needs a local server.
9. **Punch recognition from USER LABELS (decided)**: no more guessed thresholds. Viewer "Labels" tab (keys J/C/H/K/U/I,
   B body, N not a punch) -> data/labels/<clip>.json via the app -> `python -m ma.learn_punches <clips>`: path
   (straightness, curvature, direction shares) + elbow (angle, height vs shoulder, flare, forearm pitch) + speed/accel/
   rotation -> class medians + depth-3 decision tree (data/models/punch_rules.json). Label EVERY punch in a labelled
   stretch (unlabelled peaks there = "not a punch"). Current rule-based detector has boxing-context gates
   (guard, timing, forward, trunk lean, hand height) and reports rejected movements as "unclassified".
User wants short chat messages (save tokens).

## 1. Read first
- [RESEARCH.md](RESEARCH.md): concept, decisions (3D from one phone, DB from pro videos, 3 analysis modes, intention layer, storage, opponent analysis)
- [docs/UI_DESIGN.md](docs/UI_DESIGN.md): local web app, user journey, menus
- [sport_packs/_recipe/SETUP_PIPELINE.md](sport_packs/_recipe/SETUP_PIPELINE.md): how a new sport gets set up (research first)
- [README.md](README.md): how to run the CLI

## 2. Environment (Windows, RTX 2000 Ada 8 GB)
| Env | Python | Purpose |
|---|---|---|
| `.venv` | 3.11 (MS Store) | pipeline: ultralytics, mediapipe, opencv, scipy; **CUDA torch 2.14.1+cu130 (installed, GPU works)**; SAM 3D Body deps installed (no detectron2), `import sam_3d_body` OK |
| `.venv-mhr` | 3.12 (via `uv`) | MHR + pymomentum-core for the glTF export (`third_party/MHR/tools/mhr_export/export_gltf.py`) |
| `viewer/node_modules` | node 24 | three@0.170 + esbuild (bundles the offline standalone viewer) |

`third_party/` (git clones, ignored): `sam-3d-body`, `MHR`.
Models in `models/` (ignored): `yolo11m-pose.pt`, `pose_landmarker_heavy.task`.

**Blocked on Meta's review:** the user requested access to SAM 3D Body on 2026-12-13 (license accepted, "in review").
Once approved, the user runs `hf auth login` (below). Original note: SAM 3D Body weights are gated. Request access at
huggingface.co/facebook/sam-3d-body-dinov3 and run `.venv\Scripts\hf.exe auth login`. Check with:
`.venv\Scripts\python -c "from huggingface_hub import snapshot_download as s; print(s('facebook/sam-3d-body-dinov3'))"`

**Permission note:** starting a local web server (preview_start / http.server) was refused by the permission
classifier. Use the standalone export (`python -m ma.export_viewer <clip>` → `out/<clip>/viewer.html`) and open it
with file:// in the browser pane. The pane has no network: everything must be inlined (three.js is bundled by esbuild).

## 3. What works (v0.1)
- `python -m ma.cli videos/<clip>.mp4 [--athlete N --opponent M --time-base realtime --stance orthodox]`
  shot cuts → YOLO11-pose + ByteTrack → person-selection image → full-body segment detection → 3D (MediaPipe placeholder)
  → punch detection (2D-timed) → classification (rules in `sport_packs/boxing/actions.yaml`) → combos → overlay video,
  keyframes, SQLite (`data/movement.db`), viewer JSON. Caches tracking/3D in `out/<clip>/cache_*.pkl`.
- Test clips (Pexels, free license) in `videos/`: `pexels_7187515` (full body, side view, jabs: best test),
  `pexels_6296168` (full body, guard only → 0 punches, correct), `pexels_4438080` + `pexels_6296697` (close-ups, partial body).

## 3b. STATUS 2026-12-13 afternoon: SAM 3D Body runs end to end
- HF login done (user account), checkpoint `facebook/sam-3d-body-dinov3` downloaded (~/.cache/huggingface).
  Extra deps installed: termcolor (+ whatever `torch.hub` DINOv3 needed). 0.31 s/frame, 3.6 GB VRAM ("body" mode).
- `python -m ma.cli videos/<clip>.mp4 --backend sam3d --time-base realtime` → realistic MHR dummy in the viewer.
- **Mesh alignment:** SAM keeps the global orientation outside `mhr_model_params` (the exported root rotation jumps
  up to 180 deg/frame), so the glb is aligned per frame (`viewer_data.align_glb`: Umeyama of glb FK joints vs SAM
  joints, ~1 mm) and the composite is **baked into the glb root** (`tools/glb_bake_root.py`) → ONE interpolated root
  motion. BUG FIXED (user report): interpolating the glb root and a separate align transform independently spun and
  lifted the body BETWEEN frames (exact at whole frames only). Lesson: always check fractional times, not just frames.
- **Ground contact** for uncalibrated (moving-camera) clips: per-frame vertical shift so the lowest sole point is on
  the floor (smoothed 0.2 s); stored as `ground_dy`. Fixed "floating" (117/531 frames → 0). Horizontal camera motion
  is NOT removed yet (needs stabilisation, §4c item 4).
- glb: identity baked, morph targets + constant channels stripped (LOD3 clip 531 frames ≈ 1.7 MB).
- Excerpts for the in-app browser (≈1.2 MB file limit): `python -m ma.export_viewer <clip> --range 55:105 --lod 5`.
  Full clips: open `out/<clip>/viewer.html` in Chrome.
- Landmarks are **fixed vertex indices** per LOD (`models/mhr/landmarks_lod{1,2,3,5}.json`) → shape-independent.
- Per-punch body params (`ma/body_params.py`) + catalog with trust (`sport_packs/boxing/parameters.yaml`).
  Jab clip: segment peaks thorax 1.0 → upper arm 2.2 → forearm 3.5 → hand 4.1 m/s; min-jerk fist speed 4.2 m/s
  (two methods agree); extension ~220 ms, return ~140 ms. Chain ORDER unreliable at 24 fps (1 frame = 42 ms).
- Footwork v1 (`ma/footwork.py`): stance/switch/steps/pivots, camera-independent; stored as events (kind=footwork).
  Jab clip: 42 steps, 21 rear pivots, 1 switch (walk-in); guard-only clip: 0/0/0 (correct). NOT validated vs labels.
- Calibration engine (`ma/calibration.py`) + camera-motion classifier (`video.camera_motion`): all Pexels clips are
  moving cameras → calibration auto-skipped. **Needs a static tripod clip of the user to validate.**
- Athletic default body: identity from the shirtless boxer (`models/mhr/athletic_identity.npy`); preview
  `screens/5_mhr_body_skin_preview.html`. Realistic procedural gloves `viewer/glove.js`.

## 3g. State 2026-12-14 (night): what is ON / OFF and why (measured with ma/chaincheck.py)
Chain for broadcast clips (two fighters, moving camera): SAM 3D Body -> optimiser (`refine_chunked`, 200-frame pieces,
same body build, smoothing weight 25) with occlusion interpolation -> camera compensation (pan/tilt/zoom) -> ring fit
(canvas edges + fighters' feet as witness) -> `ring.place` with ONE size factor per fighter (scale about the camera:
picture unchanged, feet on the canvas) -> local no-overlap fit (`jointfit.fit_local`, windows around overlaps)
-> vertical feet snap (`ring.ground_snap`) -> whole-body peak-preserving smoothing (`ma/smoothing.py`, one adaptive
One-Euro cutoff per frame + fixed limb lengths) -> QA -> knockdowns (`ma/knockdown.py`) -> hits (`ma/impacts.py`)
-> viewer (overlay of the fitted skeleton on the video in the Labels tab: `proj2d`).
OFF (flags at the top of `ma/cli.py`), each because it made the video match or the motion worse:
- `FOOT_LOCK` (whole-body horizontal lock): slide 0.9 -> 0.6 m/s but video 30 -> 47-186 px.
- `ROPES_RULE` (shove fighters inside the ropes): moved Tyson up to 1.7 m -> moonwalking.
- `RING_KEEPS_FIGHTERS_INSIDE` (ring fit with feet inside): video 30 -> 44-61 px.
- `JOINT_FIT` (whole clip): hard foot rules made bodies wobble ("jelly fish"); no-overlap-only took 18 min / full GPU.
- `APPLY_GVHMR_PATH`: GVHMR's path pulled bodies 60-120 px off the video (GVHMR installed, unused).
- Optimiser foot lock (`FOOT_LOCK_IN_OPTIMISER`): same wobble problem.
Update (later that night): ring SIZE is estimated from the fighters' known heights (mean size factor -> 1; Tyson
clip x1.034 -> canvas 7.55 m), viewer scales its ring model (`ring_scale`). Local no-overlap fit
(`jointfit.fit_local`, `match_current=True`) now runs LAST, after feet snap + smoothing, starting from the current
state: Tyson overlaps 104 -> 0 in ~100 s, video match unchanged. Hits: combined head reaction rule
(shift/10 cm + turn/3x >= 1.5) keeps the knockout punch (6.52 s); slow-motion clips (time base not realtime) skip
the glove-speed rule. Optimiser in 200-frame pieces (`refine_chunked`): the 40 s Ali-Frazier clip ran on 8 GB.
Known open: standing-foot slide ~0.9/1.4 m/s (SAM leg jitter), Tyson 37 % "outside the ropes" in the Corona corner
(ring edge there 20-40 cm off), hit thresholds provisional (too many for the opponent in clinches), track lost when a
fighter lies on the canvas, whole-body face keypoints (chin/jaw) not added yet.
Body shape: each fighter's own SAM estimate at his real height (the "athletic" template was the "fat dummy").
UI: new app (`app/index.html`: job cards with next step, picker with 6 frames, library search) and viewer (top bar,
tabs, label mode with big video). Cloud: `cloud/setup_runpod.sh` (untested). Desktop shortcut -> `start_app.cmd`.
GPU: analyses capped at 90 % of graphics memory (`_limit_gpu`), PYTORCH_CUDA_ALLOC_CONF=expandable_segments.

## 3h. 2026-12-14 (day): slow motion, AI check, Ali-Frazier fixes
- **Time base computed** (`ma/timebase.py`, user: "auto-detect it by the speed of the movements"): 2D wrist speed
  in body heights/s, top 5 %; real-time fights ~7.0 bh/s (REF_P95). factor = 7.0 / measured; slow motion if
  factor >= 1.8 (or >= 1.3 when the title says slow motion). Tyson 7.2 -> real time; Ali-Frazier 2.86 -> x2.45.
  `fps_phys = fps * factor` goes into knockdowns, hits, events, body params, footwork, analytics; video + viewer
  keep the video fps. App: speed select (auto / real time / slow motion); viewer HUD shows real time.
  Written to `out/<clip>/timebase.json`.
- **Punch detector** without guard gates (style-dependent: Ali's low guard lost every punch); timing gates only
  in real time. **Tracks re-joined backwards** too (Frazier from frame 4). **Estimated floor**: `ring.floor_follow`
  + `ring.no_sink` (no body point below the floor; Ali sank when knocked down).
  **Replaced the same day:** `floor_follow` moved bodies vertically -> 7 -> 51-64 px off the video (also tried along
  the line of sight: 64-79 px, the low film camera makes the body grow). Now `ring.raise_floor`: the FLOOR moves
  (camera height + world arrays shift by one constant, picture unchanged) to the median height of the planted feet
  (image contacts). `no_sink` ignores the feet (SAM's toes dip a few cm; lifting for those cost 30 px, 71 % of frames)
  -> only acts when a knee/hip/hand/head is below the canvas (Ali going down: 4 % of frames). Ali-Frazier: video 7 px,
  planted foot in the air 57/43 % -> 46/40 %. No-overlap windows capped at 200 frames (8 GB ran out).
- **On the ground, rigid** (`ring.on_ground`, last geometric step, user rule: never below the floor, feet on it where
  planted, proportions untouched): one vertical translation per frame. Ali-Frazier: lowest point exactly 0, but median
  lift 8-10 cm -> video 16/11 -> 51/55 px, overlaps 7 -> 276 (SAM's two legs disagree: putting one planted foot down
  makes the other foot's toes poke through, so the whole body goes up). Candidate fix: leg IK (feet to the floor,
  pelvis/upper body stay on the video, bone lengths kept) incl. re-solving the 3D body's leg rotations.
- Smoothing now in REAL time (`fps_phys`) and also on the 3D body's joint rotations (`viewer_data.smooth_pose_params`):
  head/neck jitter 10x lower. Viewer: 'real time xF' (slow motion), 2x, 4x buttons; Labels play keeps the speed.
- **Leg IK replaces the rigid ground step** (`ma/legik.py`, last geometric step; user chose it). Pelvis + upper body stay
  as fitted to the video; only MHR leg pose params 50-67 change, solved through SAM's differentiable MHR model (GPU,
  Adam, 200 it., chunks of 300 frames). Targets: ankle joint + heel / big toe / small toe (carried rigidly by their
  leg joint) moved vertically: planted foot (image contacts) -> sole on the floor; else only out of the floor;
  temporal steadiness TSMOOTH 0.3; out of reach -> small rigid lift (never below). Mesh, joints, stick figure,
  camera arrays all updated. Tyson: video 28/36 -> 29/36 px, planted foot in the air 58/43 -> 41/24 %, slide
  unchanged, overlap 0. Ali-Frazier: video 16/11 -> 20/12 px (rigid lift was 51/55), in the air 54/40 -> 38/30 %,
  overlap 5 -> 43 frames -> fixed in the IK itself: thighs/shins may not enter the other fighter's capsules (same
  capsules as collide.py, penalty W_OVERLAP 300, TOL 1 cm; fighter A solved with B fixed, then B with A's result):
  43 -> 13 frames, the rest gloves on arms (blocking contact in clinches), feet/video unchanged. Slide
  unchanged, overlap 0. 3D body rotations smoothed before the IK (not at export). `MA_DUMP_IK=<file>` saves the state
  before the IK for quick iteration.
- **Speed curve (edited clips change speed)**: Ali-Frazier starts near real time (~x1.3) and slows to x3-6 towards
  the knockdown (one factor was wrong at both ends; user noticed). `timebase.curve`: wrist-speed factor in 4 s
  windows, smoothed, 1..10; `real_times` = fight clock per video frame; `timebase.warp` resamples each fighter's arrays
  onto a uniform REAL-time grid (fps samples per real second, 'frames' stay video frame numbers) -> knockdowns, hits,
  punches, body params, footwork, analytics all run on it (physical speeds), results keep video frames / video-clock
  times. Smoothing / IK / AI check use the median (`fps_phys`). Viewer: 'real time' follows the curve while playing,
  HUD shows the fight clock; the 'x' field scales the whole curve (median = the value) and is saved per clip.
- Slow-motion factor by hand: user says Ali-Frazier is clearly faster than the measured x2.3 (wrist-speed estimate
  too low for this clip). Viewer field 'real time x[..]' -> POST /api/timebase/<clip> -> data/timebase_overrides.json;
  `cli --slowmo-factor` or the override wins over the measurement in the next analysis.
- **AI check (optional, DeepSeek)** `ma/llm.py`, `docs/LLM_CHECK.md`: FIND (boxes for a fighter the tracker lost,
  before SAM) and REVIEW (after 3D: feet down, skeleton ok, punches/knockdowns). Pictures chosen by need: event
  strips BEFORE|MOMENT|AFTER (+-0.08 s real time) + checks where the 3D may be wrong, budget 40. Key stays local
  (`data/llm_config.json`, git-ignored). Model choice in the app (Flash with images, Pro text only). No real API
  call made yet (dry runs only: `ma.llm.DRY_RUN_DIR`).
- **Body build from the tale of the tape** (`ma/bodyshape.py`, `data/tale_of_tape.json`, user: "dummies still fat,
  they should have the fighter's researched stats"). SAM's build is a picture guess (Tyson's waist 101 cm vs 86 cm
  real). Now MHR's 45 identity coefficients are fitted (least squares, ~25 s) to the published weight + chest, waist,
  biceps (x0.94 relaxed), forearm, thigh, calf, neck, at the fighter's real height; girths measured on the mesh like
  a tape (convex outline of plane cuts). Fights with weight only (Ali-Frazier 1971): girths = ratio x
  sqrt(weight/height), ratios from the full tapes on file. Bone lengths stay with the video skeleton. Applied right
  before the .glb export; `out/<clip>/body_shape_<role>.json` keeps target / SAM / fitted numbers.
  Add new fights to `data/tale_of_tape.json` (inches/pounds as printed, with source).

## 3f. Ring, GVHMR, collisions, occlusion (2026-12-13, night)
- **Ring registration** `ma/ring.py` (docs/RING_AND_CAMERA.md): canvas colour under the feet -> canvas mask ->
  upper boundary = far/side edges -> cast onto the floor with the camera model -> far + left + right edge fitted to
  the 7.3 m square (each edge weighted equally; earlier fit collapsed to h=0 when far-edge points dominated).
  Tyson clip: edge error 3-7 cm, camera 2.68 m above canvas. `place()`: fighter moved along the ray of his lowest
  foot until it touches the canvas (every frame). Reprojection check: feet/hips/heads land on the real fighters.
- **Standing-foot slide still 0.7-1.3 m/s** with ring placement alone -> **GVHMR** (zju3dv, SIGGRAPH Asia 2024,
  research licence) installed: `.venv-gvhmr` (py3.10, torch 2.3 cu121), repo `third_party/GVHMR`, pytorch3d
  transforms vendored (no Windows build; `ops/knn` replaced by torch.cdist), SMPL/SMPL-X from the user's MPI
  accounts in `third_party/GVHMR/inputs/checkpoints/body_models`. Runner `tools/gvhmr_run.py` (our tracks, our
  camera rotation + zoom as K, 30 fps sampling); `ma/gvhmr.py` fits GVHMR's pelvis path onto the ring placement
  and takes its static-joint (foot contact) signal. **Missing:** gvhmr ckpt, hmr2 ckpt, vitpose ckpt (Google Drive
  blocks scripted downloads; user downloads them in the browser). Hugging Face re-uploads NOT used (pickles).
- **Less smoothing**: optimiser joint-acceleration weight 400 -> 25 (sweep `research/smooth_sweep.py`: 2D error
  12.1 -> 6.9 px, jitter 25 -> 52 m/s^2, raw 212). Head snaps are limited elsewhere (prior), not by this weight.
- **Body volumes** `ma/collide.py`: capsules (torso, head, arms, gloves, legs); per-frame minimal horizontal shift,
  line-of-sight cheap / sideways 10x; 3 passes. Tyson clip: overlap in 105 frames (max 20 cm) -> 3 (max 3 cm).
  Runs as the LAST step in viewer_data (after foot lock). Limb-level (IK) separation not done.
- **Referee occlusion** `track.stitch`: a fighter's broken track is continued by a new track starting <= 1.5 s
  later near the same place whose trunks colour (Lab, brightness x0.3, whole-track median) matches him better than
  the other fighter. Tyson clip: McNeeley 9 + 48 after 8 hidden frames -> knockdown now included. Gap frames
  get interpolated boxes, zero-confidence keypoints, flag `occluded`.

## 3e. Broadcast clips (2026-12-13, Tyson vs McNeeley test via the app)
- `ma/camcomp.py`: moving camera -> pan/tilt/zoom from the background (all tracked people masked), undone for all
  people together (SAM depth * zoom, rotation into the reference camera), ONE shared floor. SAM depth followed the
  2.3x zoom exactly (corr 1.00) before; after: constant. Fighter distance now camera-true (4.5 m at round start, 0.6 m clinch).
- `viewer_data.anchored_odometry`: on compensated clips the foot lock relaxes back to the camera position while
  no foot is planted (tau 0.3 s; planted 3 s) -> feet locked, fighters don't drift apart. Slide med 4-9 cm/s.
- Body shape: ALWAYS `models/mhr/athletic_identity.npy` (SAM per-person shape removed, user: "sad fat dummy");
  size from known height (refine). Preview clips deleted from the viewer.
- App: bundled ffmpeg (named ffmpeg.exe, on PATH before the first yt-dlp call), retry button, full log on failure.

## 3c. Automation + display (2026-12-13, late)
- **QA gate** `ma/qa.py` (runs right after 3D, before calibration/analysis): anatomy (feet above hips/head),
  left/right swaps, teleports (Hampel on body-local joints), speed limits (fist 16 m/s, body 6 m/s), spin
  (> 1500 deg/s), bone-length drift, floor penetration. Safe local issues are repaired by interpolating ALL per-frame
  arrays (keypoints, joints, markers, MHR params, cam_t); long runs are flagged → events get `qa_untrusted_frames`.
  Report: `out/<clip>/qa_report.json`; viewer shows status + red/orange ticks. SAM clip: PASS; MediaPipe: FAIL.
- **Display smoothing** `tools/glb_smooth.py`: Savitzky-Golay (5, 3) on quaternions + RotationSpline/CubicSpline
  resampling ×3 (full clips) / ×2 (excerpts). Wrist velocity jumps p95 2.1 → 1.1 m/s. Display only.
- Viewer timeline starts at the first data frame (excerpts started at 2.29 s but the timeline at 0 s = bug).
- Ring scene: black surroundings, subtle canvas grid (0.5 m minor / 1 m major).
- Viewer **Display panel** (persisted in localStorage when allowed): body solid/x-ray/hidden, stick figure (chain or
  left red/right green), joint dots, skin landmarks, joint angles (elbows/knees), centre of mass (segment-mass model)
  + base of support (green inside / orange outside), footprints, grid. Plain-language overview: docs/PIPELINE.md.
- LLM role (user + decided): research (sport packs), video selection, interpretation/coaching, and naming
  **unclassified moves** (cluster unknown events → keyframes → Claude proposes a name → user confirms once → new rule).
  Everything measurable stays deterministic. TODO: implement the unclassified-move loop.

## 3d. Analytics + display (2026-12-13, evening)
- **Analysis tab** (viewer) from `ma/analytics.py` → `out/<clip>/analytics.json`: overview (volume, rate, mix, top
  sequences, combos), weaknesses + strengths (rules in `sport_packs/boxing/assessment.yaml`, statuses found / watch /
  skipped, share + threshold + clickable example punches + cue), technique medians per punch type, consistency &
  fatigue (by time thirds), balance & footwork, comparison (placeholder: needs reference library), coaching
  (placeholder: LLM), data quality. Self-relative rules (guard drop / chin lift vs the athlete's idle guard).
- New per-punch params: `shoulder_lead_ms` (shoulder protraction onset before fist; telegraphing rule needs ≥ 50 fps),
  `shoulder_protraction_gain`, `com_margin_at_extension` (COM vs base of support, segment-mass model).
- Stick figure: 3D tubes with thickness slider; shoulder girdle (sternum/C7 → acromion → shoulder → elbow, scapula);
  head cross (neck→vertex, chin→forehead, temple↔temple, occiput→forehead). Landmarks ship to the viewer as `m_*`.
- Trails per body part (fists, elbows, shoulders, head, hips side, knees, ankles, heels, toe tips), length in s,
  optional "arm trails only during a punch".
- Landmarks: + `hip_lat` (greater trochanter) + `iliac_crest` → 42 landmarks.
- **Sliding (user: "it still slides")**: footstep odometry for uncalibrated clips (`viewer_data.footstep_odometry`:
  lock the stance foot frame by frame). Planted-foot slide median 45 → ~12-20 cm/s, but NOT solved: SAM's leg pose
  jitters (distance between two planted feet changes at 36 cm/s median). Rigid root shifts can pin only one foot.
  **Real fix = per-clip optimisation (§4b) with both-feet contact constraints → highest-priority next task.**
  Metric: `research/foot_slide.py viewer/data/<clip>.json`.
- Memory: the user's laptop ran low with several WebGL viewer tabs open; verify with one tab, close it afterwards.

## 4. Current task: realistic body + better 3D  (user feedback: capsule dummy was "garbage")
Goal: SAM 3D Body → MHR rigged mesh → three.js SkinnedMesh with interpolated playback.

Done:
- [x] `ma/pose3d_sam.py`: SAM 3D Body with our YOLO boxes (no detectron2), per frame `mhr_params (204)`, shape (median),
      `kp3d` MHR70 (incl. acromion, heels, toes), cam_t, joints; gravity alignment via floor-plane fit.
- [x] `ma/cli.py --backend sam3d` (untested: needs weights + CUDA torch); `ma/viewer_data.py` writes viewer JSON v2
      (`kp_names`, `kp3d`, `glb_b64`, `align`, `forward`, `rig` = RIG_MAP viewer-name → MHR joint).
- [x] `.venv-mhr` (py3.12, pymomentum-core 0.1.115, MHR editable from third_party) works. MHR assets in `models/mhr/assets`
      (lod0–6 fbx, compact_v6_1.model, mhr_model.pt).
- [x] `tools/mhr_glb.py` (run with .venv-mhr): params → animated glb, identity baked; writes `.rig.json` (127 joints:
      body_world, root, l_upleg, l_lowleg, l_foot, l_talocrural, l_subtalar, l_transversetarsal, l_ball, c_spine0-3,
      l_clavicle, l_uparm, l_lowarm, l_wrist, fingers, c_neck, c_head, c_jaw, l_eye, … plus *_twist*_proc bones).
- [x] `tools/glb_strip.py`: removes the 117 morph targets + COLOR_0 → LOD1 28 MB → 1.4 MB, LOD3 → 0.41 MB.
      **TODO: call it inside `viewer_data.export_glb` after mhr_glb.py.**
- [x] Viewer v2 (`viewer/index.html` + `viewer/skin.js`): GLTFLoader body, time-based interpolated playback,
      chain-coloured trails (arms cool / head violet / legs warm, left light / right dark), camera presets relative to
      the athlete's forward direction, gloves at the knuckles (wrist-bone frame), `window.__view/__seek/__trail` hooks.
- [x] Skin shader: light grey elastic suit with rest-space grid lines, black joint dots (front/back/both sides for
      knees, elbows, shoulders, hips, ankles, wrists), head guides (midline, eye line, ear circles). Verified on the
      rest-pose preview (`screens/5_mhr_body_skin_preview.html`). Old capsule viewer kept as `viewer/index_v1_capsules.html`.
- [x] Markers = **strategic anatomical landmarks** (user: "front of the knee is crucial, nipples, toe tips"), placed by
      ray-casting onto the rest surface (`viewer/skin.js → landmarkSpecs/placeLandmarks`), mocap-style (cf. Plug-in Gait):
      patella + medial/lateral knee, toe tip, heel, lateral malleolus, nipples, ASIS, acromion, olecranon, C7,
      sternum notch, navel, sacrum, chin. Debug hooks: `window.__landmarks()`, `window.__verts(x,y,w)`.
- [x] Landmarks extended (user): back of shoulders (posterior deltoid), shoulder front, scapula (lower blade),
      back of knees, head front/sides/back/top (forehead, temples, occiput, vertex) → **38 landmarks**.
- [x] **Single source of truth** `sport_packs/_body/landmarks.json` (viewer + analysis). `ma/landmarks.py` ray-casts
      them onto the LOD1 rest mesh → `models/mhr/landmarks_lod1.json` (vertex indices, committed).
- [x] **Virtual markers in the analysis**: `pose3d_sam.run` stores `markers` (N, 38, 3) = `pred_vertices[idx]` per frame
      (same transforms as kp3d). SAM fits the whole MHR body, so the dots exist in the analysis too, also from behind
      (inferred when facing away: add a visibility flag per marker from the camera direction, TODO).
- [x] `ma/body_metrics.py`: shoulder elevation + protraction per side, scapular spread, chin tuck (chin above
      shoulders, chin-sternum), chest/pelvis yaw + separation, clavicle joint angles from MHR params
      (`models/mhr/param_names.json`: r_clavicle_rx/ry/rz = 30–32, l = 40–42). Not yet wired into events/DB/UI.
- [x] Git initialised (videos, models, envs, third_party, out, viewer/data ignored).

Open:
- [x] CUDA torch in `.venv` (done 2026-12-13)  ~~ (`pip install "torch==2.14.1+cu130" torchvision --index-url https://download.pytorch.org/whl/cu130`;
      was downloading at ~0.3–0.5 MB/s), then SAM 3D Body deps (no detectron2):
      `pip install pytorch-lightning yacs einops timm roma omegaconf hydra-core braceexpand trimesh "huggingface_hub[cli]"`
- [x] HF access + login + first run DONE (see 3b). Original note: Then first run:
      `python -m ma.cli videos/pexels_7187515.mp4 --backend sam3d --time-base realtime` → check glb vs kp3d alignment:
      the glb's root motion comes from mhr_params (root_tx..rz in MHR space, probably cm + camera-oriented); kp3d is
      camera→Y-up→floor-rotated. Compute `align.matrix` = floor_rot · diag(1,-1,-1) · unit scale, and per-frame `align.t`
      from cam_t so mesh and keypoints coincide. Verify by overlaying kp dots ("Joints" button) on the mesh.
- [ ] **Root motion / no sliding (user request):** the boxer must travel through the ring like in the video.
      1) use SAM's per-frame cam_t (static camera) for global translation; 2) **foot locking**: detect foot contacts
      (heel/toe low + slow), pin planted feet and solve root translation from them (removes skating, gives exact step
      lengths); 3) moving/handheld camera: estimate camera motion from the background (feature tracking / homography)
      or switch to a world-grounded video model (GVHMR-style) later.
- [ ] Head guide eye line: uses l_eye/r_eye bind positions − 6 mm; verify on a few bodies.
- [ ] Live-clip glb size: animation of 127 joints × N frames. If >2 MB the in-app browser pane can't open the file;
      the user opens `out/<clip>/viewer.html` in Chrome directly, or allow a local server.

## 4b. Accuracy plan for SAM (user asked: "can we enhance it to our needs?")  — no retraining needed
1. Per-clip test-time optimisation of MHR params (SMPLify-style): fixed shape/bone lengths across the clip, temporal
   smoothness, joint limits, foot-contact constraints, 2D reprojection to sharp keypoints (YOLO / whole-body detector).
2. Personal calibration (user's measured height/limbs → fixed identity + scales).
3. SAM 3D Body keypoint prompts from a dedicated foot/hand 2D detector.
4. High-fps capture for punches.

## 4c. NEXT STEPS (priority)
0. **Per-clip optimisation of MHR params (fixes sliding + jitter)**: torch on GPU with the MHR TorchScript model
   (`~/.cache/huggingface/.../assets/mhr_model.pt`), losses: 2D reprojection to YOLO keypoints, temporal smoothness,
   fixed identity/scales, foot-contact (planted feet = zero velocity, on the floor), joint limits; init from SAM.
1. User records a static tripod clip (full body, steps F/B/L/R, jabs/crosses, 60–240 fps) → validate calibration +
   foot locking + footwork; read iPhone focal metadata (`calibration.focal_from_metadata`).
2. Labelled validation set (Lahkar protocol) → accuracy of punch types, footwork, speeds.
3. Per-clip optimisation (§4b) incl. foot contacts → smoother SAM motion, no skating.
4. Pan/zoom stabilisation (background homography) → "virtually static" broadcast shots; ring-based calibration.
5. Deinterlacing + source tiers + uncertainty per event (docs/SOURCE_QUALITY.md).
6. Viewer: show footprints only when calibrated; per-marker visibility (facing away = inferred).
7. UI v0.1 (needs permission to run a local server).

## 5. Other open requests from the user
0. ~~**Do LAST (user's explicit order, after everything else works):**~~ DONE v1 (athletic identity from the boxer clip,
   procedural gloves). Possible refinement: more muscular template, glove mesh from a modelled asset. (a) the default/preview body is "way too fat and
   unsporty" → use an athletic identity (e.g. SAM 3D Body's shape estimate of an athletic boxer clip, or tune the 45
   identity coeffs; real clips already use the athlete's own estimated shape); (b) **realistic boxing gloves** instead
   of ellipsoids (modelled glove mesh: cuff, thumb, padded fist; attached to the wrist bone, oriented to the knuckles).
1. **Footwork & stance library** (draft taxonomy in `sport_packs/boxing/actions.yaml` → `footwork:`): stance
   (orthodox/southpaw/switch), steps F/B/L/R, pivot, pendulum, L-step, shuffle (Ali), bounce; head movement slip/roll/pull.
   Needs: research step (instructor sources) → signatures on heels/toes/ankles in body frame → detector like punches.
   Depends on good feet tracking (MHR70 heels/toes) and root motion (§4).
2. Labelled test set of the user's own full-body clips → measure recognition accuracy.
3. Acceleration via minimum-jerk fit is implemented (`events._minjerk_fit`); validate on 240 fps footage (downsample test).
4. UI v0.1 (FastAPI + React) per `docs/UI_DESIGN.md`: needs permission to run a local server.
5. Re-base `ma/events.py` checks on MHR70 keypoints once SAM 3D Body runs (detector already takes a per-skeleton
   name→index map `sk["J"]`; MHR70 names in `ma/pose3d_sam.KP_NAMES`, fists = middle-finger first joints).

## 5a. Source quality (user: "60 fps is not realistic, sources are old online fight videos")
See `docs/SOURCE_QUALITY.md`: tiers A (own/modern precise) / B (modern broadcast) / C (historic: style & tactics only),
bob-deinterlacing of TV footage (50/60 fields/s), ring as calibration object for moving cameras (PnP on posts/ropes),
quality score + uncertainty per event, restoration only for detection never for measurement. TODO: implement
deinterlace detection in `ma/video.py`, quality score per event, tier field in DB (`clips.tier`, `events.uncertainty`).
Scene calibration (user idea, own static iPhone): lens from file metadata → floor plane + camera pose from foot contacts
→ foot-locked root motion in metres (also fixes sliding). Not built yet.

## 5b. Literature
`research/literature.md`: Lahkar et al. 2022 (markerless boxing kinematics): trust segment velocities + shoulder/elbow
flex-ext; don't score wrist angles / twist rotations; thorax→upper arm→forearm→hand peak velocities as kinetic-chain metric;
copy their punch protocol for our validation set. TODO: add `trust` + those velocity params to the parameter catalog.

## 6. Decisions already made (don't re-ask)
- One iPhone, monocular 3D; no LiDAR; no second phone.
- Reference DB built from pro videos: store links + derived data only, never the videos.
- Claude decides parameters through research and writes metric code; numbers always come from code.
- Three analysis modes: Profile / Signature (vs. pros and style cluster) / Weakness (evidence-based).
- Instructor material first for intentions/cues (tagged fundamental vs. style), science second.
- Opponent tracked too (movement only) for action→reaction patterns.
- Time base (real-time vs slow-mo) computed from movement speed (`ma/timebase.py`), user can override in the app.
- 3D model: SAM 3D Body + MHR (user's choice).
- Git remote: https://github.com/SilvanSal/kinematics (PUBLIC repo, branch main). Commit + push when work is done.
