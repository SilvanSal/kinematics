# Movement Analysis – Technical Research & Architecture Review

*As of 2026-12-13. Scope: AI video analysis of my own training (boxing, squats, other lifts) with comparison against a reference ("how it should be done").*

---

## 1. TL;DR

*Revised after reviewing the "AI tennis coach" approach. Constraints: one iPhone only; the reference database is built from pro videos; Claude researches and defines the parameters. Nothing is hand-written by me.*

1. **3D from one phone:** use learned **monocular 3D pose / body-mesh models** (SAM 3D Body, GVHMR, WHAM, MotionBERT-style 2D→3D lifting). They do the bone-length idea properly: a body model with fixed limb lengths, plus learned priors that resolve the front/back ambiguity. LiDAR isn't needed and a second phone isn't required.
2. **The reference is a *distribution of parameters across many pro videos*, not one perfect trajectory.** Every clip goes through the same pipeline and becomes a row of numbers (e.g. "hip turn at impact", "rear-hand distance from chin", "hip→shoulder lag"). You're compared against the spread of the pros (z-scores), which is exactly the heatmap in the tennis coach.
3. **Claude does the thinking, code does the measuring.** Claude researches which parameters matter and *writes the code* that computes them, and analyses the resulting table to find weak points. Claude never estimates numbers by "looking" at a video. Every number comes from code running on the tracked skeleton.
4. **The hard part is messy video, and it's solvable in the pipeline.** Pick the right person, cut out camera cuts and slow-mo replays, normalise for camera angle (this is where 3D really earns its place) and for body size (torso lengths), and flag low-quality clips.

---

> **Update:** pro sources are mostly historic, low-fps online footage; see [docs/SOURCE_QUALITY.md](docs/SOURCE_QUALITY.md) for source tiers and techniques.

## 2. The standard pipeline (what everyone converges on)

```
Video ─► Person detection/tracking ─► 2D keypoints ─► 3D lifting / body-model fit
      ─► Smoothing + bone-length constraints ─► Kinematic features (angles, velocities)
      ─► Segmentation (reps / individual punches) ─► Classification (which movement?)
      ─► Comparison vs reference (rules + DTW template) ─► Scores & deviations
      ─► Feedback generation (LLM) ─► UI (overlay video, charts, report)
```

You had stages 1–3 and the comparison. The missing stages are **segmentation**, **classification**, and **feature engineering**, and those are where most of the real work is.

### 2.1 Pose estimation options (2D)

| Option | Notes |
|---|---|
| **MediaPipe Pose / BlazePose** | 33 landmarks, runs on the phone, gives a rough "z". Good starting point; misses on fast punches and self-occlusion. |
| **YOLO11-Pose / RTMPose / ViTPose** | 17 COCO keypoints, higher accuracy, runs on GPU/desktop. Most boxing repos use YOLO11. |
| **Apple Vision (2D body pose)** | 19 joints, runs on the phone, free, fast. |

### 2.2 3D options (your central question)

| Approach | How it works | Pros | Cons |
|---|---|---|---|
| **A. iPhone LiDAR / ARKit body tracking** | ARKit fits a 91-joint skeleton using the camera + LiDAR. Vision's `VNDetectHumanBodyPose3DRequest` (17 joints) can take depth. | Real time, metric scale, built in. | LiDAR is low resolution and works to about 5 m. Developers report **inconsistent results** (height estimates swinging by several feet). ARKit can't record high-fps video at the same time. Fast punches blur. Rear camera only. **Not biomechanics grade.** |
| **B. Your idea: known bone lengths + foreshortening** | Classic method (Taylor, 2000): with each segment's length known, its projected length gives its depth offset. | Intuitive; uses your own measurements. | **Sign ambiguity:** a forearm tilted 30° toward or away from the camera looks the same, so every limb has 2 solutions (2^N for the whole body). Assumes orthographic projection. Sensitive to 2D keypoint noise. **Modern models already do this properly** (fixed limb lengths plus learned priors that pick the plausible solution). |
| **C. Monocular learned 3D (recommended start)** | 2D→3D lifting over time (MotionBERT, VideoPose3D), or full body-mesh recovery (**SAM 3D Body** by Meta, CVPR 2026; **GVHMR / WHAM / TRAM** for world coordinates over video). | One normal video, works offline on any footage, state-of-the-art accuracy (~35–55 mm joint error on benchmarks). Can be given *your* body shape. | Needs a GPU (offline processing, not live on the phone). Depth along the camera axis is still the weakest dimension. SAM 3D Body works frame by frame, so add temporal smoothing. |
| **D. Multi-camera (2+ phones) triangulation** | **OpenCap** (Stanford): 2 iPhones + a printed checkerboard → triangulated keypoints → OpenSim musculoskeletal model. | **Validated**: about 3.9–4.5° mean joint-angle error against Vicon mocap. Free and open source. Gives kinetics too (forces, joint moments). | More setup (2 phones, tripods, calibration). Processing in the cloud or offline. |

**Decision: C.** Use one iPhone, film at 60–240 fps, and process on the PC. Your body measurements become a **shape/bone-length prior** for the body model, so your idea survives in the form that works best. C is also the *only* option that works on pro footage (old broadcast clips have no LiDAR and no second camera), so the same 3D model must run on both your videos and the reference videos.

**Why 3D matters most for the database:** pro clips come from random camera angles. In 2D, "hip turn" filmed from the front and from the side gives completely different numbers. With a 3D skeleton you rotate every clip into the same **body-centred frame** (pelvis forward, gravity up), so a Tyson clip filmed from behind is comparable with your clip filmed at 45°.

### 2.3 Is 3D actually necessary?

Partly. Here's which movements need it:

- **Squat / deadlift / most lifts:** a well-placed **side view in 2D** captures most of what matters (depth, back angle, bar path, knee travel). A 45° view adds knee valgus. Many commercial form apps are essentially 2D with camera-placement rules. 3D helps, but camera discipline matters more.
- **Boxing:** **3D matters much more**. Hip and shoulder rotation, pivots, hooks and uppercuts all move along the camera's depth axis. Torso rotation (the angle between the shoulder line and the hip line) is close to impossible to read reliably in 2D from the front.
- **Rule of thumb:** if the important motion happens in a plane you can film side-on, 2D is enough. If it involves rotation about the vertical axis, use 3D.

---

## 3. Things missing from the concept

### 3.1 Frame rate and motion blur (big one for boxing)
A jab takes about 150–300 ms, which is only 5–9 frames at 30 fps, and the hand is blurred in most of them. **Record at 120 or 240 fps (slow-mo)** for punches. This is a bigger accuracy gain than LiDAR. 60 fps is fine for squats.

### 3.2 Segmentation and classification
Before comparing, the system has to know *where* each rep or punch starts and ends, and *what* it is (jab vs. cross vs. hook, pivot vs. step).
- Reps: peak/valley detection on hip height or knee angle (simple and reliable).
- Punches: wrist velocity peaks + elbow extension. Classify with rules first (straight / hook / uppercut by wrist path direction), then a small temporal model (LSTM / ST-GCN / transformer on keypoint sequences) once you have labeled data.

### 3.3 Feature engineering: the comparison language
Raw XYZ coordinates depend on body size, camera position, and stance. Express movement in **body-relative, scale-free features**:
- Joint angles (knee flexion, hip hinge, elbow extension, trunk lean)
- **Segment rotations** (pelvis yaw, thoracic yaw, the hip–shoulder separation called the "X-factor")
- **Kinetic chain timing**: in a good cross, peak angular velocity runs hip → shoulder → elbow → wrist, in that order with small delays. This is one of the most useful things to measure for punching technique.
- Checkpoints at key phases (e.g. "at full extension, the non-punching hand stays at the chin"; "at the bottom of the squat, hip crease is below the knee")
- Center-of-mass travel, base width, heel lift, chin/guard position

### 3.4 Time alignment
You and the reference won't move at the same speed. Use **DTW** (or its derivative-based variant) on the feature curves to align them, then compare phase by phase. Scoring = deviation per feature per phase, weighted by importance.

### 3.5 Normalization
Normalize for limb lengths, stance (orthodox/southpaw: mirror the data), and camera orientation (rotate into a gravity-aligned, body-forward frame).

### 3.6 Noise handling
Keypoint jitter will create fake "errors". Use smoothing (One-Euro filter / Savitzky-Golay), bone-length constraints, and confidence thresholds, and **don't report deviations smaller than the measurement error** (about 4–5° even in the best setups).

### 3.7 Validation
Record yourself doing things *deliberately wrong* (half squat, dropped guard, no pivot) and check that the system flags them. Without this you can't tell whether the system works.

---

## 4. The reference database: built from pro videos

### 4.1 How the tennis coach did it (and what to copy)
The tennis heatmap is a **parameter × person table**. Each column is one measurable parameter (toss-arm straightness, take-back out to side, hip turn, …). Each row is one player, and each cell's colour is how far that player sits from the pro average. All distances are in **torso lengths**, so body size and camera zoom cancel out ("Richard's take-back is 1.39 torsos vs. pros' 0.59"). Claude received that table and found each person's weak side, because the numbers carry the information.

The documented open-source attempt ([SFitz911/nextwork-build-an-ai-tennis-coach](https://github.com/SFitz911/nextwork-build-an-ai-tennis-coach)) used MediaPipe + OpenCV, found strokes from wrist-speed peaks, and normalised everything by torso length. **Its pro comparison failed** because the pro footage was edited, its playback speed was unknown, and the camera angles differed. Those are the three problems the ingestion pipeline below has to solve.

### 4.2 Ingestion pipeline: "drop in a Tyson clip → rows in the DB"
```
clip link + timestamps
 0. Fetch                          link + timestamps → yt-dlp pulls only that segment to a temp cache (deleted after, 4.12)
 1. Shot-cut detection            PySceneDetect → split into continuous shots, drop shots < 0.5 s
 2. Time base                     suggestion from metadata / replay graphics → Claude or I confirm (4.10)
                                  → "real-time" / "slow-mo ×N" / "unknown" (unknown = no absolute speeds)
 3. Person detection + tracking   YOLO11 + ByteTrack/BoT-SORT → every person gets a track ID; main athlete AND opponent kept (4.14)
 4. PERSON SELECTION              UI shows the first frame with numbered boxes → you click the athlete (and, in fights, the opponent)
                                  (or say "the fighter in black trunks": Claude picks the ID from keyframes;
                                  SAM 2/3 segmentation keeps the track locked through clinches and occlusion)
 5. 2D pose on those tracks       RTMPose / ViTPose (whole-body incl. hands); smoothing + confidence filtering
 6. 3D lift + body-frame          SAM 3D Body or GVHMR → 3D skeleton → rotate into pelvis-forward, gravity-up frame;
                                  mirror southpaws to orthodox
 7. Event segmentation            wrist-speed peaks + elbow extension → individual punches / reps / pivots
 8. Labelling                     rule-based guess (straight / hook / uppercut from the wrist path) + Claude checks
                                  keyframe strips; you confirm with one click
 9. Parameter extraction          run every metric function in the catalog (4.3) → one row per event
10. Quality gate                  per-row flags: low keypoint confidence, occluded hand, implausible speed,
                                  camera moving → stored, but excluded from baselines
11. Store                         events table + parameters table + metadata (source, athlete, fps, view angle,
                                  quality, style tags) + skeleton file for overlays / "ghost" playback
```
**Steps 4 and 8 are the only manual ones: one click each.** Everything else is automatic.

### 4.3 Who decides *which* parameters? Claude, through research
You don't write rules. The loop:
1. **Research:** Claude searches boxing biomechanics papers and coaching material (punch force studies, kinetic chain, footwork) and produces a **parameter catalog** of candidates with a definition, why it matters, and which movement and phase it belongs to.
   Example candidates for a cross: hip-turn amplitude, hip→shoulder separation (X-factor), hip→shoulder→elbow→wrist peak-velocity order and lags, rear-heel pivot angle, weight shift (centre-of-mass travel front/back), lead-hand distance to chin at extension, chin-tuck / shoulder-raise, punch extension (torso lengths), return time vs. extension time, peak fist speed and acceleration, elbow flare, head offset from the centre line, stance width.
2. **Implementation:** Claude writes each parameter as a small Python function on the 3D skeleton, e.g. `def hip_shoulder_separation(skel, event) -> float`.
3. **Visual verification:** for every new parameter the system renders an overlay (the angle drawn on the video at the measured frame). **You only look at the overlay and say "yes, that's the hip turn"**: no protractor, no maths.
4. **Automatic statistical screening:** a parameter is kept only if it is
   - **repeatable** (low spread across one athlete's reps),
   - **discriminating** (differs between athletes / skill levels), and
   - **robust to camera angle** (similar values for the same athlete filmed from different views).
   Claude drops or redesigns parameters that fail, so the catalog improves on its own as the DB grows.
5. **Open-ended research per analysis:** when you analyse a session, Claude may propose *new* candidate parameters ("your rear heel doesn't pivot on crosses: let me add pivot angle") and they go through steps 2–4.

### 4.4 What the comparison looks like (see 4.7 for the three analysis modes)
- **Against a population** (all pros, or "pressure fighters", "out-boxers"): z-score per parameter → tennis-style heatmap → Claude writes the analysis ("your weak side is the left hook: arm-only, hip turn 1.8 SD below pros").
- **Against one athlete** ("make me punch like Tyson"): your parameter vector vs. Tyson's average + DTW-aligned 3D ghost overlay of both skeletons side by side.
- **Against yourself:** progress over time, consistency across reps, fatigue drop-off late in a round.

### 4.5 Honest limits of pro footage (designed around, not ignored)
| Problem | Effect | Mitigation |
|---|---|---|
| Broadcast slow-mo / unknown fps | Speeds wrong by factor N, accelerations by N² | Time base labelled per shot by me/Claude, plus replay-vs-live matching (4.10). Ratios and orders (sequence, lag as % of punch duration) work even without a time base. |
| Old footage (Tyson era): 480i, interlaced, 30 fps, motion blur | Wrists vanish mid-punch | De-interlace to 60 fields/s. Trust *positions at checkpoints* (start, extension, return) more than the in-flight path. Lower quality weight. |
| Clinches / referee / opponent occluding | Wrong person, broken skeleton | Locked track (step 4) + quality gate. |
| Single 3D view still weak in depth | ±several degrees on rotations | Average over many punches; don't flag differences smaller than the spread. |
| Few clips per athlete | Noisy athlete baseline | Population baselines first; athlete-specific comparisons once ≥10 clean events exist. |
| Copyright | Fine for personal analysis | Don't redistribute the clips. The DB stores derived numbers and skeletons, not video. |

**On fist speed and acceleration from broadcast footage:** both are measurable once the time base (real time vs. slow-mo) is known, using model fitting instead of frame-to-frame differences. See 4.10 for how the time base is labelled and for the simulation results.

### 4.6 Where the LLM fits (updated)
| Task | LLM? |
|---|---|
| Researching which parameters matter | **Yes**, a core job |
| Writing the metric code | **Yes** (Claude Code) |
| Picking the person / labelling punch types from keyframes | **Yes**, with your one-click confirmation |
| Detecting slow-mo / cuts / bad clips | **Assists**, alongside signal-based checks |
| Analysing the z-score table, finding weak sides, coaching cues | **Yes**, a core job (the tennis "found weaker sides without being told" step) |
| Producing the numbers themselves by watching video | **No**: that's what the pose pipeline is for |

### 4.7 Three analysis modes (style ≠ weakness)
Comparing against the pro average alone would flag individual styles and strengths as faults (Tyson's low crouch, Roy Jones's low hands). So analysis runs in three separate modes:

| Mode | Question | Output | Judgement needed |
|---|---|---|---|
| **1. Profile** | What does this athlete do? | Absolute parameter values per movement + 3D ghost playback | None, purely descriptive |
| **2. Signature** | How does he deviate from other pros? | z-scores vs. the pro population **and vs. his style cluster** (peek-a-boo, out-boxer, pressure fighter…), framed as *distinctive*, not *bad* | Low |
| **3. Weakness** | Which deviations plausibly cost him something? | A short list of candidate weaknesses, each with evidence and a confidence level | High: Claude reasons over the evidence below |

**Evidence that turns a deviation into a weakness candidate (mode 3):**
1. **Invariant violated.** Parameters with *low* spread across *all* pros (e.g. hip rotation starting before fist acceleration) are likely physics or safety requirements; deviations there are suspicious. Parameters with *high* spread among pros are style. The DB learns this split from the data itself.
2. **Inconsistency.** Style is consistent; faults tend to appear only sometimes (after a combination, late in rounds, under fatigue, when moving backwards). High within-athlete variance under specific conditions is a signal.
3. **Outcome linkage.** In fight footage, label outcomes per event (punch landed? countered within 1 s?). "When his lead hand drops after the jab, he gets countered 3× more often" is real evidence. This is the hardest part and needs many labelled events.
4. **Compensation check.** A deviation may be compensated elsewhere (low guard + exceptional head movement). Claude has to check the linked parameters before calling it a weakness.
5. **Research cross-check.** Claude looks up what analysts and coaches documented about the athlete and checks whether the data agrees. Fighters with well-documented weaknesses double as a **test set** for mode 3.

For **my own** analysis, all three modes apply, but mode 3 is the default; for amateurs, deviations from invariants are usually real faults.

### 4.8 Intention layer: what you can't see in the video
Moving the right way spatially is not the same as moving *with the right intention*: where the weight is, what is tense and what is relaxed, what you are trying to do ("push the knees out", "drive the elbows up", "throw from the floor"). That knowledge is part of every movement in the DB and gets researched by Claude like the parameters.

**Per movement and per phase the schema stores:**
- **Intent:** the goal of the phase in words ("transfer rotation from the rear foot into the fist").
- **Weight distribution:** where the weight should be (e.g. 60/40 rear/front in guard, shifting forward at extension; mid-foot in the squat).
- **Tension / relaxation map:** what is braced (core, lats, glutes) and what stays loose (shoulders and hand until impact in a punch; fist only clenches at contact).
- **Breathing:** e.g. sharp exhale on the punch; brace and hold in the squat descent.
- **Cues:** short instructions in two forms:
  - *internal* (body-focused: "knees out", "elbows up"), and
  - *external* (focus on the effect: "spread the floor apart", "punch through the target"). Motor-learning research (Wulf et al.) generally finds external-focus cues work better, so external cues are preferred when both exist.
- **Observable proxies:** how the camera can partly check an intention (weight → centre-of-mass position over the base; relaxation → smooth fist speed curve with a fast retraction; "knees out" → knee-over-toe tracking). Intentions without a proxy are instruction-only.
- **Fault → cue links:** which cue is meant to fix which measured fault.

**How it's used:**
1. Before training: the movement card shows the intentions and cues as an instruction.
2. After analysis: a detected fault is reported *together with* the linked cue ("arm punch → *'turn the back foot like squashing a bug, let the hip throw the hand'*").
3. Retest: record again and check whether the linked parameter changed. The system tracks **which cues actually work for me**, because cue effectiveness is highly individual.
4. Optional: I log what I felt ("lower back tired", "felt it in the shoulders"), which is stored as subjective data next to the measurements.

### 4.9 Movement schema (draft)
```yaml
movement:
  id: boxing.cross
  family: boxing.punch
  sources: [citations from Claude's research]
  phases:
    - id: load
      intent: "Store rotation: rear hip loads, weight on the rear ball of the foot"
      weight: {rear: 0.6, front: 0.4, on: "balls of the feet"}
      tension: {braced: [core], relaxed: [shoulders, punching hand]}
      breathing: null
      cues:
        - {text: "Sit into the back hip", focus: internal}
      parameters: [hip_shoulder_separation, rear_knee_flex]
    - id: drive
      intent: "Fire from the floor: foot → hip → shoulder → fist"
      weight: {shift: "rear → front"}
      tension: {braced: [core, lats], relaxed: [fist until contact]}
      breathing: "sharp exhale"
      cues:
        - {text: "Squash the bug with the back foot", focus: external}
        - {text: "Punch through the target, not at it", focus: external}
      parameters: [rear_heel_pivot, kinetic_chain_order, chain_lags, peak_fist_speed]
      proxies:
        - {intent: "weight shift", parameter: com_forward_shift}
        - {intent: "relaxed hand", parameter: fist_speed_profile_smoothness}
  invariants: [kinetic_chain_order, lead_hand_at_chin]     # learned from pro data, not hand-set
  style_parameters: [stance_width, hip_shoulder_separation] # high spread among pros
  faults:
    - id: arm_punch
      signature: "pelvis peak velocity after fist peak velocity"
      fixes: ["Squash the bug with the back foot"]
```
Claude fills these files through research; data from the ingested pro clips later updates `invariants` / `style_parameters` automatically.

### 4.10 Time base: real time or slow-mo?
Labelled, not calculated from physics:
1. **Automatic suggestion:** file metadata (a 240 fps iPhone file is known), broadcast "REPLAY" graphics, and motion statistics.
2. **Claude or I confirm** per shot: real-time / slow-mo / unknown. One click, next to person selection.
3. **Bonus when available:** broadcasts usually show a punch live and then as a replay. Matching the same punch in both gives the exact slow-mo factor (replay duration ÷ live duration).
4. Shots tagged *unknown* keep all position, angle and order metrics; only absolute speeds and accelerations are left out.

**Acceleration accuracy (simulation, [research/accel_sim.py](research/accel_sim.py)):** a 60 cm punch in 150 ms (true peak speed 7.5 m/s, peak acceleration 154 m/s²), sampled with random timing and keypoint noise, 200 trials each:

| fps | noise | naive speed | naive accel | **model-fit speed** | **model-fit accel** |
|---|---|---|---|---|---|
| 30 | 1.0 cm | 85% ±4 | 53% ±4 | **100% ±5** | **100% ±9** |
| 30 | 2.5 cm | 86% ±7 | 55% ±8 | **102% ±12** | **105% ±26** |
| 60 | 1.0 cm | 97% ±4 | 89% ±10 | **100% ±3** | **99% ±6** |
| 60 | 2.5 cm | 105% ±10 | 117% ±26 | **101% ±8** | **102% ±16** |
| 240 | 1.0 cm | 132% ±12 | 623% ±126 | **100% ±2** | **100% ±4** |
| 240 | 2.5 cm | 201% ±32 | 1578% ±359 | **100% ±4** | **101% ±9** |

"Naive" = differences from frame to frame; "model fit" = fitting a minimum-jerk movement curve through all samples of the punch.
**Conclusion:** with a known time base, fist speed *and* acceleration are measurable even from 30 fps broadcast footage when fitted, with error bars of about ±10–25%. Naive differencing is unusable at high frame rates. Caveat: the simulated punch follows the fitted model exactly; real punches don't, so this needs validating on my own 240 fps clips (downsample to 30 fps and compare).

### 4.11 Athlete dimensions → personal body model
Same pipeline for pros and for me:
- **Inputs:** height, reach (wingspan, listed for almost every boxer), and weight where available. They come from public fighter records and Claude looks them up. For me: measured once.
- **Limb lengths:** start from standard anthropometric segment ratios (Drillis & Contini / Winter tables), refine with reach for arm length, then fit to the video skeleton.
- **Result:** a scaled body model per athlete → all metrics in **real metres** (and still also in torso lengths), better 3D fitting, and correct punch reach and fist speeds in m/s.

### 4.12 Storage: links and derived data, not videos
Don't keep pro videos. Store everything derived from them:

| Stored | Size | Where |
|---|---|---|
| Source link + start/end timestamps + athlete + time base | bytes | DB |
| 3D skeleton / body-model parameters per frame, per tracked person | ~10–100 KB per clip | DB / Parquet files |
| Parameter rows per event | bytes | DB |
| 3–5 small keyframe thumbnails with skeleton overlay | ~50 KB | local folder |

**Flow:** paste a link + timestamps → a downloader (`yt-dlp`) pulls only that segment into a temp cache → the pipeline runs → the **video is deleted automatically**. Re-analysis (e.g. after a better 3D model is released) just downloads the segment again from the link.

**On GitHub:** good for the code, the movement schemas and the derived data (a *private* repo also gives backup and version history). Not for the videos: there is a 100 MB file limit, it isn't meant as media hosting, and putting fight footage in a repo is redistribution of copyrighted material. Note also that downloading from platforms like YouTube is against their terms of use. Keep it to personal analysis and don't redistribute footage.

### 4.13 3D viewer: replay as a game-like dummy
Because the skeleton/body model is stored, the video isn't needed to *see* the movement:
- **Browser viewer** built with three.js. The fitted body model, or a rigged humanoid with the skeleton motion retargeted onto it, plays in a 3D scene.
- **Controls:** orbit/zoom the camera freely, play / pause / frame-step / slow-motion, loop one punch.
- **Overlays:** fist trajectories as trails, joint-angle arcs, centre of mass + base of support on the floor, velocity colour on limbs, weight-distribution indicator.
- **Comparison:** my dummy and a pro's dummy side by side or overlaid as a "ghost", time-aligned (DTW), same body size or each at real size.
- **Both fighters** in the same scene (4.14).
- **Export:** BVH/glTF animation to open in Blender or a game engine.
- **License check needed** before choosing the body model: SMPL is free for non-commercial use only; check MHR (from SAM 3D Body) and any rigged avatar.

### 4.14 Opponent and interaction analysis
In fight footage **both fighters are tracked and reconstructed**. The opponent gets *movement* analysis only (no style profile, no faults); the goal is to understand action → reaction.
- **Shared 3D scene:** both skeletons placed on the same floor plane (camera height and ground plane estimated per shot), so distance and angles between the fighters are known.
- **Interaction parameters:** range (distance in reach units), relative angle / who controls the centre, lead-foot positioning (outside / inside the opponent's foot), head position relative to the opponent's centre line.
- **Action → reaction events:** the opponent's action is labelled (jab, cross, feint, step in) and the main athlete's response within a time window is recorded: type (slip, roll, parry, block, step back, counter), **latency** (ms from the opponent's punch start), and what follows.
  > e.g. *"Opponent jab → Tyson slips right (latency 180 ms) → right hook to body, 68% of 41 cases"*
- **Queryable patterns:** "show me every counter Tyson threw after a jab", "how does Mayweather react to pressure at close range", and these as 3D replays in the viewer.
- **For me (later):** shadowboxing has no opponent, but sparring or pad work can use the same system (pad holder as the "opponent").
- **Hard part:** clinches and overlapping bodies cause identity swaps between the two fighters. Locked tracking (SAM 2/3 masks) + Claude/me fixing swaps in the UI.

### 4.15 Intention research: instructors first, science second
Practical coaching instruction from great trainers (books, instructional videos) is more direct and usable than scientific papers. So the source order is:
1. **Instructor material (primary source for intentions and cues):**
   - **Instructional videos:** transcribe (YouTube captions or local Whisper), and Claude extracts intent, weight, tension, breathing, cues and common faults into the schema, **with link + timestamp** as the source.
   - **Even better:** run the instructor's demonstration through the movement pipeline. The spoken cue ("turn the back foot like squashing a bug") gets linked to the *actual measured movement* at that timestamp. That gives a cue *and* a reference movement from the same expert.
   - **Books:** from my own copies (PDF / photos of pages) or my notes. Claude extracts and paraphrases, storing the book + page as reference, not the full text.
2. **Scientific literature (secondary):** checks the mechanics (e.g. whether a cue's claim about force or injury risk holds up) and fills gaps.
3. **Conflicts are kept, not averaged.** Different schools teach differently (e.g. peek-a-boo vs. Philly shell guard). Every cue is stored with its **school / instructor**, and matched to the style cluster (4.7) and to my chosen style.
4. **Cue effectiveness for me** (4.8) decides over time which instructor's cues actually work for my body.

Schema addition per cue:
```yaml
cues:
  - text: "Squash the bug with the back foot"
    focus: external
    phase: drive
    school: classic
    source: {type: video, ref: "<url>", t: "03:12"}
    demo_event_id: evt_8812   # the instructor's own measured demonstration
    fixes: [arm_punch]
    my_effectiveness: null    # filled from my retests
```

---

## 5. Prior art to learn from

| Project | Why it's relevant |
|---|---|
| [OpenCap](https://www.opencap.ai/) (Stanford) | Best-validated phone-based 3D biomechanics (2 iPhones → OpenSim). Open source. Reference architecture for accuracy. |
| [SAM 3D Body](https://arxiv.org/abs/2602.15989) (Meta, CVPR 2026) | State-of-the-art single-image 3D body mesh, 70 keypoints, promptable. Candidate 3D backbone. |
| GVHMR / WHAM / TRAM | Video-based 3D body motion in world coordinates (handles a moving camera and gravity). |
| [barteg/boxing-analyzer](https://github.com/barteg/boxing-analyzer) | YOLO11 pose → per-punch metrics (about 40 per punch), CoM, footwork, coaching report. Closest to your boxing goal. AGPL. |
| [ACM40960/Boxing](https://github.com/ACM40960/Boxing) | YOLO11 + LSTM punch/block/stance classification. |
| [Jamil2009/boxvision](https://github.com/Jamil2009/boxvision) | Browser and on-device; punch count, wrist speed, guard watching, rule-based punch types. |
| [orlandol23/ai-boxing-instructor](https://github.com/orlandol23/ai-boxing-instructor) | MediaPipe + Claude for coaching text. Shows the "LLM as narrator" pattern. |
| Commercial: Kemtai, Onyx, Sency, Tempo (fitness); PunchLab, FightCamp/Hykso (boxing; partly sensor-based) | Product patterns: camera-placement guidance, rep counting, cue phrasing. |

---

## 6. Architecture & roadmap (revised)

**Stack:** the iPhone records (slow-mo for punches). On the PC: a Python pipeline (GPU) + SQLite/Postgres DB + a small local web UI (person picking, label confirmation, overlays, heatmap) + Claude Code / Claude API as the research and analysis layer.

```
movement_analysis/
  ingest/        cuts, speed check, tracking, person selection, pose 2D/3D, segmentation
  metrics/       one file per parameter (Claude-written), plus catalog.yaml (definition, source, status)
  db/            events, parameters, athletes, clips, quality flags
  analysis/      z-scores, heatmap, DTW ghost overlay, parameter screening stats
  ui/            pick person, confirm labels, review overlays, view reports
  research/      Claude's parameter research notes + citations
```

| Phase | Goal | Done when |
|---|---|---|
| **1. Pipeline on my own clips** | One iPhone → track → 3D skeleton → punch segmentation → overlay video | Jab/cross clips produce clean skeletons + correct punch count |
| **2. Ingestion of pro clips** | Cut detection, speed check, **person selection**, quality gate | A Tyson clip with a referee and opponent ends up as labelled punch events of the right person |
| **3. Parameter research loop** | Claude researches boxing biomechanics → catalog → metric code → overlays → screening stats | ~15–25 screened parameters for jab / cross / hook |
| **4. Baseline + comparison** | Pro population z-scores, tennis-style heatmap, "me vs. Tyson" ghost overlay | Claude names my weak points from the table without being told |
| **5. Squats & other lifts** | Same pipeline, new movement catalog | Works by adding metrics, not by rewriting the pipeline |
| **6. Later** | On-phone live feedback, learned punch classifier from the labelled DB | — |

**Priorities:** person tracking & clip hygiene > parameter screening > 3D model choice > UI polish.

## 7. Open decisions
- **GPU:** this PC has an NVIDIA RTX 2000 Ada Laptop GPU (8 GB). That is enough for YOLO/RTMPose and for running SAM 3D Body / GVHMR offline (slower than real time, which is fine for analysis). Heavy batch ingestion could go to a cloud GPU later.
- **Where pro clips come from:** downloaded by you (personal use), stored locally, never redistributed.
- **First movements:** jab, cross, lead hook (they cover straight, rotational and the segmentation problem).

## Sources
- [OpenCap paper (Uhlrich et al.)](https://nmbl.stanford.edu/wp-content/uploads/OpenCapManuscript_higherRes.pdf), [OpenCap site](https://www.opencap.ai/), [independent validation, J. Biomech. 2024](https://www.sciencedirect.com/science/article/am/pii/S0021929024002781), [OpenCap in neurological gait](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11429388/)
- [SAM 3D Body (arXiv 2602.15989)](https://arxiv.org/abs/2602.15989), [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_SAM_3D_Body_Robust_Full-Body_Human_Mesh_Recovery_CVPR_2026_paper.pdf), [benchmarks via arXiv 2603.29101](https://arxiv.org/pdf/2603.29101)
- Tennis coach: [NextWork project](https://nextwork.ai/projects/697fc133-ec40-4e30-bbd9-aea46d0980b6), [SFitz911 implementation](https://github.com/SFitz911/nextwork-build-an-ai-tennis-coach)
- [Apple: Identifying 3D human body poses](https://developer.apple.com/documentation/vision/identifying-3d-human-body-poses-in-images), [Apple dev forum: LiDAR + 3D pose inconsistency](https://forums.developer.apple.com/forums/thread/744794), [iPhone body tracking accuracy study (arXiv 2311.09716)](https://arxiv.org/pdf/2311.09716)
- Boxing repos: [barteg/boxing-analyzer](https://github.com/barteg/boxing-analyzer), [ACM40960/Boxing](https://github.com/ACM40960/Boxing), [Jamil2009/boxvision](https://github.com/Jamil2009/boxvision), [orlandol23/ai-boxing-instructor](https://github.com/orlandol23/ai-boxing-instructor), [Rohanssutar/AI-Powered_Boxing_Technique_Analyzer](https://github.com/Rohanssutar/AI-Powered_Boxing_Technique_Analyzer)
