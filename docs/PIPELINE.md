# How the pipeline works (plain-language overview)

From a video of a boxer to a moving 3D body with measured punches, footwork and body mechanics.
Technical details: [README](../README.md) · current state + next steps: [HANDOFF](../HANDOFF.md).

```
 video ─► 1 scenes & people ─► 2 3D body (SAM 3D Body → MHR) ─► 3 quality gate ─► 4 room & floor
       ─► 5 measurement (punches, body mechanics, footwork) ─► 6 database ─► 7 3D viewer
                    LLM (Claude): research · video selection · interpretation · naming unknown moves
```

## 1. Scenes and people
- The video is split wherever the camera cuts. Every shot gets a camera label from how the **background** moves:
  *static*, *near-static*, *pan-zoom* or *handheld*.
- A person detector (**YOLO11-pose**) finds everyone in every frame and follows each person over time (tracking),
  with a flat 2D skeleton of 17 points per person.
- You pick who to analyse (athlete, optionally the opponent) on a frame with numbered boxes.
- Stretches where the whole body is visible are marked; partial-body frames are flagged.

## 2. From flat video to a 3D body: SAM 3D Body + MHR
- **SAM 3D Body** (Meta, 2025/26) is a neural network trained on very many images of people. For each frame it
  looks at the cut-out of the person and fits a complete 3D human body to it.
- The body it fits is **MHR** (Momentum Human Rig): a realistic digital human with **127 joints** (incl. collarbones,
  a two-axis ankle, toes, spine segments, jaw, eyes) and a skin surface of **18,439 points**.
- Per frame SAM delivers: the body **shape** (identity), the **angles of every joint**, and **where the body is**
  relative to the camera. Because it fits a whole body, hidden or turned-away parts still get a plausible estimate.
- Speed on this laptop: ~0.3 s per frame (RTX 2000 Ada).
- The 38 **landmarks** (black dots: kneecap, toe tips, nipples, shoulder tops, shoulder blades, C7, chin…) are fixed
  points of that skin, so the analysis and the dummy always use the same anatomical points, for any body shape.

## 3. Quality gate (automatic)
Every frame is checked against what a human body can actually do:
- impossible anatomy (foot above the hips or head), left/right limbs swapped, joints teleporting for 1–3 frames,
  impossible speeds (fist > 16 m/s) or spins (> 1500 °/s), limbs changing length, feet sinking into the floor.
- Short glitches are **repaired** (all data of those frames is interpolated consistently); longer problems are
  **flagged** and everything measured during them is marked *untrusted*. The clip gets PASS / WARN / FAIL.

## 4. Room and floor
- **Static camera (e.g. your tripod):** the calibration engine works out the floor, camera height and tilt. Planted
  feet are **locked** to the floor (no sliding), which gives footprints and step lengths in metres. The lens comes from
  the iPhone file's metadata.
- **Moving camera (broadcasts, handheld):** the body is kept on the floor (ground contact), but there are no absolute
  distances through the room yet (camera stabilisation is a next step).

## 4b. One geometry chain: every quantity has exactly one owner

The fighters' 3D positions pass through these steps **in this order**; each step owns one thing, later steps do not
override it, and analysis and viewer see the same final geometry. Every step is measured (`ma/chaincheck.py`:
video match in pixels, foot slide, planted foot in the air, outside the ropes, body overlap) and logged.

| # | Step | Owns | Module |
|---|------|------|--------|
| 1 | Tracking + **re-joining** after occlusion (referee in front) | who is who, every frame | `track.stitch` |
| 2 | **SAM 3D Body** per frame | the detailed body (MHR pose, shape, head, hands) | `pose3d_sam` |
| 3 | **Hidden frames** interpolated (referee in front) | no wrong poses, no freezing | `occlusion` |
| 4 | **Optimiser** in 200-frame pieces (2D fit, light smoothing) | body pose over time | `refine.refine_chunked` |
| 5 | **Camera compensation** (pan, tilt, zoom from the background) | the camera | `camcomp` |
| 6 | **Ring fit** (canvas edges -> square; fighters' feet as 2nd witness); no canvas -> floor under the fighters | world frame | `ring.fit` / `ring.pseudo_ring` |
| 7 | **Placement**: one size factor per fighter about the camera (picture unchanged), ring size from known heights | distance to the camera, ring size | `ring.place` |
| 8 | **Feet on the canvas** (vertical, real rings only) | floor contact | `ring.ground_snap` |
| 9 | **Peak-preserving smoothing** (one adaptive cutoff per frame, fixed limb lengths) | jitter | `smoothing` |
| 10 | **Body volumes**: no-overlap fit only around overlaps, from the current state | no arm through a torso | `jointfit.fit_local` |
| 11 | **Quality gate**, then a short final no-overlap pass | repairs | `qa`, `jointfit.fit_local` |
| 12 | Knockdowns, hits, punches, footwork, analytics | numbers | `knockdown`, `impacts`, `events`, ... |
| 13 | Viewer export (mesh aligned to the final joints; skeleton projected onto the video for labelling) | display | `viewer_data` |

Switched OFF after measuring (flags at the top of `ma/cli.py`): whole-body foot lock, ropes shove, ring "fighters
inside" rule, whole-clip joint fit, GVHMR path, optimiser foot lock - each made the video match or the motion worse.

## 5. Measurement: plain code, no AI
- **Punches:** found by the fist moving away from the shoulder and back (timing from the stable 2D points),
  typed by fixed rules from the boxing library (1 jab, 2 cross, 3/4 hooks, 5/6 uppercuts, b = to the body),
  grouped into **combinations** by pauses.
- **Per punch:** fist speed (curve fit), time to extension and back, elbow extension, reach, **kinetic chain**
  (peak speeds chest → upper arm → forearm → fist and their order), chest/pelvis rotation, shoulder raise, chin
  protection, guard hand position. Every parameter has a **trust level** from the literature (e.g. Lahkar 2022).
- **Footwork:** stance (orthodox/southpaw), stance switches, steps forward/back/sideways, pivots. Measured relative
  to the feet, so it also works with moving cameras.
- Numbers that depend on time (speeds, durations) are only stored when the shot is confirmed as real time.

## 6. Database
Numbers, events (punches, footwork), combinations, quality reports and skeleton files are stored (SQLite).
**Videos are never stored**: only links/paths and derived data.

## 6b. Analysis (report)
Deterministic report per session, shown in the viewer's **Analysis** tab:
overview (volume, rate, punch mix, combinations) · **weaknesses** and **strengths** (rules from the boxing library,
with how often, a threshold, example punches to jump to, and a coaching cue) · technique per punch type ·
consistency & fatigue · balance & footwork · data quality. Comparison with pros needs the reference library;
coaching language will come from the LLM.

## 7. 3D viewer
- The fitted body becomes an animated 3D file: one smooth root motion, display smoothing (spline keyframes at 3×
  the video rate), shown in a boxing ring with a distance grid.
- **Display options (on/off):** body solid / x-ray / hidden · stick figure as 3D tubes with thickness slider, incl.
  shoulder girdle and head cross (by chain or left red / right green) · joint dots · skin landmarks · joint angles ·
  centre of mass + base of support · trails per body part (fists, elbows, shoulders, head, hips, knees, ankles, heels,
  toes) · footprints · grid.
- **Positioning:** feet are put on the floor and the stance foot is locked (footstep odometry). Remaining foot jitter
  comes from SAM's per-frame leg estimates; the per-clip optimisation (next step) will pin both feet.
- Timeline with punch numbers, footwork tokens and quality marks; side panel with stance, punches, combinations,
  footwork and the quality status.

## Where the LLM (Claude) is used
Only where judgement or language is needed; everything measurable is deterministic code:
1. **Research** when a sport is set up (moves, parameters, instructors, environment): `sport_packs/_recipe/`.
2. **Video selection** for the reference library.
3. **Interpretation:** turning numbers into coaching feedback; comparing with pros (profile / signature / weakness).
4. **Unknown moves:** events that match no rule are collected, similar ones grouped, Claude proposes a name from
   keyframes, you confirm once, and it becomes a new deterministic rule (planned).
