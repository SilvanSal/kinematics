# Working with semi-optimal sources (historic fight footage)

The pro library will mostly come from online videos of fights, often old: Marciano (1950s film), Ali (1960s–70s TV),
Tyson (1980s TV). The pipeline has to treat bad footage as the normal case.

## What old footage looks like
| Problem | Typical source | Effect |
|---|---|---|
| Low temporal rate | 16–24 fps film; 25/30 fps TV | a punch is 4–7 frames |
| **Interlacing** | analogue TV (50i / 60i) | two half-frames per frame, combing artefacts |
| Wrong playback speed | hand-cranked / undercranked film, frame-rate conversions | the time base is off (e.g. ×1.25) |
| Low resolution + compression | SD (≤ 576 lines), re-encoded uploads, upscales | blurry gloves, jittery keypoints |
| Motion blur | long shutter | fist "smear" at the fastest moment |
| Moving camera | pan / zoom / handheld ringside | no fixed reference |
| Cuts, slow-mo replays, graphics | broadcast editing | broken tracks, wrong time base |
| Occlusion | clinch, referee, ropes, crowd | identity swaps, missing limbs |
| Black & white | pre-1970 | colour cues (trunks, gloves) unusable for identity |

## Techniques
1. **Deinterlace to field rate ("bob").** Analogue TV is 50/60 *fields* per second: two moments in time per frame.
   Detecting interlacing and splitting the fields gives **50/60 samples per second** at half vertical resolution. That
   doubles the time resolution of all 1960s–90s TV footage for free.
2. **Time base per shot** (decided): suggested automatically, confirmed by user/Claude; broadcast replays matched to the
   live action give exact slow-mo factors. **Modern super-slow-mo replays (120–300 fps cameras) are high-fps sources** once
   the factor is known.
3. **Model fitting instead of frame differences** for speeds/accelerations: the simulation (research/accel_sim.py)
   recovered peak speed and acceleration from 30 fps with ±10–25 %; stored with error bars.
4. **The ring as calibration object.** For moving broadcast cameras the static-phone trick doesn't apply, but the ring is
   a known 3D object: corner posts, 4 ropes at known heights, square canvas (`sport_packs/boxing/scene.json`).
   Detecting posts/rope lines per frame → camera pose per frame (PnP / vanishing lines) → the fighters' positions on the
   canvas in metres, even with pan and zoom. The ring is the spatial context for historic footage.
5. **Strong priors where pixels are weak:** known height/reach of the fighter (fixed body model), fixed bone lengths over
   the clip, smooth motion, joint limits, feet on the canvas (per-clip optimisation, HANDOFF §4b). Low-quality frames
   then get filled in plausibly instead of jittering.
6. **Restoration only to help detection, never as measurement.** Video upscaling / deblurring (e.g. Real-ESRGAN-type
   models) can help the detectors find gloves and feet, but they invent detail. Measurements are always taken against
   the original frames. AI frame interpolation (RIFE etc.) is for display only: it invents in-between poses.
7. **Identity without colour:** fighter selection by click on the first frame, then track continuity + body shape
   (height, build) + which corner they come from; Claude confirms on keyframes after clinches.
8. **Quality score per event.** Every measurement stores: fps (after deinterlacing), resolution of the fighter in pixels,
   blur, occlusion, view angle, time-base certainty → an uncertainty. Baselines are **quality-weighted**; many clips of the
   same fighter average out noise.

## Tiers: what each kind of source is good for
| Tier | Sources | Trusted for |
|---|---|---|
| **A: precise** | my own iPhone (60–240 fps, static, calibrated), modern HD instructionals, known-factor super-slow-mo replays | joint angles, segment speeds, accelerations, kinetic-chain timing, fine shoulder/hip mechanics |
| **B: good** | modern HD fight broadcasts (25–60 fps) | punch types, combinations, footwork, positions at checkpoints (extension, guard), ranges, reaction latencies (±1 frame), approximate speeds |
| **C: historic** | 1950s–90s film/TV, SD, B&W | **style and tactics**: punch selection, combinations, rhythm, stance, footwork patterns, head movement, ring generalship, action→reaction patterns; coarse body positions. No absolute speeds, no fine joint angles |

**Consequence for the design:** the historic greats (Marciano, Ali, Tyson…) mainly contribute **patterns, style and tactics**
(e.g. Tyson's slip → hook-to-body sequences, Ali's distance management and stance switches), which the event/pattern layer
captures well even from 24 fps. Precise biomechanical reference values come from tier A/B sources. The analysis modes show
each number with its tier and uncertainty, and never compare my 240 fps acceleration against a 1960s film estimate as if
they were equally precise.
