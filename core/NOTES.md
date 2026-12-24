# Notes on the new 3D fit

Run: `python -m core.fit <clip> [--sheet 396,397]` -> `out/<clip>/fit_v2.npz`, `check_v2/`. Order of work and files: `core/run.py`.

## Done
- `body.py`, `solve.py` exact (`core.tests.test_body_solve`), `fit.py` gradient and matrix (`core.tests.test_fit`).
- Whole shots fit in memory without windows (Tyson 415 pictures 4 s / 1.6 GB, Ali 897 pictures 11-22 s / 3.5 GB): no seams.
- Time between pictures is measured from the picture motion (`init.picture_times`); Tyson f394-414 repeats and drops pictures.
- `assoc.py`: one body in the picture belongs to one fighter. SAM gave 314 of Ali's 897 pictures the same man under both names
  (f209-245, f1038-1443: Ali is down, "Ali" was Frazier; after f1423 the names were exchanged). The missing one is "not seen".
- `synth.py`: rendered fights. `detect.py` + `train_detect.py`: detector trained on renders only -> `models/glove_net_2.pt`
  (git-ignored, must be kept; `glove_net.pt` is the older one without raised elbows and arm middles). `evidence.py`: follows arms through time, gives out the four gloves
  together (one glove, one hand), checks gloves, elbows, arm middles, knees, ankles and the whole arm.
- `run.py`: rough fit -> look -> follow -> fit -> check -> try other explanations (arms only) -> flags.
- Tests: `core.tests.bench` (body), `core.tests.gloves` (gloves + self-check), `core.tests.hard_cases` (Tyson f399-404).

## Found
- SAM's `global_rot` is Rz(e2) Ry(e1) Rx(e0), not "ZYX". `ma/refine.py`, `ma/jointfit.py`, the prototype and the fit that made
  the old rendered truth use the wrong order (up to 17 degrees).
- Old rendered clips 1, 2: soles 1.5 cm below the canvas, second foot 7 cm above, hands without gloves.
- SAM draws bodies too upright by 0.35 x camera pitch; corrected with `core/prior.npz`.
- First training pictures had only elbow positions SAM believes in; raised elbows (hooks, overhands) were missing -> added.
- Test clip B (Ali 1080-1150) was made from the "one man twice" stretch: void, removed.

- A visible point cannot lie behind the other man's skin (`evidence.Cover`, `fit.set_front`). Counted from the own shoulder, so
  that it stretches the arm and does not push whole fighters (that doubled the ring error).

## Numbers (rendered clips with known truth, cm; detector glove_net_2)
All five clips, BEFORE the "visible = in front" rule (`out/bench/state/gl_c.log`; G was still the old version there):
- glove beside the view, median: SAM 2.8 -> 0.6 free arms; 4.4 -> 2.9 overlapped arms (more than 12 cm off: 12 % -> 8 %)
- elbow, median: 1.9 -> 0.8 free; 2.2 -> 2.1 overlapped: NO real gain where arms overlap
- two hands put on one glove: SAM 14, new 0 of 1188 pairs
- wrong whole arms found by the check: 28 of 53 overlapped; false alarms on 94 of 462 right ones
- 3D body relative to the pelvis: A 4.5, C 5.6, D 4.8, E 4.0; in the ring: A 12.9, C 9.0, D 45.4, E 4.5
WITH the rule, only clip A tested: ring 12.9 -> 10.5, body 4.5 as before, wrong arms found 8 -> 12 of 16, but false alarms
17 -> 38 of 140 overlapped arms. C, D, E, G and Ali not run with it.
Old clips without detector (SAM + YOLO only): clip 1 6.9, clip 2 9.2; the prototype had 6.4 / 8.6. Goal NOT reached there.
`bench --full` (with detector) is written but never run.

## Hard case Tyson f399-404 (saved fit `out/yt_0vnOfawuQF4_5-13/fit_v2.npz`)
Glove in the picture 1.7-4.1 cm from the place read by eye: passed. FAILED: f402 elbow bent 113 deg, glove 57 cm from the middle
of the opponent's head, and the check calls the whole arm ok at f402 (f400, 401, 403, 404 are flagged).
Best explanation: shoulder and glove are only 15 cm apart in the picture, so the arm points almost at the camera. SAM and the
detector both take the opponent's face (brown, in shadow) for Tyson's elbow (1110,334); the fit then folds the arm. At f402
that elbow lies just beside the fitted head, so the "behind the other man" rule does not catch it there. The arm middles make
the same mistake, they come from the same network. Seen by eye, not proven.

## Still wrong (from the sheets in `check_v2/`)
- Tyson's right elbow f397-404; his gloves in f176, f190, f314, f384; opponent's left glove f176, f190, f314.
- Too many flags since the last rule: 27 % of all arm-pictures in Tyson (455 of 1660) are not "ok", also right ones (left arm f264).
- `check and repair` became slow: 81 -> 190 s for Tyson, because the skin is computed on the processor.
- Ali: ring depth; sizes -6 / -4 % (prior sd 1 %) mean something there is still wrong.

## Next three steps
1. Whose pixels are these? Learn the look of each fighter from the clip itself (pictures where they stand apart) and demand
   that upper arm and forearm lie on own pixels. In training: skin tones of both men alike, faces beside elbows.
2. Tune the "in front" rule on clip A only (tolerance against the real depth error between the fighters), then test on C, D, E, G.
3. HD clip Fury - Joshua: first the present system unchanged, result kept apart; f240-321 never used for tuning. Needs one
   camera position per frame (`init.View` has one C per shot).

## One full development round (measured on this machine; GPU jobs one at a time)
| step | command | time |
|---|---|---|
| draw pictures | `python -m core.train_detect draw --name N --minutes 8` | 8 min for ~1300 cut-outs; three sets 25 min |
| train | `python -m core.train_detect train --more --minutes 26` | 19 min for 4600 steps (0.07-0.25 s per step) |
| errors of SAM | `python -m core.train_detect prior --minutes 6` | 6 min |
| test clips | `python -m core.tests.make_clips <folder> [E G]` | ~1 min for E, G; ~5 min for all (estimate) |
| glove and arm test | `python -m core.tests.gloves A C D E G --maps <folder>` | ~3 min; with kept maps on the processor 16-60 s a clip |
| body test | `python -m core.tests.bench 1 2 --cpu --prior` | 40 s |
| Tyson | `python -m core.fit yt_0vnOfawuQF4_5-13` | looking 91 s, fit 22 s, check and repair 190 s, loading ~20 s |
| Ali | `python -m core.fit yt_isLkzN3d7rA` | looking 220 s, fit 27 s, check and repair 230 s (before the last rule) |
| hard case | `python -m core.tests.hard_cases` | 1 s |
Slowest parts to attack: skin of both bodies in `run.cover` (processor), three repair rounds that each refit the WHOLE clip,
looking (0.11 s per cut-out), drawing (0.25 s per cut-out), waiting for the GPU.
`train_detect.py` is the cleaned copy of the scripts really used (`out/bench/state/scripts`); it imports but was never run.

## Kept material
`out/bench/train` (15 GB): training sets, poses, empty rings. Sets tr1-tr4 have no raised elbows; tr1-tr5 contain "one man
twice" poses from Ali. `out/bench/state` (1.6 GB): networks, maps, fits, logs, scripts.

## Where settings come from
Weights and follow settings: tuned on the first versions of clips A and C (Tyson); the last rule on A. Prior: random renders. Nothing tuned on
clip 2, D, E, G, or on the hard case.
