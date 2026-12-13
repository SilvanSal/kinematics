# Ring localisation and camera motion: automatic procedure

Goal: every fighter in ONE 3D frame that is the real ring (centre 0, far side -z, camera side +z, canvas 7.3 m).
Runs automatically in `ma/cli.py` for moving cameras. No LLM needed for the steps below; an LLM (vision model)
is only a fallback for the checks marked **[LLM fallback]**.

## Steps, in this order

1. **Shots** (`video.detect_shots`): hard cuts split the clip; every step below runs per shot (a replay or a
   close-up is a different camera).
2. **Camera motion** (`contact.background_transforms`, all tracked people masked): per frame a 2D similarity
   (pan, tilt, zoom) of the background. Accumulated over the shot -> zoom factor and rotation per frame
   (`camcomp.camera_poses`). Zoom matters most: SAM assumes one lens, so a 2x zoom-in looks like everybody walking
   halfway toward the camera (measured: SAM depth followed the zoom with correlation 1.00).
3. **Undo the camera** (`camcomp.compensate`): SAM depth x zoom, rotate into the reference camera of the shot.
   Same correction for every person -> their distance is what the camera saw.
4. **Canvas colour** (`ring.canvas_colour`): the colour right under the fighters' feet (any venue/canvas colour).
   **[LLM fallback]** if fewer than 20 samples: ask a vision model for the canvas colour in one wide frame.
5. **Canvas edges** (`ring.collect_edges`): canvas mask per sampled frame, its upper boundary outside the people's
   boxes = far edge and side edges near the corners.
6. **Ring fit** (`ring.fit`): edge pixels are cast onto the floor with the camera model; far edge + left/right side
   edges are fitted to the 7.3 m square, each edge weighted equally. Solves floor tilt, camera height, lens and ring
   pose. Two side edges fix the scale; with one or none the fighters' feet keep the scale.
   **[LLM fallback]** if no side edge is found or the edge error is > 20 cm: ask a vision model to mark the ring
   corners (posts) it sees in 2-3 wide frames, then fit to those points instead.
7. **Placement** (`ring.place`): each fighter is moved along the camera ray of his lowest foot until it touches the
   canvas (keeps his 2D projection). Median-filtered, smoothed.
8. **Check**: reproject the ring square and the fighters' feet into frames (`research` script `reproj.py` pattern);
   canvas edge error and feet-on-canvas are logged.

## Known limits (2026-12-13)

- Standing-foot slide is still high on broadcast footage (median 0.7-1.3 m/s on the Tyson clip): the per-frame
  pose estimator gives no temporal foot-contact model. Established fix: a world-grounded video method with
  contact-aware trajectories (GVHMR / WHAM / TRAM) for the root trajectory and foot contacts, SAM 3D Body for the
  detailed pose. See HANDOFF.
- Static cameras use `calibration.py` (no ring registration yet).
