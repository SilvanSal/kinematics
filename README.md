# Movement Analysis

AI video analysis of sports technique (starting with boxing): phone video → tracked 3D skeleton →
recognised actions (punch numbers 1–6) → combinations → parameters → comparison with pro references.

- **How the pipeline works (plain language): [docs/PIPELINE.md](docs/PIPELINE.md)**
- Concept & research: [RESEARCH.md](RESEARCH.md)
- UI & user journey: [docs/UI_DESIGN.md](docs/UI_DESIGN.md)
- How Claude sets up a new sport: [sport_packs/_recipe/SETUP_PIPELINE.md](sport_packs/_recipe/SETUP_PIPELINE.md)

## Run the app (YouTube link -> research -> 3D analysis)
```powershell
.venv\Scripts\python -m ma.app
```
Then open http://127.0.0.1:8765 in Chrome: paste a YouTube link + start/end, optionally fighter names, click
*Analyse*, pick athlete/opponent on the tracking image, wait, *Open 3D viewer*. Library tab: researched fighters by style.
Needs Node.js (YouTube extraction). Personal analysis only; segments are deleted after processing unless kept.

## Run (prototype CLI)
```powershell
.venv\Scripts\python -m ma.cli videos\my_clip.mp4 --time-base realtime          # writes out\my_clip\1_select_person.jpg
.venv\Scripts\python -m ma.cli videos\my_clip.mp4 --athlete 1 --opponent 2      # pick people by the numbers on that image
.venv\Scripts\python -m ma.export_viewer my_clip                                # out\my_clip\viewer.html (offline 3D replay)
```
Outputs per clip in `out/<clip>/`: person-selection image, overlay video, punch keyframes, skeleton files, standalone 3D viewer.
Results go to `data/movement.db` (no videos stored).

## Layout
```
ma/            pipeline: video (cuts), track (YOLO11-pose + ByteTrack), quality (full-body segments),
               pose3d (3D lift, MediaPipe placeholder), events (punches → tokens → combos), render, db, cli
sport_packs/   per-sport knowledge: actions + recognition rules, movement cards (intent/cues), scene (3D environment)
viewer/        three.js 3D viewer (dummy in the sport's environment)
research/      experiments (acceleration accuracy simulation)
```

## Run with the realistic body (SAM 3D Body + MHR)
```powershell
.venv\Scripts\python -m ma.cli videos\my_clip.mp4 --backend sam3d --time-base realtime [--height-m 1.80] [--calibrate auto]
.venv\Scripts\python -m ma.export_viewer my_clip                      # open out\my_clip\viewer.html in Chrome
.venv\Scripts\python -m ma.export_viewer my_clip --range 0:60 --lod 5   # small excerpt (in-app browser)
```
Needs: Hugging Face access to `facebook/sam-3d-body-dinov3` + `hf auth login`, `.venv-mhr` for the glb export (see HANDOFF.md).

## Status (prototype v0.1)
- Works: tracking, person selection, full-body segment detection, 2D-timed punch detection, jab/cross recognition on a
  side-view clip, combinations, overlay video, 3D viewer with boxing ring.
- SAM 3D Body backend: realistic MHR dummy (127 joints, striped skin, 38 anatomical landmarks, gloves) driven by video;
  per-punch kinetic-chain + shoulder/chin parameters with trust levels; footwork v1; calibration engine for static cameras.
- Not validated yet: needs a labelled set of my own full-body clips.
