# Prototypes behind docs/PLAN_ASTRA.md (24 Dec 2026)
Experiment scripts as the research agents left them: not part of the pipeline, paths point to a temporary folder.
- `speed/fastmhr.py`: body model on only the mesh points needed (same result, much faster); `exp_*.py`: the timings
- `ring/solve.py`, `ptz.py`, `ba.py`: camera from hand-named rope corners, pan/tilt/zoom tracking, joint solve
- `sheets/`: contact sheets for a vision model, trigger tests
- `stats/`: simulations on sample size, error correction, labelling
