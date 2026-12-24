# Prototypes behind docs/PLAN_ASTRA.md (24 Dec 2026)
Experiment scripts as the research agents left them: not part of the pipeline, paths point to a temporary folder.
- `speed/fastmhr.py`: body model on only the mesh points needed (same result, much faster); `exp_*.py`: the timings
- `ring/solve.py`, `ptz.py`, `ba.py`: camera from hand-named rope corners, pan/tilt/zoom tracking, joint solve
- `sheets/`: contact sheets for a vision model, trigger tests
- `stats/`: simulations on sample size, error correction, labelling
- `precision/fit.py`: joint fit of both fighters over a whole shot with the true camera (prototype of the new core); `synth*.py`,
  `an_syn*.py`: rendered fight frames with exactly known bodies = test bench in cm; `lens.py`: effect of the true lens on SAM
- `physics/`: floating / balance / depth-jitter checks (use `phys2.py` and `depth.py`, not the "refined" lines of `phys.py`)

Result on the rendered frames not used for tuning (mean body error relative to the pelvis): SAM + refine as today 15.0 cm, SAM with
the true lens 11.9, joint fit 9.3, joint fit with near-perfect 2D points 7.5. Not real people yet.
