# New 3D fit, prototype (24 Dec 2026)

One solve over a whole shot with both fighters (Gauss-Newton, sparse in time, on the graphics card). It will be rebuilt cleanly in `core/`; this folder is the record of the experiment.

- `body.py` body model, `solve.py` solver, `assoc.py` which detection belongs to which limb, `init.py` start from SAM, `fit.py` the fit.
- Recommended settings are in `final.py`, they are not the defaults in the code.
- The scripts expect the data files next to them. Local copies (not in git): `out/bench/prototype/`; the rendered clips with known truth: `out/bench/`.

Mean error over the body, pelvis-relative, against rendered pictures with known truth (repeated and confirmed):

| | clip 1 | clip 2 |
|---|---|---|
| old pipeline | 11.6 cm | 15.0 cm |
| new fit | 6.4 cm | 8.6 cm |

Clip 1 is optimistic (its poses come from our own fit). The 4 degree tilt correction was derived from both clips. Only one camera and one pair of fighters tested so far.

Fit time for the 7 s Tyson clip: 2.3 to 2.5 s, 1.5 GB (without SAM, YOLO, tracking and camera).

Open problems:
- Position in the ring: 20 to 25 cm off, nearly all of it in depth, and worse than the slow fit (14 to 20 cm).
- Hard case Tyson f399-404: glove still 16 to 17 cm off, elbow bent 69 to 77 degrees although the arm is stretched. Only right with contact and stretched arm given by hand.
