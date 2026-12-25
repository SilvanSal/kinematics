# New core

## Camera (`core/camera.py`)

    python -m core.camera <clip>                                        # writes out/<clip>/camera_v2.npz
    python -m core.camera <clip> --overlay x.jpg --frames 90,210,420    # draws ropes + canvas square to check by eye

Input: `out/<clip>/video.mp4`, `out/<clip>/cache_tracks.pkl` (people boxes, to ignore people) and
`core/anchors/<clip>.json` (rope corners named by hand in a few frames, rope colours and thickness, on-screen graphics,
canvas clues, and check points that are never used in the solve). One file = one shot; `shot` = first and last frame.

Ring coordinates: metres, x right, y up, z toward the camera, middle of the ring = 0, canvas top = 0.

| `camera_v2.npz` | shape | meaning |
|---|---|---|
| `valid` | N | False = unknown; then K, R, k, sd are NaN. N = all video frames |
| `K` | N,3,3 | focal and picture centre in pixels |
| `R` | N,3,3 | ring -> camera (camera: x right, y down, z forward) |
| `C` | 3 | camera position of the shot; its mean if the camera moves |
| `C_t`, `moving` | N,3 / - | only for a camera that moves: its position in every frame. Then use `C_t[f]` instead of `C` (using `C` is wrong by 19 px in the middle, up to 57 px, in the Fury-Joshua clip) |
| `k` | N | radial lens distortion |
| `sd_px`, `sd_cm` | N | error of the picture position of a ring point (1 sd), in pixels and in cm at mid-ring |
| `repeats` | N | frame whose picture is shown again here (= itself if new) |
| `rope_heights`, `rope_sag`, `half` | 4, 16, - | rope heights at the corners, sag in the middle, half the ring size |
| `canvas_sd` | - | error of the canvas height (m); the same for all frames |
| `scale_sd` | - | relative error of all lengths, from the known ring size `half` (clip file; 0.04 if nothing is known) |
| `mode_turn`, `mode_focal`, `mode_k`, `mode_C`, `mode_rope_heights`, `mode_rope_sag` | 2,N,3 / 2,N / 2,N / 2,3 / 2,4 / 2,16 | the two free directions: change for +1 sd (see below) |
| `span` | 4 | top to lowest rope: used, its sd, what the picture alone says, its sd (m) |

Projection of a ring point X (do not skip `k`: it moves points by up to ~20 px at the picture edge):

    p = R[f] @ (X - C);  q = K[f,0,0] * p[:2] / p[2];  uv = K[f,:2,2] + q * (1 + k[f] * |q|^2 / (width/2)^2)

With `C_t` in the file, C = `C_t[f]`. From Python: `cam = Camera(clip)`, `cam.project(f, X)`, `cam.rays(f, uv)`, `cam.valid[f]`;
`cam.C_t[f]` exists for every clip (a camera that stands still has the same position everywhere).

`sd_px` = 2 x the solver's own estimate plus 1.5 px. On ropes left out of the solve this fits the Tyson clip and the
vertical direction of the Ali clip. The HORIZONTAL error of the Ali clip is probably larger than `sd_px` says: only one
corner post side is ever visible there, and hand-named corners differ by 1-5 cm sideways (part of that is the naming).
`sd_px` does not contain `canvas_sd` and `scale_sd`; those are shared by the whole shot and matter most for feet.

**Free directions.** Focal, camera distance and rope spacing can change together (ring size : rope spacing) while the picture
stays the same. The first version stopped too early along it, so the Ali result depended on the start. Now the solver runs
until focal and position stand still; what the picture says about the rope distance (error from leaving out each eighth of
the shot) is combined with what is known (3 x 12 inches +- 4 cm, or `rope_span` in the clip file; ring size +- `scale_sd`).
The picture decides in Tyson (+-0.3 %) and hardly in Ali (+-9 %). The freedom that is left is two numbers for the
whole shot, each with mean 0 and sd 1: `a` (rope distance, focal follows) and `b` (camera farther away with longer focal).
`Camera.moved(a, b)` gives that camera. The new 3D fit should treat both as unknowns with that prior.

**Close camera that moves (`"mode": "corner"` in the clip file).** For shots from the apron that see one ring corner. Nothing
is named by hand: the four rope pairs that meet at the corner are found in single pictures (white bands -> lines -> fan),
graphics are what stands still, background points get a distance and are looked up again over the whole shot (people drop
out because they are not where a fixed thing would be), and position, turn and zoom are free in every picture, smooth in
time. Black spacers on the ropes give the ring side (corner to 1st + corner to 2nd spacer = one side), canvas marks the
canvas level. By hand per fight: `ring_side` in metres. By hand and optional: `second_view`, one picture of another camera
of the same ring, which makes the canvas level sharper (+-1 instead of +-3 cm). Free direction 0 is there the size of
everything (`a`), 1 the camera distance with its focal (`b`). Needs white ropes and a corner in view in at least one picture.
