"""Generates scene.json (the 3D environment) for the boxing pack from researched dimensions.

The viewer only understands generic primitives (box, cylinder, tube), so every sport pack
can describe its environment the same way. Claude writes/adjusts this file during pack setup.
Run:  python sport_packs/boxing/build_scene.py
"""
import json
from pathlib import Path

# --- researched dimensions (to be confirmed/cited during the research step) ---
RING_INSIDE = 6.10            # m between ropes (20 ft; rules allow ~4.9-7.3 m)
ROPE_HEIGHTS = [0.41, 0.71, 1.02, 1.32]   # m above canvas (4 ropes)
POST_HEIGHT = 1.45
APRON = 0.60                  # canvas beyond the ropes
PLATFORM_DEPTH = 0.9          # platform below canvas level (canvas = y 0)
COLORS = {"canvas": "#f2f2f0", "apron": "#e6e6e3", "platform": "#1a1a1a", "rope": "#ffffff",
          "post": "#bfbfbf", "corner_red": "#c8102e", "corner_blue": "#1f4fbf", "corner_neutral": "#ffffff"}

h = RING_INSIDE / 2
out = h + APRON
prims = [
    {"type": "box", "name": "platform", "size": [2 * out, PLATFORM_DEPTH, 2 * out], "pos": [0, -PLATFORM_DEPTH / 2 - 0.01, 0],
     "color": COLORS["platform"]},
    {"type": "box", "name": "canvas", "size": [2 * out, 0.01, 2 * out], "pos": [0, -0.005, 0], "color": COLORS["canvas"],
     "receiveShadow": True},
]
corners = [(-h, -h, "corner_red"), (h, h, "corner_blue"), (h, -h, "corner_neutral"), (-h, h, "corner_neutral")]
for x, z, c in corners:
    prims.append({"type": "cylinder", "name": "post", "radius": 0.05, "height": POST_HEIGHT,
                  "pos": [x * 1.02, POST_HEIGHT / 2, z * 1.02], "color": COLORS["post"]})
    prims.append({"type": "box", "name": "corner_pad", "size": [0.16, ROPE_HEIGHTS[-1] - ROPE_HEIGHTS[0] + 0.2, 0.16],
                  "pos": [x, (ROPE_HEIGHTS[0] + ROPE_HEIGHTS[-1]) / 2, z], "color": COLORS[c]})
# subtle distance grid on the canvas: thin lines every 0.5 m, slightly stronger every 1 m (centred on the ring)
prims.append({"type": "grid", "name": "canvas_grid", "size": 2 * out, "step": 0.5, "major": 1.0, "y": 0.002,
              "color": "#d6d8db", "major_color": "#b9bcc1"})
for y in ROPE_HEIGHTS:
    pts = [[-h, y, -h], [h, y, -h], [h, y, h], [-h, y, h], [-h, y, -h]]
    for a, b in zip(pts, pts[1:]):
        prims.append({"type": "tube", "name": "rope", "from": a, "to": b, "radius": 0.022, "color": COLORS["rope"]})

scene = {"sport": "boxing", "name": "Standard boxing ring", "units": "m",
         "camera": {"target": [0, 1.0, 0], "position": [3.2, 2.0, 4.2]},
         "background": "#000000", "floor": {"color": "#000000", "size": 30},
         "primitives": prims,
         "sources": ["TODO: cite ring dimension rules found in the research step"]}
Path(__file__).with_name("scene.json").write_text(json.dumps(scene, indent=1), encoding="utf-8")
print(f"scene.json: {len(prims)} primitives")
