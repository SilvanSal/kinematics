"""Moments where a person said what really happens (data/hard_frames/cases.json), against a finished out/<clip>/fit_v2.npz.
Only a test: the fit never reads that file.

    python -m core.tests.hard_cases [--fit other.npz]
"""
import argparse
import json

import numpy as np

from core.body import P, ROOT

VERDICT = ("ok", "hidden", "CONFLICT", "unclear")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--fit", help="another file than out/<clip>/fit_v2.npz")
    a = a.parse_args()
    for case in json.loads((ROOT / "data/hard_frames/cases.json").read_text(encoding="utf8"))["cases"]:
        z = np.load(a.fit or ROOT / "out" / case["clip"] / "fit_v2.npz")
        cam = np.load(ROOT / "out" / case["clip"] / "camera_v2.npz")
        i = 0 if case["role"] == "athlete" else 1
        joint = lambda n, f, who=i: z["joints"][who, f, P[n]]
        hand = {int(f): np.array(uv) for f, uv in case["right_glove_px"].items() if f != "_"}
        print(f"{case['clip']} frames {case['frames']}, right arm of fighter {i + 1}")
        errors, bends, hits, first, last = [], {}, {}, *case["frames"]
        for f in range(first, last + 1):
            S, E, W, H = (joint("r_" + n, f) for n in ("shoulder", "elbow", "wrist", "fist"))
            metre = cam["K"][f, 0, 0] / np.linalg.norm(H - cam["C"])                # pixels per metre at the glove
            head = np.mean([joint(n, f, 1 - i) for n in ("l_ear", "r_ear")], 0)
            u, v = S - E, W - E
            bend = 180 - np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
            bends[f], hits[f] = bend, 100 * np.linalg.norm(H - head)
            text = f"  f{f}: elbow bent {bend:3.0f} deg, elbow {100 * (E - H)[1]:+3.0f} cm above the glove, " \
                   f"glove to middle of the opponent's head {100 * np.linalg.norm(H - head):3.0f} cm, " \
                   f"check: glove {VERDICT[int(z['glove'][i, f, 0])]}"
            if "verdict" in z:
                text += f", elbow {VERDICT[int(z['verdict'][i, f, list(z['checked']).index('r_elbow')])]}"
            if f in hand:
                errors.append(100 * np.linalg.norm(z["joints_px"][i, f, P["r_fist"]] - hand[f]) / metre)
                text += f", glove {errors[-1]:.0f} cm beside the place read by eye (+-9 cm)"
            print(text)
        peak, passed = case["peak"], lambda ok: "PASSED" if ok else "FAILED"
        print(f"  glove in the picture: mean {np.mean(errors):.1f} cm, worst {max(errors):.1f} cm -> {passed(max(errors) < 15)}")
        print(f"  glove on the opponent's head at f{peak}: {hits[peak]:.0f} cm from its middle -> {passed(hits[peak] < 28)}")
        print(f"  arm extended at f{peak}: bent {bends[peak]:.0f} deg -> {passed(bends[peak] < 70)}")


if __name__ == "__main__":
    main()
