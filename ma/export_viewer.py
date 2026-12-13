"""Build a self-contained viewer HTML (data + environment inlined) that opens without a server.
  python -m ma.export_viewer pexels_7187515 [--sport boxing]  ->  out/<clip>/viewer.html"""
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _bundle(html):
    """Replace the CDN module script with one offline bundle (three.js inlined) via esbuild."""
    m = re.search(r'<script type="module">(.*?)</script>', html, re.S)
    body = m.group(1)
    imports = "\n".join(l for l in body.splitlines() if l.startswith("import "))
    rest = "\n".join(l for l in body.splitlines() if not l.startswith("import "))
    entry = ROOT / "viewer" / "_entry.js"
    entry.write_text(imports.replace("three/addons/", "three/examples/jsm/") + "\n(async () => {\n" + rest + "\n})();\n",
                     encoding="utf-8")
    esb = ROOT / "viewer" / "node_modules" / ".bin" / "esbuild.cmd"
    js = subprocess.run([str(esb), str(entry), "--bundle", "--format=iife", "--minify"], capture_output=True,
                        text=True, check=True, cwd=ROOT / "viewer", encoding="utf-8").stdout
    entry.unlink()
    html = re.sub(r'<script type="importmap">.*?</script>', "", html, flags=re.S)
    return html.replace(m.group(0), "<script>" + js.replace("</script", "<\\/script") + "</script>")


def excerpt(clip, a, b, lod=3):
    """Cut frames [a, b) (indices into the athlete's frame list) into a new viewer clip '<clip>_<a>-<b>',
    re-exporting the rigged body for just that range (small enough for the in-app browser)."""
    import base64
    import pickle
    import numpy as np
    from . import viewer_data as VD
    d = json.loads((ROOT / "viewer" / "data" / f"{clip}.json").read_text(encoding="utf-8"))
    name = f"{clip}_{a}-{b}"
    for i, p in enumerate(d["people"]):
        fr = p["frames"][a:b]
        f0, f1 = fr[0], fr[-1]
        p["frames"], p["kp3d"] = fr, p["kp3d"][a:b]
        full_corr = p.get("root_corr")
        p["events"] = [e for e in p["events"] if f0 <= e["frame_start"] and e["frame_end"] <= f1]
        p["combos"] = [c for c in p["combos"] if f0 / d["fps"] <= c["t_start"] and c["t_end"] <= f1 / d["fps"]]
        if p.get("footwork"):
            p["footwork"] = [e for e in p["footwork"] if f0 <= e["frame_start"] <= f1]
        if p.get("contacts"):
            p["contacts"] = p["contacts"][a:b]
        if p.get("qa"):
            p["qa"] = dict(p["qa"], flagged=[f for f in p["qa"]["flagged"] if f0 <= f <= f1],
                           repaired=[f for f in p["qa"]["repaired"] if f0 <= f <= f1])
        if p.get("footprints"):
            p["footprints"] = [x for x in p["footprints"] if f0 <= x["frame0"] and x["frame1"] <= f1]
        if "glb_b64" in p:
            # cut the FINISHED animation of the full clip (identical motion, no recomputation)
            import sys
            import tempfile
            sys.path.insert(0, str(ROOT / "tools"))
            from glb_slice import slice_glb
            src = Path(tempfile.mktemp(suffix=".glb"))
            src.write_bytes(base64.b64decode(p["glb_b64"]))
            sub = ROOT / "out" / name / f"body_{p['role']}.glb"
            sub.parent.mkdir(parents=True, exist_ok=True)
            slice_glb(src, sub, a / d["fps"], (b - 1) / d["fps"])
            src.unlink()
            p["glb_b64"] = base64.b64encode(sub.read_bytes()).decode()
            p.pop("root_corr", None)
    lmf = ROOT / "models" / "mhr" / "landmarks_lod3.json"          # same mesh detail as the full clip
    if lmf.exists():
        d["landmark_vertices"] = {k: v["vertex"] for k, v in json.loads(lmf.read_text(encoding="utf-8")).items()}
    (ROOT / "viewer" / "data" / f"{name}.json").write_text(json.dumps(d), encoding="utf-8")
    return name


def build(clip, sport="boxing"):
    html = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")
    data = (ROOT / "viewer" / "data" / f"{clip}.json").read_text(encoding="utf-8")
    scene_p = ROOT / "sport_packs" / sport / "scene.json"
    scene = scene_p.read_text(encoding="utf-8") if scene_p.exists() else "null"
    lm = (ROOT / "sport_packs" / "_body" / "landmarks.json").read_text(encoding="utf-8")
    inline = (f"<script>window.__INLINE__ = {{clips: {{{json.dumps(clip)}: {data}}}, "
              f"scenes: {{{json.dumps(sport)}: {scene}}}, landmarks: {lm}}};</script>\n")
    html = html.replace('<script type="module">', inline + '<script type="module">', 1)
    html = _bundle(html)
    out = ROOT / "out" / clip / "viewer.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--sport", default="boxing")
    ap.add_argument("--range", default=None, help="frame range a:b for a short excerpt")
    ap.add_argument("--lod", type=int, default=3, help="body mesh detail for the excerpt (0 = finest, 6 = coarsest)")
    a = ap.parse_args()
    clip = a.clip
    if a.range:
        lo, hi = map(int, a.range.split(":"))
        clip = excerpt(clip, lo, hi, a.lod)
    print(build(clip, a.sport))
