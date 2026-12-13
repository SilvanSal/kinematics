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
    a = ap.parse_args()
    print(build(a.clip, a.sport))
