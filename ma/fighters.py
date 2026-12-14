"""Fighter stats lookup: height + reach (+ stance, nickname) for known fighters from Wikipedia infoboxes.

Used to fix the real-world scale of the 3D body (SAM's monocular scale is a guess) and to sanity-check arm span
(reach ~ arm span). Every value keeps its source URL. Cached in data/fighters.json.

  python -m ma.fighters "Mike Tyson" "Lennox Lewis"
"""
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parent.parent / "data" / "fighters.json"
UA = {"User-Agent": "movement-analysis-research/0.1 (personal sports analysis)"}


_last = [0.0]


def wiki_get(url, tries=5):
    """GET with polite pacing (>= 1 s between calls) and exponential backoff on 429/5xx."""
    import time
    import urllib.error
    for k in range(tries):
        wait = 1.0 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and k < tries - 1:
                time.sleep(2 ** (k + 1))
                continue
            raise


def _wikitext(title):
    q = urllib.parse.urlencode({"action": "parse", "page": title, "prop": "wikitext", "format": "json",
                                "redirects": 1, "formatversion": 2})
    d = wiki_get(f"https://en.wikipedia.org/w/api.php?{q}")
    if "error" in d:
        return None, None
    return d["parse"]["wikitext"], d["parse"]["title"]


def _infobox(text):
    """The {{Infobox ...}} block only (brace matching), so fields from tables further down are not picked up."""
    i = text.find("{{Infobox")
    if i < 0:
        return text
    depth, j = 0, i
    while j < len(text) - 1:
        if text[j:j + 2] == "{{":
            depth += 1
            j += 2
            continue
        if text[j:j + 2] == "}}":
            depth -= 1
            j += 2
            if depth == 0:
                return text[i:j]
            continue
        j += 1
    return text[i:]


def _clean(v):
    v = re.sub(r"<ref[^>]*/>", "", v)
    v = re.sub(r"<ref[^>]*>.*?</ref>", "", v, flags=re.S)
    v = re.sub(r"<ref[^>]*>.*", "", v)                       # unterminated ref on the same line
    v = re.split(r"\{\{\s*(?:efn|refn|notetag|sfn)\b", v, flags=re.I)[0]   # footnotes ("sources vary ...")
    return v.strip()


def _field(text, name):
    m = re.search(r"^\s*\|\s*" + name + r"\s*=\s*(.*)$", text, re.M)
    return _clean(m.group(1)) if m else None


def _to_m(val):
    """Parse wikitext height/reach to metres: {{height|ft=5|in=10}}, {{convert|71|in|cm}}, 178 cm, 5 ft 10 in, 71 in."""
    if not val:
        return None
    v = val.replace("&nbsp;", " ")
    # fractions: "11+1/2", "11 1/2", "11½" -> 11.5 (Frazier: "5 ft 11+1/2 in" was read as "2 in")
    v = v.replace("½", ".5").replace("¼", ".25").replace("¾", ".75")
    v = re.sub(r"(\d+)\s*[+ ]\s*(\d+)\s*/\s*(\d+)", lambda m: str(int(m.group(1)) + int(m.group(2)) / int(m.group(3))), v)
    v = re.sub(r"(\d+)\.5\.5", r"\1.5", v)
    m = re.search(r"\{\{\s*height\s*\|([^}]*)\}\}", v, re.I)
    if m:
        p = dict(re.findall(r"(\w+)\s*=\s*([\d.]+)", m.group(1)))
        if "m" in p:
            return float(p["m"])
        if "cm" in p:
            return float(p["cm"]) / 100
        return (float(p.get("ft", 0)) * 12 + float(p.get("in", 0))) * 0.0254 or None
    m = re.search(r"\{\{\s*convert\s*\|\s*([\d.]+)\s*\|\s*(in|cm|m|ft)\b(?:\s*\|\s*([\d.]+)\s*\|\s*in)?", v, re.I)
    if m:
        x, unit = float(m.group(1)), m.group(2).lower()
        if unit == "ft":
            return (x * 12 + float(m.group(3) or 0)) * 0.0254
        return {"in": x * 0.0254, "cm": x / 100, "m": x}[unit]
    m = re.search(r"([\d.]+)\s*m\b", v)
    if m and float(m.group(1)) < 3:
        return float(m.group(1))
    m = re.search(r"([\d.]+)\s*cm", v)
    if m:
        return float(m.group(1)) / 100
    m = re.search(r"(\d+)\s*ft\s*(\d+(?:\.\d+)?)?\s*(?:in)?", v)
    if m:
        return (int(m.group(1)) * 12 + float(m.group(2) or 0)) * 0.0254
    m = re.search(r"([\d.]+)\s*in", v)
    if m:
        return float(m.group(1)) * 0.0254
    return None


def lookup(name, use_cache=True):
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    key = name.strip().lower()
    if use_cache and key in cache:
        return cache[key]
    text, title = _wikitext(name)
    if not text:
        return None
    box = _infobox(text)
    st = _field(box, "stance") or ""
    nick = _field(box, "nickname") or ""
    nick = re.sub(r"\{\{\s*plainlist\s*\|?|\}\}|\*", " ", nick, flags=re.I).strip() or None
    res = dict(name=title, height_m=_to_m(_field(box, "height")), reach_m=_to_m(_field(box, "reach")),
               stance=("southpaw" if "southpaw" in st.lower() else "orthodox" if "orthodox" in st.lower() else None),
               nickname=nick,
               source=f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}")
    for k in ("height_m", "reach_m"):
        if res[k]:
            res[k] = round(res[k], 3)
    if res["height_m"] and res["reach_m"]:
        res["ape_index"] = round(res["reach_m"] / res["height_m"], 3)      # reach / height
    cache[key] = res
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(lookup(n, use_cache=False))
