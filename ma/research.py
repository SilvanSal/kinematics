"""Fighter research + categorisation (who is it, where does the person belong in the knowledge tree).

From Wikipedia (cited): bio stats (height, reach, stance, division, nationality, born), trainers (infobox + text),
lineage (trainers' trainers, 2 levels), and STYLE tags with the sentences that support them. Deterministic now;
an LLM pass (Claude) can refine the categorisation later from the same sources.

  python -m ma.research "Mike Tyson"
"""
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from .fighters import UA, _clean, _field, _infobox, _wikitext, lookup as stats_lookup, wiki_get

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "research.json"
STYLE_TERMS = {
    "peek-a-boo": [r"peek[- ]a[- ]boo"],
    "philly shell / shoulder roll": [r"philly shell", r"shoulder roll", r"crab style"],
    "out-boxer": [r"out-?boxer", r"outside fighter", r"boxer[- ]puncher"],
    "swarmer / pressure fighter": [r"swarmer", r"pressure fighter", r"in-?fighter", r"inside fighter"],
    "slugger / power puncher": [r"slugger", r"brawler", r"knockout power", r"power puncher"],
    "counter-puncher": [r"counter[- ]?punch"],
    "switch-hitter": [r"switch[- ]hitter", r"switch(es|ing)? stances?"],
    "jab-heavy": [r"jab\b.{0,40}(famous|renowned|known|best|great)", r"(famous|renowned|known).{0,40}\bjab"],
    "footwork / movement": [r"footwork", r"hand speed and footwork", r"float like a butterfly"],
    "head movement / defence": [r"head movement", r"defensive (skill|genius|wizard)", r"elusive"],
}


def _extract(title):
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
                                "format": "json", "redirects": 1, "formatversion": 2})
    d = wiki_get(f"https://en.wikipedia.org/w/api.php?{q}")
    pages = d.get("query", {}).get("pages", [])
    return pages[0].get("extract", "") if pages else ""


def search(name):
    """Best Wikipedia title for a (boxer) name."""
    q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": f"{name} boxer", "format": "json",
                                "srlimit": 3, "formatversion": 2})
    hits = wiki_get(f"https://en.wikipedia.org/w/api.php?{q}").get("query", {}).get("search", [])
    return hits[0]["title"] if hits else None


def _links(val):
    return [m.split("|")[0].strip() for m in re.findall(r"\[\[([^\]]+)\]\]", val or "")]


def _strip_markup(v):
    v = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", v or "")
    return re.sub(r"\{\{[^}]*\}\}", "", v).strip() or None


def _trainers(box, text, use_text=True):
    out = []
    for f in ("trainer", "trainers", "coach"):
        v = _field(box, f)
        if v:
            out += _links(v) or [x.strip() for x in re.split(r"<br\s*/?>|,|\n", re.sub(r"\{\{[^}]*\}\}", "", v)) if x.strip()]
    if use_text:
        for m in re.finditer(r"(?:trained by|under (?:the tutelage of|trainer)|trainers?)\s+([A-Z][a-z]+(?: [A-Z][a-zA-Z']+){1,2})", text):
            out.append(m.group(1))
    seen, res = set(), []
    for x in out:
        x = re.sub(r"\s+", " ", x.split(". ")[0]).strip(" .,;")
        if x and x.lower() not in seen and len(x) < 40:
            seen.add(x.lower())
            res.append(x)
    return res[:8]


def _styles(text):
    sents = re.split(r"(?<=[.!?])\s+", text)
    tags = {}
    for tag, pats in STYLE_TERMS.items():
        ev = [s.strip() for s in sents if any(re.search(p, s, re.I) for p in pats)]
        if ev:
            tags[tag] = {"mentions": len(ev), "evidence": [e[:220] for e in ev[:3]]}
    return dict(sorted(tags.items(), key=lambda kv: -kv[1]["mentions"]))


def profile(name, depth=2, use_cache=True, text_trainers=True):
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    key = name.strip().lower()
    if use_cache and key in cache:
        return cache[key]
    title = name
    text_w, t = _wikitext(name)
    if not text_w:
        title = search(name)
        if not title:
            return None
        text_w, t = _wikitext(title)
    title = t or title
    box = _infobox(text_w)
    text = _extract(title)
    stats = stats_lookup(title) or {}
    res = dict(name=title, discipline="boxing",
               height_m=stats.get("height_m"), reach_m=stats.get("reach_m"), stance=stats.get("stance"),
               nickname=stats.get("nickname"),
               division=_strip_markup(_clean(_field(box, "weight") or _field(box, "division") or "")),
               nationality=_strip_markup(_clean(_field(box, "nationality") or "")),
               born=re.sub(r"\{\{[^|]*\|", "", _clean(_field(box, "birth_date") or ""))[:40] or None,
               record=None, trainers=_trainers(box, text, use_text=text_trainers), styles=_styles(text),
               source=stats.get("source") or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}")
    for f in ("wins", "losses", "draws", "KO"):
        v = _clean(_field(box, f) or "")
        if v:
            res.setdefault("record_parts", {})[f] = v
    # lineage: who trained the trainers (2 levels)
    if depth > 1:
        res["lineage"] = []
        for tr in res["trainers"][:4]:
            try:
                tp = profile(tr, depth=depth - 1, text_trainers=False)   # lineage: infobox only (direction is reliable)
            except Exception:
                tp = None
            res["lineage"].append({"trainer": tr, "their_trainers": (tp or {}).get("trainers", []),
                                   "source": (tp or {}).get("source")})
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    cache[key] = res
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return res


def names_from_title(title):
    """'Mike Tyson vs Lennox Lewis - Highlights' -> ['Mike Tyson', 'Lennox Lewis'] (best effort)."""
    t = re.sub(r"[\(\[].*?[\)\]]", " ", title)
    parts = re.split(r"\s+(?:vs\.?|v\.?|versus|-vs-)\s+", t, flags=re.I)
    if len(parts) >= 2:
        a = re.split(r"[|:\-–]", parts[0])[-1].strip()
        b = re.split(r"[|:\-–,]", parts[1])[0].strip()
        return [x for x in (a, b) if 2 < len(x) < 40]
    return []


if __name__ == "__main__":
    for n in sys.argv[1:]:
        p = profile(n, use_cache=False)
        print(json.dumps({k: p[k] for k in ("name", "height_m", "reach_m", "stance", "division", "nationality",
                                            "trainers", "lineage")}, indent=1, ensure_ascii=False))
        print("styles:", {k: v["mentions"] for k, v in p["styles"].items()})
