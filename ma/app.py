"""Local web app: YouTube link + time range in -> research, download, person picking, full pipeline, 3D viewer out.

Start:   .venv\\Scripts\\python -m ma.app        then open  http://127.0.0.1:8765
Jobs persist in data/jobs.json; logs in out/<clip>/job.log. Downloaded segments are deleted after a successful run
(only link + times + derived data are kept); tick "keep video" to keep them.
Personal analysis only: downloading from YouTube is against its terms of service.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
JOBS = ROOT / "data" / "jobs.json"
PY = sys.executable
app = FastAPI(title="Movement Analysis")
_lock = threading.Lock()


def _load():
    return json.loads(JOBS.read_text(encoding="utf-8")) if JOBS.exists() else {}


def _save(jobs):
    JOBS.parent.mkdir(parents=True, exist_ok=True)
    JOBS.write_text(json.dumps(jobs, indent=1), encoding="utf-8")


def _update(jid, **kw):
    with _lock:
        jobs = _load()
        jobs[jid].update(kw)
        jobs[jid]["updated"] = time.time()
        _save(jobs)
        return jobs[jid]


def _log(jid, msg):
    job = _load()[jid]
    p = ROOT / "out" / job["clip"] / "job.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg.rstrip() + "\n")


def _tsec(s):
    """'1:23', '83', '1:02:03' -> seconds"""
    if s in (None, ""):
        return None
    parts = [float(x) for x in str(s).strip().split(":")]
    v = 0.0
    for p in parts:
        v = v * 60 + p
    return v


def _ffmpeg_dir():
    """yt-dlp only accepts an executable literally named ffmpeg(.exe): copy imageio's bundled build once."""
    import shutil
    import imageio_ffmpeg
    d = Path(sys.prefix) / "ffmpeg"
    exe = d / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not exe.exists():
        d.mkdir(exist_ok=True)
        shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), exe)
    # yt-dlp's partial-download check ignores ffmpeg_location and searches PATH
    if str(d) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    return str(d)


def _run(jid, args, stage):
    """Run the pipeline CLI, stream its output into the job log and a short progress line."""
    _update(jid, stage=stage)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")   # progress line by line, not at the end
    proc = subprocess.Popen([PY, "-m", "ma.cli", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env)
    tail = []                                   # last lines, so a crash shows its full traceback in the log
    for line in proc.stdout:
        tail = (tail + [line])[-40:]
        if any(k in line for k in ("[1/6]", "[2/6]", "[3/6]", "[4/6]", "[5/6]", "[6/6]", "refine it", "SAM 3D Body: frame",
                                   "refine piece", "refine done", "ring:", "local no-overlap", "chain check", "HIT ",
                                   "KNOCKDOWN", "hidden frames", "continued by track", "time base", "speed curve", "AI check", "leg IK",
                                   "body build", "LLM", "llm",
                                   "QA ", "calibration", "foot contact", "analytics", "fighter:", "select-only",
                                   "Error", "Traceback")):
            _log(jid, line)
            _update(jid, progress=line.strip()[:200])
    proc.wait()
    if proc.returncode:
        _log(jid, "---- last output ----\n" + "".join(tail))
        raise RuntimeError(f"pipeline failed in stage '{stage}' (see log)")


# ----------------------------------------------------------------------------------------------- job stages
def stage_prepare(jid):
    try:
        job = _load()[jid]
        ffdir = _ffmpeg_dir()          # before any yt-dlp call: it caches "ffmpeg not found" per process
        import yt_dlp
        from . import research as RS
        _update(jid, stage="metadata")
        with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "js_runtimes": {"node": {}}}) as ydl:
            info = ydl.extract_info(job["url"], download=False)
        meta = {k: info.get(k) for k in ("title", "uploader", "duration", "upload_date", "webpage_url")}
        _update(jid, meta=meta)
        _log(jid, f"video: {meta['title']} ({meta['duration']} s)")
        # ---- who is it: names given, or guessed from the title -> research (stats, trainers, style tags)
        _update(jid, stage="research")
        names = [job.get("athlete_name"), job.get("opponent_name")]
        guessed = RS.names_from_title(meta.get("title") or "")
        names = [n or (guessed[i] if i < len(guessed) else None) for i, n in enumerate(names)]
        fighters = {}
        for role, n in zip(("athlete", "opponent"), names):
            if n:
                try:
                    p = RS.profile(n)
                    if p:
                        fighters[role] = p
                        _log(jid, f"research {role}: {p['name']} | {p.get('division')} | {p.get('stance')} | "
                                  f"trainers {p.get('trainers')} | styles {list(p.get('styles', {}))[:4]}")
                except Exception as e:
                    _log(jid, f"research failed for {n}: {e}")
        _update(jid, fighters=fighters, names=names)
        # ---- download only the requested segment
        _update(jid, stage="download")
        vdir = ROOT / "videos"
        vdir.mkdir(exist_ok=True)
        out_tmpl = str(vdir / f"{job['clip']}.%(ext)s")
        opts = {"quiet": True, "js_runtimes": {"node": {}}, "outtmpl": out_tmpl, "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]/b",
                "merge_output_format": "mp4", "ffmpeg_location": ffdir,
                "force_keyframes_at_cuts": True}
        s0, s1 = _tsec(job.get("start")), _tsec(job.get("end"))
        if s0 is not None or s1 is not None:
            from yt_dlp.utils import download_range_func
            opts["download_ranges"] = download_range_func(None, [(s0 or 0, s1 or meta.get("duration") or 1e9)])
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([job["url"]])
        video = vdir / f"{job['clip']}.mp4"
        if not video.exists():
            raise RuntimeError("download produced no mp4")
        _log(jid, f"downloaded segment -> {video.name} ({video.stat().st_size / 1e6:.1f} MB)")
        _update(jid, video=str(video.relative_to(ROOT)))
        # ---- tracking + selection image, then wait for the user's click
        _run(jid, [str(video), "--select-only"], "tracking")
        sel = json.loads((ROOT / "out" / job["clip"] / "selection.json").read_text(encoding="utf-8"))
        _update(jid, stage="needs_selection", selection=sel, progress="pick the athlete (and opponent)")
    except Exception as e:
        _log(jid, traceback.format_exc())
        _update(jid, last_stage=(_load().get(jid) or {}).get("stage"), stage="error", error=str(e))


def stage_analyse(jid):
    try:
        job = _load()[jid]
        f = job.get("fighters", {})
        args = [job["video"], "--backend", "sam3d", "--athlete", str(job["athlete"]),
                "--time-base", job.get("time_base") or ("auto" if job.get("realtime", True) else "slowmo"),
                "--source", job["url"]]
        if (job.get("meta") or {}).get("title"):
            args += ["--title", job["meta"]["title"]]
        if job.get("opponent"):
            args += ["--opponent", str(job["opponent"])]
        if f.get("athlete"):
            args += ["--fighter", f["athlete"]["name"]]
        if f.get("opponent"):
            args += ["--opponent-fighter", f["opponent"]["name"]]
        if job.get("llm"):
            from . import llm as LLM
            args += ["--llm", job.get("llm_mode", "full"), "--llm-model", LLM.load_config().get("model", LLM.DEFAULT_MODEL)]
        _run(jid, args, "analysing")
        _update(jid, stage="exporting")
        subprocess.run([PY, "-m", "ma.features", job["clip"]], cwd=ROOT, capture_output=True)
        # the analysed section stays LOCAL next to the results (out/ is git-ignored), so the Labels tab can show the
        # real footage synced with the 3D; never uploaded. "keep video" also keeps the original in videos/.
        try:
            import shutil
            dst = ROOT / "out" / job["clip"] / "video.mp4"
            (shutil.copy2 if job.get("keep_video") else shutil.move)(str(ROOT / job["video"]), str(dst))
            _log(jid, "video section kept locally for labelling: out/<clip>/video.mp4 (git-ignored)")
        except OSError:
            pass
        _update(jid, stage="done", progress="ready", viewer=f"/viewer/index.html?clip={job['clip']}")
    except Exception as e:
        _log(jid, traceback.format_exc())
        _update(jid, last_stage=(_load().get(jid) or {}).get("stage"), stage="error", error=str(e))


# ----------------------------------------------------------------------------------------------- API
class NewJob(BaseModel):
    url: str
    start: str | None = None
    end: str | None = None
    athlete_name: str | None = None
    opponent_name: str | None = None
    realtime: bool = True
    keep_video: bool = False
    llm: bool = False                  # optional DeepSeek check (ma/llm.py)
    time_base: str = "auto"            # auto (detected from the movement speed) | realtime | slowmo


class Pick(BaseModel):
    athlete: int
    opponent: int | None = None


@app.post("/api/jobs")
def create_job(j: NewJob):
    vid = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{6,})", j.url)
    base = f"yt_{vid.group(1) if vid else uuid.uuid4().hex[:8]}"
    tag = f"_{int(_tsec(j.start) or 0)}-{int(_tsec(j.end) or 0)}" if (j.start or j.end) else ""
    jid = uuid.uuid4().hex[:10]
    with _lock:
        jobs = _load()
        jobs[jid] = dict(id=jid, clip=base + tag, created=time.time(), stage="queued", **j.model_dump())
        _save(jobs)
    threading.Thread(target=stage_prepare, args=(jid,), daemon=True).start()
    return jobs[jid]


@app.post("/api/jobs/{jid}/select")
def select(jid: str, p: Pick):
    job = _load().get(jid)
    if not job or job["stage"] != "needs_selection":
        raise HTTPException(400, "job is not waiting for a selection")
    _update(jid, athlete=p.athlete, opponent=p.opponent, stage="queued_analysis")
    threading.Thread(target=stage_analyse, args=(jid,), daemon=True).start()
    return _load()[jid]


@app.post("/api/jobs/{jid}/retry")
def retry(jid: str):
    """Re-run a failed job from where it can: analysis if the people were picked (SAM output is cached), else prepare."""
    job = _load().get(jid)
    if not job or job["stage"] != "error":
        raise HTTPException(400, "only failed jobs can be retried")
    target = stage_analyse if job.get("athlete") is not None and job.get("video") else stage_prepare
    _update(jid, stage="queued_analysis" if target is stage_analyse else "queued", error=None)
    threading.Thread(target=target, args=(jid,), daemon=True).start()
    return _load()[jid]


@app.get("/api/jobs")
def list_jobs():
    return sorted(_load().values(), key=lambda j: -j["created"])


@app.delete("/api/jobs/{jid}")
def remove_job(jid: str):
    """Remove a job from the list. Nothing is deleted: the job record goes to archive/jobs_removed.json and its
    results stay in out/ and viewer/data/."""
    jobs = _load()
    if jid not in jobs:
        raise HTTPException(404, "no such job")
    arch = ROOT / "archive" / "jobs_removed.json"
    arch.parent.mkdir(exist_ok=True)
    old = json.loads(arch.read_text(encoding="utf-8")) if arch.exists() else {}
    old[jid] = jobs.pop(jid)
    arch.write_text(json.dumps(old, indent=1), encoding="utf-8")
    _save(jobs)
    return {"ok": True}


@app.get("/api/jobs/{jid}/log")
def job_log(jid: str):
    job = _load().get(jid)
    if not job:
        raise HTTPException(404)
    p = ROOT / "out" / job["clip"] / "job.log"
    return JSONResponse({"log": p.read_text(encoding="utf-8")[-6000:] if p.exists() else ""})


class Labels(BaseModel):
    labels: list[dict]


@app.get("/api/labels/{clip}")
def get_labels(clip: str):
    p = ROOT / "data" / "labels" / f"{clip}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"clip": clip, "labels": []}


class FeetIn(BaseModel):
    fps: float
    n: int
    feet: dict                          # {role: {"l": [[start, end, state], ...], "r": [...]}}  state 1 = down, 2 = up


@app.get("/api/labels/{clip}/feet")
def get_feet(clip: str):
    """Foot contacts the user recorded while the video played (ground truth for ma/bench.py)."""
    p = ROOT / "data" / "labels" / f"{clip}.feet.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"clip": clip, "feet": {}}


@app.post("/api/labels/{clip}/feet")
def save_feet(clip: str, body: FeetIn):
    if not re.fullmatch(r"[\w.-]+", clip):
        raise HTTPException(400, "bad clip name")
    p = ROOT / "data" / "labels" / f"{clip}.feet.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"clip": clip, "fps": body.fps, "n": body.n, "feet": body.feet, "saved": time.time()},
                            indent=1), encoding="utf-8")
    return {"ok": True}


@app.get("/api/labels/{clip}/suggestions")
def get_suggestions(clip: str):
    """Punch suggestions of the optional LLM check (the user confirms them in the Labels tab)."""
    p = ROOT / "data" / "labels" / f"{clip}.llm.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"clip": clip, "labels": []}


# ---- optional LLM step (DeepSeek): key + model are stored locally in data/llm_config.json (git-ignored)
class LlmConfig(BaseModel):
    api_key: str | None = None
    model: str | None = None
    max_images: int | None = None


@app.get("/api/llm")
def llm_config():
    from . import llm as LLM
    cfg = LLM.load_config()
    key = cfg.get("api_key") or ""
    return {"model": cfg.get("model", LLM.DEFAULT_MODEL), "has_key": bool(key), "max_images": int(cfg.get("max_images", 40)),
            "key_hint": (key[:3] + "…" + key[-4:]) if len(key) > 8 else "",
            "models": [{"id": k, **v} for k, v in LLM.MODELS.items()]}


class TimebaseIn(BaseModel):
    factor: float


@app.post("/api/timebase/{clip}")
def set_timebase(clip: str, c: TimebaseIn):
    """Slow-motion factor chosen by the user in the viewer; used by the next analysis of this clip."""
    from . import timebase as TB
    if not re.fullmatch(r"[\w.\-]+", clip) or not (1.0 <= c.factor <= 20.0):
        raise HTTPException(400, "bad clip or factor (1-20)")
    TB.set_override(clip, c.factor)
    return {"clip": clip, "factor": round(c.factor, 3)}


@app.post("/api/llm")
def set_llm_config(c: LlmConfig):
    from . import llm as LLM
    if c.model and c.model not in LLM.MODELS:
        raise HTTPException(400, "unknown model")
    LLM.save_config(api_key=(c.api_key or None), model=c.model,
                    max_images=max(8, min(120, c.max_images)) if c.max_images else None)
    return llm_config()


@app.post("/api/jobs/{jid}/llm")
def llm_check(jid: str):
    """Run the optional DeepSeek check on a finished analysis (re-uses everything that is cached)."""
    job = _load().get(jid)
    if not job or job["stage"] not in ("done", "error"):
        raise HTTPException(400, "the analysis must be finished first")
    video = ROOT / job["video"]
    keep = ROOT / "out" / job["clip"] / "video.mp4"
    if not video.exists() and keep.exists():          # the section was moved next to the results after the run
        import shutil
        video.parent.mkdir(exist_ok=True)
        shutil.copy2(keep, video)
    _update(jid, llm=True, stage="queued_analysis", error=None)
    threading.Thread(target=stage_analyse, args=(jid,), daemon=True).start()
    return _load()[jid]


@app.post("/api/labels/{clip}")
def save_labels(clip: str, body: Labels):
    if not re.fullmatch(r"[\w.-]+", clip):
        raise HTTPException(400, "bad clip name")
    p = ROOT / "data" / "labels" / f"{clip}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"clip": clip, "labels": body.labels, "saved": time.time()}, indent=1), encoding="utf-8")
    return {"ok": True, "n": len(body.labels)}


@app.get("/api/fighters")
def fighters():
    p = ROOT / "data" / "research.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "app" / "index.html").read_text(encoding="utf-8")


@app.middleware("http")
async def _no_cache(request, call_next):
    """The viewer and app pages change often during development: never serve them from the browser cache."""
    resp = await call_next(request)
    if request.url.path.startswith(("/viewer", "/out")) or request.url.path == "/":
        resp.headers["Cache-Control"] = "no-cache"
    return resp


app.mount("/viewer", StaticFiles(directory=ROOT / "viewer"), name="viewer")
app.mount("/sport_packs", StaticFiles(directory=ROOT / "sport_packs"), name="sport_packs")
app.mount("/out", StaticFiles(directory=ROOT / "out"), name="out")


def main():
    import uvicorn
    _ffmpeg_dir()
    # resume jobs that were interrupted mid-analysis are left as they are (visible in the list)
    import os
    # MA_HOST=0.0.0.0 on a cloud machine (cloud/run_app.sh); the laptop default stays local-only
    uvicorn.run(app, host=os.environ.get("MA_HOST", "127.0.0.1"), port=int(os.environ.get("MA_PORT", 8765)), log_level="warning")


if __name__ == "__main__":
    main()
