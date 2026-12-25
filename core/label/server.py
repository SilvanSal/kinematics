"""The small local server behind the click tool.   python -m core.label   (opens http://127.0.0.1:8770)

Pictures are cut from the videos once, in the background, into out/label_frames; answers are saved after every click.
"""
import argparse
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from core.label.store import FRAMES, POINTS, ROOT, Store, check

LONG = {"Cache-Control": "public, max-age=604800"}


class Pictures:
    """main/<clip>/<frame>.jpg: the frame to click on, nearly lossless; strip/: the neighbours, only to look at."""
    QUALITY = dict(main=[cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444],
                   strip=[cv2.IMWRITE_JPEG_QUALITY, 78])

    def __init__(self, items):
        self.need = {}
        for i in items:
            one = self.need.setdefault(i["clip"], {})
            one.setdefault(i["frame"], set()).add("main")
            for f in i["strip"]:
                one.setdefault(f, set()).add("strip")
        self.left = 0

    @staticmethod
    def path(kind, clip, frame):
        return FRAMES / kind / clip / f"{frame}.jpg"

    def write(self, kind, clip, frame, im):
        path = self.path(kind, clip, frame)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{frame}.{threading.get_ident()}.tmp")
        tmp.write_bytes(cv2.imencode(".jpg", im, self.QUALITY[kind])[1].tobytes())
        try:
            tmp.replace(path)
        except PermissionError:                                   # another thread has just made the same picture
            tmp.unlink(missing_ok=True)
        self.left -= 1

    def prepare(self):
        todo = {c: {f: [k for k in kinds if not self.path(k, c, f).exists()] for f, kinds in one.items()} for c, one in self.need.items()}
        self.left = sum(len(k) for one in todo.values() for k in one.values())
        with ThreadPoolExecutor(4) as pool:
            for clip, one in todo.items():
                last = max((f for f, k in one.items() if k), default=-1)
                v, jobs = cv2.VideoCapture(str(ROOT / "out" / clip / "video.mp4")), []
                for f in range(last + 1):
                    if not v.grab():
                        break
                    if one.get(f):
                        im = v.retrieve()[1]
                        jobs += [pool.submit(self.write, k, clip, f, im) for k in one[f]]
                        if len(jobs) > 24:                          # do not fill the memory with pictures
                            jobs.pop(0).result()
                v.release()
        self.left = 0

    def get(self, kind, clip, frame):
        path = self.path(kind, clip, frame)
        if not path.exists():                                       # asked for before the background got there
            v = cv2.VideoCapture(str(ROOT / "out" / clip / "video.mp4"))
            start = max(0, frame - 1)
            v.set(cv2.CAP_PROP_POS_FRAMES, start)
            for _ in range(frame - start + 1):
                ok, im = v.read()
            v.release()
            if not ok:
                raise HTTPException(404, "no such frame")
            self.write(kind, clip, frame, im)
        return path


def make_app(folder=POINTS):
    app, store = FastAPI(title="Points"), Store(folder)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    pictures = app.state.pictures = Pictures(store.items)
    app.state.store = store

    def item(k):
        if not 0 <= k < len(store.items):
            raise HTTPException(404, "no such frame")
        return store.items[k]

    @app.get("/", response_class=HTMLResponse)
    def page():
        return HTMLResponse((Path(__file__).with_name("page.html")).read_text(encoding="utf8"), headers={"Cache-Control": "no-cache"})

    @app.get("/api/state")
    def state():
        rows = []
        for i in store.items:
            r = store.record(i)
            rows.append(dict(clip=i["clip"], frame=i["frame"], set=i["set"], status=r["status"] if r else "new", seconds=r["seconds"] if r else 0))
        clips = {c: dict(fight=v["fight"], fps=v["fps"], size=v["size"], fighters=[dict(name=f["name"], look=f["look"]) for f in v["fighters"]])
                 for c, v in store.clips.items()}
        return dict(items=rows, clips=clips, folder=str(store.folder), test_run=store.folder.resolve() != POINTS.resolve())

    @app.get("/api/item/{k}")
    def one(k: int):
        i = item(k)
        out = dict(view=i["view"], strip=i["strip"], record=store.record(i))
        if i["set"] == "train":                                     # a test frame never gets our own answer to see
            out["suggestion"] = i.get("suggestion")
        return out

    @app.post("/api/item/{k}")
    async def save(k: int, request: Request):
        i = item(k)
        try:
            record = check(i, await request.json(), store.clips[i["clip"]]["size"])
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            raise HTTPException(400, f"not saved: {e}")
        try:
            store.save(i, record)
        except ValueError as e:
            raise HTTPException(409, str(e))
        return dict(saved=record["saved"], rev=record["rev"])

    @app.get("/picture/{kind}/{clip}/{frame}.jpg")
    def picture(kind: str, clip: str, frame: int):
        if kind not in Pictures.QUALITY or kind not in pictures.need.get(clip, {}).get(frame, ()):
            raise HTTPException(404, "no such picture")
        return FileResponse(pictures.get(kind, clip, frame), media_type="image/jpeg", headers=LONG)

    return app


def main():
    import uvicorn
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(POINTS), help="another folder than data/points, e.g. to try things out")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    app = make_app(a.data)
    if not app.state.store.items:
        raise SystemExit(f"no frames chosen yet in {a.data}: see python -m core.label.choose --help")
    app.state.store.backup()
    threading.Thread(target=app.state.pictures.prepare, daemon=True).start()
    url = f"http://127.0.0.1:{a.port}"
    print(f"Points: {url}   answers go to {a.data}   (Ctrl+C stops the tool)", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
