"""FastAPI app: REST + MJPEG live view + WebSocket events, and the built React dashboard.

Run:  python -m backend.app                 (fine-tuned 2B, needs the GPU)
      python -m backend.app --model mock    (no GPU, UI development)
      python -m backend.app --model cascade (2B + 4B veto, both 4-bit; experimental)
Then open http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import settings
from backend.engine import Engine, EventBus, list_videos
from backend.store import AlertStore
from backend.verifier import make_verifier
from backend.whatsapp import WhatsAppDelivery

DIST = Path("dashboard/dist")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.alerts_dir.mkdir(parents=True, exist_ok=True)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    bus = EventBus()
    bus.bind(asyncio.get_running_loop())
    store = AlertStore(settings.db_path)
    whatsapp = WhatsAppDelivery(settings, store, bus)
    print(f"loading verifier: {settings.model} ...", flush=True)
    verifier = make_verifier(settings)
    print(f"verifier ready: {verifier.name}", flush=True)
    engine = Engine(settings, verifier, store, bus, whatsapp.alert_fields)
    state.update(bus=bus, store=store, engine=engine, whatsapp=whatsapp)
    whatsapp.start()
    try:
        yield
    finally:
        engine.close()
        whatsapp.stop()


app = FastAPI(title="Shoplifting review system", lifespan=lifespan)


class StartRequest(BaseModel):
    kind: str            # "file" | "webcam"
    path: str | None = None
    index: int = 0


class ReviewRequest(BaseModel):
    status: str          # "theft" | "false_alarm" | "pending"


class NoteRequest(BaseModel):
    note: str


class WhatsAppPatch(BaseModel):
    enabled: bool


class SettingsPatch(BaseModel):
    threshold: float | None = None
    cooldown_s: float | None = None
    require_person: bool | None = None


@app.get("/api/status")
def get_status():
    return {"status": state["engine"].status, "stats": state["store"].stats(),
            "settings": {"threshold": settings.threshold, "veto_min": settings.veto_min, "cooldown_s": settings.cooldown_s,
                         "window_s": settings.window_s, "stride_s": settings.stride_s,
                         "require_person": settings.require_person, "model": settings.model}}


@app.patch("/api/settings")
def patch_settings(p: SettingsPatch):
    if p.threshold is not None:
        settings.threshold = min(max(p.threshold, 0.01), 0.99)
    if p.cooldown_s is not None:
        settings.cooldown_s = max(0.0, p.cooldown_s)
    if p.require_person is not None:
        settings.require_person = p.require_person
    return get_status()


@app.get("/api/scores")
def scores():
    return list(state["engine"].scores)


@app.get("/api/whatsapp")
def whatsapp_status():
    return state["whatsapp"].status()


@app.patch("/api/whatsapp")
def set_whatsapp(p: WhatsAppPatch):
    """Switch delivery of review clips to WhatsApp on or off (kept across restarts)."""
    try:
        return state["whatsapp"].set_enabled(p.enabled)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/whatsapp/open")
def open_whatsapp():
    whatsapp = state["whatsapp"]
    if not whatsapp.recipient:
        raise HTTPException(409, "Configure a WhatsApp recipient and restart the backend.")
    if not whatsapp.enabled:
        raise HTTPException(409, "WhatsApp alerts are off. Turn them on first.")
    whatsapp.request_connection()
    return whatsapp.status()


@app.get("/api/videos")
def videos():
    return list_videos(settings)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "upload.mp4").name
    if Path(name).suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        raise HTTPException(400, "unsupported video type")
    dest = settings.uploads_dir / name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"path": str(dest).replace("\\", "/"), "name": name}


@app.post("/api/start")
def start(req: StartRequest):
    eng: Engine = state["engine"]
    if req.kind == "webcam":
        eng.start(req.index, f"webcam:{req.index}")
    elif req.kind == "file":
        allowed = {v["path"] for v in list_videos(settings)}
        if req.path not in allowed:
            raise HTTPException(404, "video not found in the configured folders")
        eng.start(req.path, Path(req.path).name)
    else:
        raise HTTPException(400, "kind must be 'file' or 'webcam'")
    return eng.status


@app.post("/api/stop")
def stop():
    state["engine"].stop()
    return state["engine"].status


@app.get("/api/alerts")
def alerts(limit: int = 1000):
    return state["store"].list(limit)


@app.get("/api/alerts.csv")
def alerts_csv():
    """Incident log for the store manager: every alert with its review outcome."""
    rows = state["store"].list(100000)
    cols = ["id", "created", "source", "video_time", "score", "veto_score", "status", "reviewed", "reason", "note", "clip"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["created_local" if c == "created" else "reviewed_local" if c == "reviewed" else c for c in cols])
    for r in rows:
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r[c])) if c in ("created", "reviewed") and r[c]
                    else r[c] for c in cols])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="alerts_{time.strftime("%Y%m%d_%H%M")}.csv"'})


@app.get("/api/demos")
def demos():
    have = {v["path"] for v in list_videos(settings)}
    return [{"label": label, "path": path, "expected": exp} for label, path, exp in settings.demo_videos if path in have]


@app.post("/api/alerts/{alert_id}/note")
def note(alert_id: int, req: NoteRequest):
    a = state["store"].update(alert_id, note=req.note.strip()[:1000] or None)
    if a is None:
        raise HTTPException(404, "no such alert")
    state["bus"].publish({"type": "alert_update", "alert": a})
    return a


@app.post("/api/alerts/{alert_id}/review")
def review(alert_id: int, req: ReviewRequest):
    if req.status not in ("theft", "false_alarm", "pending"):
        raise HTTPException(400, "status must be theft, false_alarm or pending")
    a = state["store"].update(alert_id, status=req.status, reviewed=time.time() if req.status != "pending" else None)
    if a is None:
        raise HTTPException(404, "no such alert")
    state["bus"].publish({"type": "alert_update", "alert": a})
    return a


@app.delete("/api/alerts")
def clear_alerts():
    state["store"].clear()
    state["bus"].publish({"type": "cleared"})
    return {"ok": True}


@app.get("/api/stream")
async def stream():
    """MJPEG live view with person, item, and review overlays."""

    async def frames():
        last = None
        while True:
            jpg = state["engine"].latest_jpeg()
            if jpg is not None and jpg is not last:
                last = jpg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.04)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    q = state["bus"].subscribe()
    try:
        await sock.send_json({"type": "status", "status": state["engine"].status})
        await sock.send_json({"type": "whatsapp", "whatsapp": state["whatsapp"].status()})
        while True:
            await sock.send_json(await q.get())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        state["bus"].unsubscribe(q)


app.mount("/media", StaticFiles(directory=str(settings.alerts_dir), check_dir=False), name="media")

if DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=str(DIST / "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        if path and f.is_file():
            return FileResponse(f)
        # never cache the page itself, so a rebuilt dashboard shows up without a hard refresh
        return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["mock", "2b", "cascade"], default=settings.model)
    ap.add_argument("--threshold", type=float, default=settings.threshold)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    settings.model, settings.threshold = a.model, a.threshold
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
