"""Live engine: read a video file or webcam, window it, score windows, raise and store alerts.

Threads
  reader   : decodes frames (files are paced to real time), keeps a ~7 s ring buffer, draws person boxes
             and the live overlay, and every `stride_s` queues the last `window_s` as one window.
  verifier : scores queued windows (oldest dropped if the GPU falls behind), applies the alert policy,
             saves the alert clip/thumbnail, then asks the verifier for a one-line reason.
Events (scores, alerts, status) go to the dashboard through `EventBus`.
"""

from __future__ import annotations

import asyncio
import collections
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.config import Settings
from backend.store import AlertStore
from backend.verifier import Verifier


class EventBus:
    """Thread-safe fan-out of JSON events to asyncio subscribers (WebSocket clients)."""

    def __init__(self):
        self._subs: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    def publish(self, event: dict) -> None:
        if self._loop is None:
            return
        for q in list(self._subs):
            self._loop.call_soon_threadsafe(self._put, q, event)

    @staticmethod
    def _put(q: asyncio.Queue, event: dict) -> None:
        if q.full():
            q.get_nowait()
        q.put_nowait(event)


@dataclass
class Window:
    t_end: float                       # seconds into the source
    frames: list[np.ndarray]           # all buffered BGR preview frames in the window (for the clip)
    sample: list[Image.Image]          # n_frames RGB frames at frame_size (for the model)
    fps: float


class Engine:
    def __init__(self, cfg: Settings, verifier: Verifier, store: AlertStore, bus: EventBus):
        self.cfg, self.verifier, self.store, self.bus = cfg, verifier, store, bus
        self._pose = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._jobs: queue.Queue[Window] = queue.Queue(maxsize=2)
        self._jpeg: bytes | None = None
        self._jpeg_lock = threading.Lock()
        self.status = {"running": False, "source": None, "started": None, "fps": 0.0, "video_time": 0.0, "last_p": None,
                       "last_veto": None, "windows_scored": 0, "windows_dropped": 0, "avg_latency_ms": None,
                       "people": 0, "model": verifier.name, "has_veto": verifier.has_veto, "error": None}
        self._last_alert_t = -1e9
        self._alert_banner_until = 0.0
        self._lat: collections.deque = collections.deque(maxlen=20)
        self.scores: collections.deque = collections.deque(maxlen=400)  # history for newly opened dashboards

    # ---------------------------------------------------------------- control
    def start(self, source: str | int, label: str) -> None:
        self.stop()
        self._stop.clear()
        self._last_alert_t = -1e9
        self.scores.clear()
        self.status.update(running=True, source=label, started=time.time(), video_time=0.0, last_p=None, last_veto=None,
                           windows_scored=0, windows_dropped=0, error=None)
        self._threads = [threading.Thread(target=self._reader, args=(source,), daemon=True),
                         threading.Thread(target=self._worker, daemon=True)]
        for t in self._threads:
            t.start()
        self._publish_status()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5)
        self._threads = []
        while not self._jobs.empty():
            self._jobs.get_nowait()
        if self.status["running"]:
            self.status["running"] = False
            self._publish_status()

    def latest_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._jpeg

    def _publish_status(self) -> None:
        self.bus.publish({"type": "status", "status": dict(self.status)})

    # ---------------------------------------------------------------- reader thread
    def _people(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self._pose is None:
            from ultralytics import YOLO

            self._pose = YOLO(self.cfg.pose_model)
        res = self._pose.predict(frame, imgsz=480, conf=0.35, classes=[0], verbose=False)[0]
        return [tuple(int(v) for v in b) for b in res.boxes.xyxy.cpu().numpy()] if res.boxes is not None else []

    def _reader(self, source: str | int) -> None:
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
        if not cap.isOpened():
            self.status.update(running=False, error=f"cannot open source {source!r}")
            self._publish_status()
            return
        is_file = not isinstance(source, int)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fps = fps if 1 < fps < 121 else 30.0
        self.status["fps"] = round(fps, 1)
        buf: collections.deque = collections.deque(maxlen=int(fps * (self.cfg.window_s + 2)))
        people_seen: collections.deque = collections.deque(maxlen=int(fps * self.cfg.window_s))
        boxes: list = []
        t0_wall, n, next_window = time.time(), 0, self.cfg.window_s
        last_status = 0.0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            t_video = n / fps if is_file else time.time() - t0_wall
            n += 1
            h, w = frame.shape[:2]
            pw = self.cfg.preview_width
            small = cv2.resize(frame, (pw, int(h * pw / w))) if w != pw else frame
            if n % 3 == 1:  # person boxes ~10 times a second is enough for the overlay and gating
                try:
                    boxes = self._people(small)
                except Exception as e:  # keep running without boxes
                    boxes, self.status["error"] = [], f"person detector: {e}"
            people_seen.append(len(boxes))
            buf.append((t_video, small))
            self.status.update(video_time=round(t_video, 1), people=len(boxes))

            if t_video >= next_window:
                next_window += self.cfg.stride_s
                anyone = max(people_seen, default=0) > 0
                if anyone or not self.cfg.require_person:
                    self._queue_window(buf, t_video, fps)
            self._draw(small.copy(), boxes, t_video)
            if time.time() - last_status > 1.0:
                last_status = time.time()
                self._publish_status()
            if is_file:  # pace files to real time so the demo behaves like a live camera
                delay = t0_wall + t_video - time.time()
                if delay > 0:
                    time.sleep(delay)
        cap.release()
        self.status["running"] = False
        self._publish_status()

    def _queue_window(self, buf, t_end: float, fps: float) -> None:
        frames = [f for t, f in buf if t >= t_end - self.cfg.window_s]
        if len(frames) < 4:
            return
        idx = np.linspace(0, len(frames) - 1, self.cfg.n_frames).astype(int)
        sample = [Image.fromarray(cv2.cvtColor(cv2.resize(frames[i], self.cfg.frame_size, interpolation=cv2.INTER_CUBIC),
                                               cv2.COLOR_BGR2RGB)) for i in idx]
        win = Window(t_end=t_end, frames=frames, sample=sample, fps=fps)
        if self._jobs.full():  # the GPU is behind: drop the oldest window, keep the newest
            self._jobs.get_nowait()
            self.status["windows_dropped"] += 1
        self._jobs.put_nowait(win)

    def _draw(self, img: np.ndarray, boxes, t_video: float) -> None:
        alert = time.time() < self._alert_banner_until
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255) if alert else (80, 220, 80), 2)
        p = self.status["last_p"]
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, h - 28), (w, h), (20, 20, 20), -1)
        if p is not None:
            bar = int((w - 170) * p)
            col = (0, 0, 255) if p >= self.cfg.threshold else (0, 200, 255) if p >= self.cfg.threshold / 2 else (80, 200, 80)
            cv2.rectangle(img, (160, h - 20), (160 + bar, h - 8), col, -1)
            tx = int(160 + (w - 170) * self.cfg.threshold)
            cv2.line(img, (tx, h - 24), (tx, h - 4), (255, 255, 255), 1)
        cv2.putText(img, f"P(theft) {p:.2f}" if p is not None else "P(theft)  --", (8, h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"{t_video:6.1f}s", (w - 80, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if alert:
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)
            cv2.putText(img, "REVIEW ALERT", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._jpeg_lock:
                self._jpeg = jpg.tobytes()

    # ---------------------------------------------------------------- verifier thread
    def _worker(self) -> None:
        while not self._stop.is_set() or not self._jobs.empty():
            try:
                win = self._jobs.get(timeout=0.5)
            except queue.Empty:
                if not self.status["running"]:
                    break
                continue
            t = time.time()
            try:
                r = self.verifier.score(win.sample)
            except Exception as e:
                self.status["error"] = f"verifier: {e}"
                self._publish_status()
                continue
            self._lat.append((time.time() - t) * 1000)
            self.status.update(last_p=round(r["p"], 3), last_veto=None if r["veto"] is None else round(r["veto"], 3),
                               windows_scored=self.status["windows_scored"] + 1,
                               avg_latency_ms=round(float(np.mean(self._lat))))
            ev = {"type": "score", "t": round(win.t_end, 2), "p": r["p"], "veto": r["veto"]}
            self.scores.append(ev)
            self.bus.publish(ev)
            fire = r["p"] >= self.cfg.threshold and (r["veto"] is None or r["veto"] >= self.cfg.veto_min)
            if fire and win.t_end - self._last_alert_t >= self.cfg.cooldown_s:
                self._last_alert_t = win.t_end
                self._raise_alert(win, r)

    def _raise_alert(self, win: Window, r: dict) -> None:
        self._alert_banner_until = time.time() + 4.0
        d = self.cfg.alerts_dir
        d.mkdir(parents=True, exist_ok=True)
        stem = f"{int(time.time() * 1000)}"
        h, w = win.frames[0].shape[:2]
        vw = cv2.VideoWriter(str(d / f"{stem}.webm"), cv2.VideoWriter_fourcc(*"VP80"), win.fps, (w, h))
        for f in win.frames:
            vw.write(f)
        vw.release()
        cv2.imwrite(str(d / f"{stem}.jpg"), win.frames[len(win.frames) // 2])
        alert = self.store.add(source=str(self.status["source"]), video_time=round(win.t_end, 1), score=r["p"],
                               veto_score=r["veto"], clip=f"{stem}.webm", thumb=f"{stem}.jpg")
        self.bus.publish({"type": "alert", "alert": alert})
        if self.cfg.explain:
            try:
                reason = self.verifier.explain(win.sample)
            except Exception as e:
                reason = f"(no explanation: {e})"
            alert = self.store.update(alert["id"], reason=reason)
            self.bus.publish({"type": "alert_update", "alert": alert})


def list_videos(cfg: Settings) -> list[dict]:
    out = []
    for d in cfg.video_dirs:
        p = Path(d)
        if p.is_dir():
            for f in sorted(p.glob("*")):
                if f.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                    out.append({"path": str(f).replace("\\", "/"), "name": f.name, "folder": p.name,
                                "mb": round(f.stat().st_size / 1e6, 1)})
    return out
