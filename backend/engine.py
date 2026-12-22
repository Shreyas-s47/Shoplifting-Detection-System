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
import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.config import Settings
from backend.store import AlertStore
from backend.verifier import Verifier
from backend.overlay import draw_tracking_overlay
from detection.person_pose import PersonPose, PersonPoseTracker
from detection.retail_items import ItemDetection, RetailItemDetector


ITEM_INTERVAL_S = 0.33
ITEM_MAX_AGE_S = 0.75
logger = logging.getLogger(__name__)


def _single_review_track(observations: list[tuple[int | None, ...]]) -> int | None:
    """Return an ID only when one tracked person accounts for all visible detections."""
    if not observations or len(observations[-1]) != 1:
        return None
    (track_id,) = observations[-1]
    if any(ids and ids != (track_id,) for ids in observations):
        return None
    return track_id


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
    focus_track_id: int | None = None


class Engine:
    def __init__(self, cfg: Settings, verifier: Verifier, store: AlertStore, bus: EventBus,
                 whatsapp_fields: Callable[[], dict] | None = None):
        self.cfg, self.verifier, self.store, self.bus = cfg, verifier, store, bus
        # read at each alert, so switching WhatsApp delivery on or off applies to the next alert
        self.whatsapp_fields = whatsapp_fields or dict
        self._pose = None
        self._item_detector = None
        self._item_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="item-preview")
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._jobs: queue.Queue[Window] = queue.Queue(maxsize=2)
        self._jpeg: bytes | None = None
        self._jpeg_lock = threading.Lock()
        self.status = {"running": False, "source": None, "started": None, "fps": 0.0, "video_time": 0.0, "last_p": None,
                       "last_veto": None, "windows_scored": 0, "windows_dropped": 0, "avg_latency_ms": None,
                       "last_score_t": None, "people": 0, "items": 0, "item_status": "idle",
                       "model": verifier.name, "has_veto": verifier.has_veto, "error": None}
        self._last_alert_t = -1e9
        self._alert_focus = (0.0, None)
        self._lat: collections.deque = collections.deque(maxlen=20)
        self.scores: collections.deque = collections.deque(maxlen=400)  # history for newly opened dashboards

    # ---------------------------------------------------------------- control
    def start(self, source: str | int, label: str) -> None:
        self.stop()
        self._stop.clear()
        self._last_alert_t = -1e9
        self._alert_focus = (0.0, None)
        self.scores.clear()
        self._lat.clear()
        with self._jpeg_lock:
            self._jpeg = None
        self.status.update(running=True, source=label, started=time.time(), video_time=0.0, last_p=None, last_veto=None,
                           last_score_t=None, windows_scored=0, windows_dropped=0, avg_latency_ms=None,
                           people=0, items=0, item_status="loading" if self.cfg.item_model else "off", error=None)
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

    def close(self) -> None:
        self.stop()
        self._item_pool.shutdown(wait=False, cancel_futures=True)

    def latest_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._jpeg

    def _publish_status(self) -> None:
        self.bus.publish({"type": "status", "status": dict(self.status)})

    # ---------------------------------------------------------------- reader thread
    def _people(self, frame: np.ndarray) -> list[PersonPose]:
        if self._pose is None:
            # Empty device selects the same automatic device as YOLO.predict.
            self._pose = PersonPoseTracker(self.cfg.pose_model, image_size=480, device="")
        return self._pose.track_frame(frame)

    def _detect_items(self, frame: np.ndarray) -> tuple[ItemDetection, ...]:
        if self._item_detector is None:
            self._item_detector = RetailItemDetector(self.cfg.item_model)
        return tuple(self._item_detector.detect(frame))

    def _reader(self, source: str | int) -> None:
        # Each source run has its own temporary IDs and tracker history.
        if self._pose is not None:
            self._pose.reset()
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
        people_seen: collections.deque[tuple[float, tuple[int | None, ...]]] = collections.deque()
        boxes: list[PersonPose] = []
        items: tuple[ItemDetection, ...] = ()
        item_job = None
        next_item_scan, item_job_time, items_time = 0.0, 0.0, 0.0
        scan_items = bool(self.cfg.item_model)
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
            people_seen.append((t_video, tuple(person.track_id for person in boxes)))
            while people_seen[0][0] < t_video - self.cfg.window_s:
                people_seen.popleft()
            buf.append((t_video, small))

            if t_video >= next_window:
                next_window += self.cfg.stride_s
                observations = [ids for _, ids in people_seen]
                if any(observations) or not self.cfg.require_person:
                    self._queue_window(buf, t_video, fps, _single_review_track(observations))

            if item_job is not None and item_job.done():
                try:
                    items = item_job.result()
                    items_time = item_job_time
                    self.status["item_status"] = "ready"
                except Exception as exc:
                    logger.warning("Item detection unavailable: %s", exc)
                    scan_items = False
                    self.status["item_status"] = "unavailable"
                item_job = None
            if scan_items and item_job is None and t_video >= next_item_scan:
                item_job = self._item_pool.submit(self._detect_items, small)
                item_job_time, next_item_scan = t_video, t_video + ITEM_INTERVAL_S
            visible_items = items if t_video - items_time <= ITEM_MAX_AGE_S else ()
            self.status.update(video_time=round(t_video, 1), people=len(boxes), items=len(visible_items))
            self._draw(small, boxes, visible_items)
            if time.time() - last_status > 1.0:
                last_status = time.time()
                self._publish_status()
            if is_file:  # pace files to real time so the demo behaves like a live camera
                delay = t0_wall + t_video - time.time()
                if delay > 0:
                    time.sleep(delay)
        cap.release()
        if item_job is not None:
            item_job.cancel()
        self.status["running"] = False
        self._publish_status()

    def _queue_window(self, buf, t_end: float, fps: float, focus_track_id: int | None) -> None:
        frames = [f for t, f in buf if t >= t_end - self.cfg.window_s]
        if len(frames) < 4:
            return
        idx = np.linspace(0, len(frames) - 1, self.cfg.n_frames).astype(int)
        sample = [Image.fromarray(cv2.cvtColor(cv2.resize(frames[i], self.cfg.frame_size, interpolation=cv2.INTER_CUBIC),
                                               cv2.COLOR_BGR2RGB)) for i in idx]
        win = Window(t_end=t_end, frames=frames, sample=sample, fps=fps, focus_track_id=focus_track_id)
        if self._jobs.full():  # the GPU is behind: drop the oldest window, keep the newest
            self._jobs.get_nowait()
            self.status["windows_dropped"] += 1
        self._jobs.put_nowait(win)

    def _draw(self, img: np.ndarray, boxes: list[PersonPose], items: tuple[ItemDetection, ...]) -> None:
        alert_until, track_id = self._alert_focus
        img = draw_tracking_overlay(img, boxes, scene_alert=time.monotonic() < alert_until,
                                    focus_track_id=track_id, items=items)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            with self._jpeg_lock:
                self._jpeg = jpg.tobytes()

    # ---------------------------------------------------------------- verifier thread
    def _worker(self) -> None:
        started = self.status["started"]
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
                if started != self.status["started"] or self._stop.is_set():
                    return
                self.status["error"] = f"verifier: {e}"
                self._publish_status()
                continue
            if started != self.status["started"] or self._stop.is_set():
                return
            self._lat.append((time.time() - t) * 1000)
            self.status.update(last_p=r["p"], last_veto=r["veto"], last_score_t=round(win.t_end, 2),
                               windows_scored=self.status["windows_scored"] + 1,
                               avg_latency_ms=round(float(np.mean(self._lat))))
            ev = {"type": "score", "t": round(win.t_end, 2), "p": r["p"], "veto": r["veto"], "started": started}
            self.scores.append(ev)
            self.bus.publish(ev)
            fire = r["p"] >= self.cfg.threshold and (r["veto"] is None or r["veto"] >= self.cfg.veto_min)
            if fire and win.t_end - self._last_alert_t >= self.cfg.cooldown_s:
                self._last_alert_t = win.t_end
                self._raise_alert(win, r)

    def _raise_alert(self, win: Window, r: dict) -> None:
        self._alert_focus = (time.monotonic() + 4.0, win.focus_track_id)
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
                               veto_score=r["veto"], clip=f"{stem}.webm", thumb=f"{stem}.jpg", **self.whatsapp_fields())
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
