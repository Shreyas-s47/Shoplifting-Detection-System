"""Backend tests: alert store, mock verifier and REST endpoints (no GPU, no video playback)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from backend.config import settings
from backend.store import AlertStore
from backend.verifier import MockVerifier


def _alert(store: AlertStore, **kw):
    row = dict(source="clip.mp4", video_time=12.5, score=0.8, veto_score=None, clip="a.webm", thumb="a.jpg")
    row.update(kw)
    return store.add(**row)


def test_store_add_review_stats(tmp_path):
    store = AlertStore(tmp_path / "alerts.db")
    a = _alert(store)
    b = _alert(store, score=0.6)
    assert a["status"] == "pending" and b["id"] == a["id"] + 1
    store.update(a["id"], status="theft")
    store.update(b["id"], status="false_alarm", reason="person puts item in basket")
    assert store.stats() == {"pending": 0, "theft": 1, "false_alarm": 1, "total": 2}
    assert store.get(b["id"])["reason"] == "person puts item in basket"
    assert [r["id"] for r in store.list()] == [b["id"], a["id"]]  # newest first
    store.clear()
    assert store.stats()["total"] == 0


def test_mock_verifier_scores_motion():
    still = [Image.new("RGB", (384, 288), (100, 100, 100))] * 8
    moving = [Image.fromarray(np.full((288, 384, 3), 30 * i, np.uint8)) for i in range(8)]
    v = MockVerifier()
    assert v.score(still)["p"] == 0.0
    assert 0.0 < v.score(moving)["p"] <= 1.0
    assert v.score(moving)["veto"] is None


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(settings, "model", "mock")
    monkeypatch.setattr(settings, "db_path", tmp_path / "alerts.db")
    monkeypatch.setattr(settings, "alerts_dir", tmp_path)
    monkeypatch.setattr(settings, "uploads_dir", tmp_path / "uploads")
    from backend.app import app, state

    with TestClient(app) as c:
        yield c, state


def test_api_status_settings_and_review(client):
    c, state = client
    r = c.get("/api/status").json()
    assert r["status"]["running"] is False and r["settings"]["model"] == "mock"

    assert c.patch("/api/settings", json={"threshold": 1.5}).json()["settings"]["threshold"] == 0.99  # clamped

    a = _alert(state["store"])
    assert c.post(f"/api/alerts/{a['id']}/review", json={"status": "theft"}).json()["status"] == "theft"
    assert c.post(f"/api/alerts/{a['id']}/review", json={"status": "maybe"}).status_code == 400
    assert c.post("/api/alerts/9999/review", json={"status": "theft"}).status_code == 404
    assert c.get("/api/status").json()["stats"]["theft"] == 1


def test_api_rejects_unknown_video_paths(client):
    c, _ = client
    assert c.post("/api/start", json={"kind": "file", "path": "../../secret.mp4"}).status_code == 404
    assert c.post("/api/start", json={"kind": "radio"}).status_code == 400
