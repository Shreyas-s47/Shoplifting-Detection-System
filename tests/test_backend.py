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
    monkeypatch.setattr(settings, "whatsapp_dir", tmp_path / "whatsapp")
    monkeypatch.delenv("SHOP_WHATSAPP_TO", raising=False)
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


def test_api_note_csv_and_demos(client):
    c, state = client
    a = _alert(state["store"])
    assert c.post(f"/api/alerts/{a['id']}/note", json={"note": "  customer paid at counter  "}).json()["note"] == "customer paid at counter"
    assert c.post("/api/alerts/9999/note", json={"note": "x"}).status_code == 404
    c.post(f"/api/alerts/{a['id']}/review", json={"status": "false_alarm"})
    r = c.get("/api/alerts.csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("id,created_local,source") and "false_alarm" in lines[1] and "customer paid at counter" in lines[1]
    assert isinstance(c.get("/api/demos").json(), list)


def test_store_adds_note_column_to_old_databases(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL, source TEXT NOT NULL,"
                " video_time REAL NOT NULL, score REAL NOT NULL, veto_score REAL, reason TEXT, clip TEXT NOT NULL,"
                " thumb TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', reviewed REAL)")
    con.commit(); con.close()
    store = AlertStore(db)
    a = _alert(store)
    assert store.update(a["id"], note="checked")["note"] == "checked"
    assert a["whatsapp_status"] is None


def test_whatsapp_queue_recovers_without_resending_in_flight_alerts(tmp_path):
    path = tmp_path / "alerts.db"
    recipient = "12025550100"
    store = AlertStore(path)
    historical = _alert(store)
    first = _alert(store, whatsapp_to=recipient, whatsapp_status="queued")
    second = _alert(store, whatsapp_to=recipient, whatsapp_status="queued")

    assert store.next_whatsapp_alert(recipient)["id"] == first["id"]
    assert store.next_whatsapp_alert("12025550101") is None
    assert store.whatsapp_progress(first["id"], "queued", "sending")["whatsapp_status"] == "sending"
    assert store.whatsapp_progress(first["id"], "queued", "sending") is None

    reopened = AlertStore(path)
    reopened.recover_whatsapp()
    assert reopened.get(historical["id"])["whatsapp_status"] is None
    assert reopened.get(first["id"])["whatsapp_status"] == "uncertain"
    assert reopened.next_whatsapp_alert(recipient)["id"] == second["id"]


def test_store_skips_only_queued_whatsapp_alerts(tmp_path):
    store = AlertStore(tmp_path / "alerts.db")
    recipient = "12025550100"
    queued = _alert(store, whatsapp_to=recipient, whatsapp_status="queued")
    sent = _alert(store, whatsapp_to=recipient, whatsapp_status="sent")
    plain = _alert(store)
    assert [a["id"] for a in store.skip_queued_whatsapp()] == [queued["id"]]
    assert store.get(queued["id"])["whatsapp_status"] == "skipped"
    assert store.get(sent["id"])["whatsapp_status"] == "sent"
    assert store.get(plain["id"])["whatsapp_status"] is None
    assert store.next_whatsapp_alert(recipient) is None
    assert store.skip_queued_whatsapp() == []


def _delivery(tmp_path, monkeypatch, recipient="+1 202 555 0100"):
    from backend.config import Settings
    from backend.engine import EventBus
    from backend.whatsapp import WhatsAppDelivery

    if recipient:
        monkeypatch.setenv("SHOP_WHATSAPP_TO", recipient)
    else:
        monkeypatch.delenv("SHOP_WHATSAPP_TO", raising=False)
    cfg = Settings(whatsapp_dir=tmp_path / "whatsapp")
    store = AlertStore(tmp_path / "alerts.db")
    bus = EventBus()
    events = []
    bus.publish = events.append
    return WhatsAppDelivery(cfg, store, bus), cfg, store, events


def test_whatsapp_switch_persists_and_cancels_waiting_clips(tmp_path, monkeypatch):
    from backend.whatsapp import WhatsAppDelivery

    wa, cfg, store, events = _delivery(tmp_path, monkeypatch)
    assert wa.enabled and wa.status()["enabled"] is True  # on by default once a number is configured
    assert wa.alert_fields() == {"whatsapp_to": "12025550100", "whatsapp_status": "queued"}
    waiting = _alert(store, **wa.alert_fields())

    assert wa.set_enabled(False)["enabled"] is False
    assert store.get(waiting["id"])["whatsapp_status"] == "skipped"
    assert {"type": "alert_update", "alert": store.get(waiting["id"]), "whatsapp_status": "skipped"} in events
    assert events[-1] == {"type": "whatsapp", "whatsapp": wa.status()} and wa.status()["state"] == "off"
    assert wa.alert_fields()["whatsapp_status"] == "skipped"

    reopened = WhatsAppDelivery(cfg, store, wa.bus)  # the choice survives a backend restart
    assert reopened.enabled is False
    assert reopened.set_enabled(True)["enabled"] is True
    assert WhatsAppDelivery(cfg, store, wa.bus).enabled is True


def test_whatsapp_switch_needs_a_recipient(tmp_path, monkeypatch):
    wa, *_ = _delivery(tmp_path, monkeypatch, recipient=None)
    assert wa.alert_fields() == {} and wa.status()["state"] == "not_configured"
    with pytest.raises(ValueError):
        wa.set_enabled(False)


def test_whatsapp_thread_closes_browser_when_switched_off(tmp_path, monkeypatch):
    import time

    wa, _, store, _ = _delivery(tmp_path, monkeypatch)
    sessions = []

    def fake_session(*, headless):  # stands in for Chrome: stays open while delivery is on
        sessions.append(headless)
        while not wa._stop.is_set() and wa.enabled:
            wa._stop.wait(0.01)
        return "off" if not wa.enabled else "closed"

    monkeypatch.setattr(wa, "_browser_session", fake_session)

    def until(check):
        deadline = time.monotonic() + 3
        while not check():
            assert time.monotonic() < deadline, wa.status()
            time.sleep(0.01)

    wa.start()
    try:
        until(lambda: len(sessions) == 1)
        wa.set_enabled(False)
        until(lambda: wa.status()["state"] == "off")
        time.sleep(0.05)
        assert len(sessions) == 1  # no browser while off
        wa.request_connection()  # retry is ignored while off
        time.sleep(0.05)
        assert len(sessions) == 1
        wa.set_enabled(True)
        until(lambda: len(sessions) == 2)
        assert sessions == [True, True]
    finally:
        wa.stop()
    assert not wa._thread.is_alive()


def test_api_whatsapp_switch(client, monkeypatch):
    c, state = client
    assert c.get("/api/whatsapp").json() == {"state": "not_configured", "detail": None, "enabled": True, "recipient": None}
    assert c.patch("/api/whatsapp", json={"enabled": False}).status_code == 409

    wa = state["whatsapp"]
    monkeypatch.setattr(wa, "recipient", "12025550100")
    off = c.patch("/api/whatsapp", json={"enabled": False}).json()
    assert off["enabled"] is False and off["state"] == "off" and off["recipient"] == "+12025550100"
    assert state["engine"].whatsapp_fields() == {"whatsapp_to": "12025550100", "whatsapp_status": "skipped"}
    assert c.post("/api/whatsapp/open").status_code == 409
    assert c.patch("/api/whatsapp", json={"enabled": "maybe"}).status_code == 422
    assert c.patch("/api/whatsapp", json={"enabled": True}).json()["enabled"] is True
    assert state["engine"].whatsapp_fields()["whatsapp_status"] == "queued"
    with c.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "status"
        assert ws.receive_json() == {"type": "whatsapp", "whatsapp": wa.status()}
