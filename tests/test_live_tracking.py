"""Live track labels and scene-alert semantics without model downloads or a camera."""

from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from backend.config import Settings
from backend.engine import Engine, EventBus, _single_review_track
from backend.overlay import ALERT_COLOR, BOX_COLOR, ITEM_COLOR, draw_tracking_overlay
from backend.store import AlertStore
from backend.verifier import MockVerifier
from detection.person_pose import PersonPose
from detection.retail_items import ItemDetection


def person(track_id, bbox=(30, 40, 120, 150)):
    return PersonPose(track_id, bbox, 0.9, (), 1)


@pytest.mark.parametrize("alert", [False, True])
def test_overlay_uses_track_ids_instead_of_detection_order(monkeypatch, alert):
    labels = []
    original = cv2.putText

    def record(image, text, *args, **kwargs):
        labels.append(text)
        return original(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", record)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    people = [person(12), person(3, (180, 40, 280, 150)), person(None, (15, 160, 80, 220))]
    output = draw_tracking_overlay(frame, people, scene_alert=alert)
    assert labels[:3] == ["PERSON 12", "PERSON 03", "PERSON / ACQUIRING"]
    assert np.array_equal(output[100, 30], BOX_COLOR)  # ambiguous scenes keep neutral person boxes
    assert ("SCENE ALERT / HUMAN REVIEW" in labels) == alert
    if alert:
        assert np.array_equal(output[1, 160], ALERT_COLOR)
    assert not frame.any()  # raw model/evidence frames are preserved
    labels.clear()
    draw_tracking_overlay(frame, people[::-1])
    assert labels == ["PERSON / ACQUIRING", "PERSON 03", "PERSON 12"]


@pytest.mark.parametrize(("observations", "expected"), [
    ([(), (12,), (12,)], 12),
    ([(12, 3), (12,)], None),
    ([(None,), (12,)], None),
    ([(3,), (12,)], None),
    ([(12,), ()], None),
])
def test_review_focus_requires_a_single_consistent_track(observations, expected):
    assert _single_review_track(observations) == expected


def test_overlay_highlights_review_track_and_labels_items(monkeypatch):
    labels = []
    original = cv2.putText

    def record(image, text, *args, **kwargs):
        labels.append(text)
        return original(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", record)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    item = ItemDetection("backpack", 0.86, (190, 50, 270, 150))
    output = draw_tracking_overlay(frame, [person(12)], scene_alert=True, focus_track_id=12, items=(item,))
    assert np.array_equal(output[100, 30], ALERT_COLOR)
    assert np.array_equal(output[100, 190], ITEM_COLOR)
    assert labels == ["PERSON 12 / REVIEW", "BACKPACK 86%", "SCENE ALERT / HUMAN REVIEW"]
    assert not frame.any()

    for boxes in ([person(3)], [person(12), person(3, (130, 50, 180, 170))]):
        output = draw_tracking_overlay(frame, boxes, scene_alert=True, focus_track_id=12)
        assert np.array_equal(output[100, 30], BOX_COLOR)


def test_labels_fit_when_people_touch_frame_edges(monkeypatch):
    labels = []
    original = cv2.putText

    def record(image, text, origin, font, scale, *args, **kwargs):
        (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
        labels.append(text)
        assert origin[0] >= 0 and origin[0] + width <= image.shape[1]
        assert origin[1] - height >= 0 and origin[1] + baseline < image.shape[0]
        return original(image, text, origin, font, scale, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", record)
    draw_tracking_overlay(np.zeros((120, 160, 3), np.uint8), [
        person(123, (-10, -10, 80, 90)), person(None, (140, 0, 180, 100)),
        person(7, (140, 110, 170, 140)), person(8, (0, 0, 0, 0)),
    ], scene_alert=True)
    assert labels == ["PERSON 123", "PERSON / ACQUIRING", "PERSON 07", "SCENE ALERT / HUMAN REVIEW"]


def test_reader_resets_tracker_for_each_source_run(tmp_path, monkeypatch):
    engine = Engine(Settings(), MockVerifier(), AlertStore(tmp_path / "alerts.db"), EventBus())
    engine._pose = SimpleNamespace(reset=Mock(), track_frame=Mock(return_value=[person(12)]))
    assert engine._people(np.zeros((120, 160, 3), np.uint8))[0].track_id == 12
    # A failed source still resets history, without accessing an actual camera.
    cap = SimpleNamespace(isOpened=lambda: False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: cap)
    engine._reader("first.mp4")
    engine._reader("second.mp4")
    assert engine._pose.reset.call_count == 2


def test_start_clears_previous_scene_alert(tmp_path, monkeypatch):
    engine = Engine(Settings(), MockVerifier(), AlertStore(tmp_path / "alerts.db"), EventBus())
    engine._alert_focus = (float("inf"), 12)
    engine.status["people"] = 3
    thread = SimpleNamespace(start=lambda: None, join=lambda **kwargs: None)
    monkeypatch.setattr("backend.engine.threading.Thread", lambda **kwargs: thread)
    engine.start("next.mp4", "next.mp4")
    assert engine._alert_focus == (0.0, None)
    assert engine.status["people"] == 0
    engine.stop()
