"""Readable live tracking labels, kept separate from scene-level review signals."""

from __future__ import annotations

import cv2
import numpy as np

from detection.person_pose import PersonPose
from detection.retail_items import ItemDetection

BOX_COLOR = (240, 190, 60)  # BGR: blue, consistent with the existing live feed
ALERT_COLOR = (60, 60, 240)
ITEM_COLOR = (85, 209, 255)
LABEL_BG = (33, 48, 29)
TEXT_COLOR = (240, 255, 245)


def draw_tracking_overlay(
    frame: np.ndarray, people: list[PersonPose], *, scene_alert: bool = False,
    focus_track_id: int | None = None, items: tuple[ItemDetection, ...] = (),
) -> np.ndarray:
    """Draw temporary track IDs and object detections on a copy of the preview."""
    image = frame.copy()
    height, width = image.shape[:2]
    scale = max(0.35, min(0.58, width / 1100))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for person in people:
        focused = scene_alert and len(people) == 1 and focus_track_id is not None and person.track_id == focus_track_id
        label = f"PERSON {person.track_id:02d}" if person.track_id is not None else "PERSON / ACQUIRING"
        if focused:
            label += " / REVIEW"
        _draw_box(image, person.bbox_xyxy, label, ALERT_COLOR if focused else BOX_COLOR, scale)

    for item in items:
        _draw_box(image, item.bbox_xyxy, f"{item.label.upper()} {item.confidence:.0%}", ITEM_COLOR, scale)

    if scene_alert:
        cv2.rectangle(image, (1, 1), (width - 2, height - 2), ALERT_COLOR, 3)
        label = "SCENE ALERT / HUMAN REVIEW"
        (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
        alert_scale = scale * min(1.0, max(1, width - 20) / max(1, tw))
        (_, th), baseline = cv2.getTextSize(label, font, alert_scale, 1)
        top = max(0, height - th - baseline - 18)
        cv2.rectangle(image, (3, top), (width - 4, height - 4), LABEL_BG, -1)
        cv2.line(image, (3, top), (width - 4, top), ALERT_COLOR, 2)
        cv2.putText(image, label, (10, top + th + 6), font, alert_scale, TEXT_COLOR, 1, cv2.LINE_AA)
    return image


def _draw_box(image, bbox, label, color, scale) -> None:
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    x1, y1, x2, y2 = (round(v) for v in bbox)
    x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
    y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(label, font, scale, 1)
    label_scale = scale * min(1.0, max(1, width - 14) / max(1, tw))
    (tw, th), baseline = cv2.getTextSize(label, font, label_scale, 1)
    tag_w, tag_h = min(width, tw + 14), min(height, th + baseline + 12)
    left = min(x1, max(0, width - tag_w))
    top = y1 - tag_h - 3 if y1 >= tag_h + 3 else min(y1 + 3, max(0, height - tag_h))
    cv2.rectangle(image, (left, top), (left + tag_w - 1, top + tag_h - 1), LABEL_BG, -1)
    cv2.line(image, (left, top + tag_h - 1), (left + tag_w - 1, top + tag_h - 1), color, 2)
    cv2.putText(image, label, (left + 7, top + th + 5), font, label_scale, TEXT_COLOR, 1, cv2.LINE_AA)
