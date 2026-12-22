"""Recognize a small set of common objects in the live preview."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ItemDetection:
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


class RetailItemDetector:
    LABELS = {
        "backpack", "handbag", "suitcase", "bottle", "cup", "bowl",
        "banana", "apple", "orange", "cell phone", "book",
    }

    def __init__(self, weights: str):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.classes = [index for index, label in self.model.names.items() if label in self.LABELS]
        if not self.classes:
            raise ValueError("Item detector weights have no supported object classes.")

    def detect(self, frame: np.ndarray) -> list[ItemDetection]:
        result, = self.model.predict(
            frame, imgsz=512, device="cpu", classes=self.classes, conf=0.35, max_det=10, verbose=False,
        )
        return [
            ItemDetection(result.names[int(class_id)], confidence, (x1, y1, x2, y2))
            for x1, y1, x2, y2, confidence, class_id in result.boxes.data.cpu().tolist()
        ]
