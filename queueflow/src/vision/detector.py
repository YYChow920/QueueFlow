from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ultralytics import YOLO


@dataclass(frozen=True)
class Detections:
    xyxy: np.ndarray  # shape [N,4]
    confidence: np.ndarray  # shape [N]


class PersonDetector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> Detections: ...


class YOLOv8PersonDetector:
    def __init__(self, model_name: str | Path = "yolov8n.pt", *, conf_threshold: float = 0.25) -> None:
        self.model = YOLO(str(model_name))
        self.conf_threshold = float(conf_threshold)

    def detect(self, image_bgr: np.ndarray) -> Detections:
        if image_bgr is None or image_bgr.size == 0:
            return Detections(xyxy=np.zeros((0, 4), dtype=np.float32), confidence=np.zeros((0,), dtype=np.float32))

        # Ultralytics expects RGB
        image_rgb = image_bgr[:, :, ::-1]
        results = self.model.predict(image_rgb, conf=self.conf_threshold, verbose=False)
        if not results:
            return Detections(xyxy=np.zeros((0, 4), dtype=np.float32), confidence=np.zeros((0,), dtype=np.float32))

        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return Detections(xyxy=np.zeros((0, 4), dtype=np.float32), confidence=np.zeros((0,), dtype=np.float32))

        boxes = r0.boxes
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        conf = boxes.conf.cpu().numpy().astype(np.float32)
        cls = boxes.cls.cpu().numpy().astype(np.int32)

        # COCO person class id is 0
        mask = cls == 0
        xyxy = xyxy[mask]
        conf = conf[mask]
        return Detections(xyxy=xyxy, confidence=conf)
