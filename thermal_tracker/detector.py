from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import Frame
from .geometry import iou_matrix


@dataclass
class DetectorConfig:
    percentile: float = 91.0
    min_area: int = 120
    max_area: int = 15000
    min_width: int = 12
    min_height: int = 8
    max_aspect: float = 5.5
    roi_top: float = 0.32
    close_size: int = 5
    box_scale: float = 1.15

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "DetectorConfig":
        return cls(**json.loads(Path(path).read_text()))


class ThermalDetector:
    """Scene-adaptive hot-object detector calibrated on labelled training frames."""

    def __init__(self, config: DetectorConfig):
        self.config = config

    def detect(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        top = int(gray.shape[0] * self.config.roi_top)
        roi = gray[top:]
        threshold = float(np.percentile(roi, self.config.percentile))
        mask = np.zeros_like(gray)
        mask[top:] = (roi >= threshold).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.config.close_size,) * 2)
        if self.config.close_size > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            aspect = max(w / max(h, 1), h / max(w, 1))
            if (self.config.min_area <= area <= self.config.max_area and
                    w >= self.config.min_width and h >= self.config.min_height and
                    aspect <= self.config.max_aspect):
                cx, cy = x + w / 2, y + h / 2
                half_w, half_h = w * self.config.box_scale / 2, h * self.config.box_scale / 2
                boxes.append((max(0, cx - half_w), max(0, cy - half_h),
                              min(gray.shape[1], cx + half_w), min(gray.shape[0], cy + half_h)))
        return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def _detection_f10(detector: ThermalDetector, frames: list[Frame]) -> float:
    tp = fp = fn = 0
    for frame in frames:
        image = cv2.imread(str(frame.image_path))
        pred = detector.detect(image)
        gt = np.asarray([a.box for a in frame.annotations], np.float32).reshape(-1, 4)
        scores = iou_matrix(gt, pred)
        matched = 0
        if scores.size:
            rows, cols = linear_sum_assignment(1.0 - scores)
            matched = sum(scores[r, c] >= 0.5 for r, c in zip(rows, cols))
        tp += matched
        fp += len(pred) - matched
        fn += len(gt) - matched
    # Missing a road user is costlier than an extra proposal. F-beta with beta=10
    # makes that safety-oriented preference explicit during training.
    return 101 * tp / max(101 * tp + 100 * fn + fp, 1)


def calibrate(frames: list[Frame], sample_count: int = 30) -> tuple[DetectorConfig, float]:
    """Small deterministic grid search; labels are used only on the training sequence."""
    if not frames:
        raise ValueError("Cannot calibrate on an empty sequence")
    indices = np.linspace(0, len(frames) - 1, min(sample_count, len(frames)), dtype=int)
    sample = [frames[i] for i in indices]
    best_config, best_score = DetectorConfig(), -1.0
    for percentile in (88.0, 91.0, 94.0, 96.0):
        for min_area in (60, 100, 160):
            for close_size in (1, 3, 5):
                for box_scale in (1.0, 1.2, 1.4):
                    config = DetectorConfig(percentile=percentile, min_area=min_area,
                                            close_size=close_size, box_scale=box_scale)
                    score = _detection_f10(ThermalDetector(config), sample)
                    if score > best_score:
                        best_config, best_score = config, score
    return best_config, best_score
