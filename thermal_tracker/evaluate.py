from __future__ import annotations

from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import iou_matrix


class MOTMetrics:
    def __init__(self, iou_threshold: float = 0.5):
        self.threshold = iou_threshold
        self.gt = self.tp = self.fp = self.fn = self.id_switches = 0
        self.iou_sum = 0.0
        self.last_assignment: dict[str, int] = {}

    def update(self, ground_truth, predictions) -> None:
        gt_boxes = np.asarray([a.box for a in ground_truth], np.float32).reshape(-1, 4)
        pred_boxes = np.asarray([t.box for t in predictions], np.float32).reshape(-1, 4)
        scores = iou_matrix(gt_boxes, pred_boxes)
        matches = []
        if scores.size:
            rows, cols = linear_sum_assignment(1.0 - scores)
            matches = [(r, c) for r, c in zip(rows, cols) if scores[r, c] >= self.threshold]
        self.gt += len(gt_boxes); self.tp += len(matches)
        self.fn += len(gt_boxes) - len(matches); self.fp += len(pred_boxes) - len(matches)
        for row, col in matches:
            gt_id, track_id = ground_truth[row].object_id, predictions[col].track_id
            if gt_id in self.last_assignment and self.last_assignment[gt_id] != track_id:
                self.id_switches += 1
            self.last_assignment[gt_id] = track_id
            self.iou_sum += float(scores[row, col])

    def summary(self) -> dict[str, float | int]:
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        return {
            "ground_truth_objects": self.gt, "true_positives": self.tp,
            "false_positives": self.fp, "false_negatives": self.fn,
            "id_switches": self.id_switches,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "mota": 1.0 - (self.fn + self.fp + self.id_switches) / max(self.gt, 1),
            "motp_iou": self.iou_sum / max(self.tp, 1),
        }

