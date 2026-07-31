from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import iou_matrix


@dataclass
class Track:
    track_id: int
    box: np.ndarray
    velocity: np.ndarray
    age: int = 1
    hits: int = 1
    missed: int = 0


class MultiObjectTracker:
    """Constant-velocity IoU tracker with gated Hungarian association."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 8, min_hits: int = 2):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(self, detections: np.ndarray) -> list[Track]:
        detections = np.asarray(detections, np.float32).reshape(-1, 4)
        predicted = np.asarray([t.box + t.velocity for t in self.tracks], np.float32).reshape(-1, 4)
        scores = iou_matrix(predicted, detections)
        matches, used_tracks, used_dets = [], set(), set()
        if scores.size:
            rows, cols = linear_sum_assignment(1.0 - scores)
            for row, col in zip(rows, cols):
                if scores[row, col] >= self.iou_threshold:
                    matches.append((row, col)); used_tracks.add(row); used_dets.add(col)

        for row, col in matches:
            track = self.tracks[row]
            delta = detections[col] - track.box
            track.velocity = 0.65 * track.velocity + 0.35 * delta
            track.box = detections[col]
            track.age += 1; track.hits += 1; track.missed = 0
        for index, track in enumerate(self.tracks):
            if index not in used_tracks:
                track.box = track.box + track.velocity
                track.velocity *= 0.85
                track.age += 1; track.missed += 1
        self.tracks = [track for track in self.tracks if track.missed <= self.max_age]
        for index, detection in enumerate(detections):
            if index not in used_dets:
                self.tracks.append(Track(self.next_id, detection.copy(), np.zeros(4, np.float32)))
                self.next_id += 1
        return [track for track in self.tracks if track.hits >= self.min_hits and track.missed == 0]
