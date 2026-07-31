import tempfile
import unittest
from pathlib import Path

import numpy as np

from thermal_tracker.data import load_sequence
from thermal_tracker.geometry import iou_matrix
from thermal_tracker.tracker import MultiObjectTracker


class CoreTests(unittest.TestCase):
    def test_iou(self):
        scores = iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[5, 5, 15, 15]]))
        self.assertAlmostEqual(float(scores[0, 0]), 25 / 175, places=6)

    def test_tracker_keeps_identity(self):
        tracker = MultiObjectTracker(min_hits=1)
        first = tracker.update(np.array([[0, 0, 10, 10]], np.float32))[0]
        second = tracker.update(np.array([[1, 0, 11, 10]], np.float32))[0]
        self.assertEqual(first.track_id, second.track_id)

    def test_annotation_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b.png").touch(); (root / "a.png").touch()
            (root / "annotation.txt").write_text(
                "<filename>,<objectname>,<PixelBoundingBox>,<YoloBoundingBox>,<Visibility>\n"
                "b.png,car1,1-2-3-4,0-0-0-0,1\n"
                "a.png,car1,2-3-4-5,0-0-0-0,1\n")
            frames = load_sequence(root)
            self.assertEqual([f.image_path.name for f in frames], ["b.png", "a.png"])

    def test_negative_horizontal_coordinate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / "frame.png").touch()
            (root / "annotation.txt").write_text(
                "<filename>,<objectname>,<PixelBoundingBox>,<YoloBoundingBox>,<Visibility>\n"
                "frame.png,car1,-13-391-65-422,0-0-0-0,0.52\n")
            self.assertEqual(load_sequence(root)[0].annotations[0].box, (-13.0, 391.0, 65.0, 422.0))


if __name__ == "__main__":
    unittest.main()
