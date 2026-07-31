#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, time
from pathlib import Path
import cv2

from thermal_tracker.data import discover_sequences, load_sequence
from thermal_tracker.detector import DetectorConfig, ThermalDetector, calibrate
from thermal_tracker.evaluate import MOTMetrics
from thermal_tracker.tracker import MultiObjectTracker


def color(track_id: int) -> tuple[int, int, int]:
    return ((37 * track_id) % 205 + 50, (17 * track_id) % 205 + 50, (97 * track_id) % 205 + 50)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate thermal multi-object tracker")
    parser.add_argument("--dataset", default="ThermalDataset")
    parser.add_argument("--train", help="Training sequence directory (default: first discovered)")
    parser.add_argument("--test", help="Test sequence directory (default: second discovered)")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--sample-count", type=int, default=30)
    args = parser.parse_args()

    sequences = discover_sequences(args.dataset)
    if len(sequences) < 2 and (not args.train or not args.test):
        parser.error("At least two sequences are required when --train/--test are omitted")
    train_path = Path(args.train) if args.train else sequences[0]
    test_path = Path(args.test) if args.test else sequences[1]
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    train_frames, test_frames = load_sequence(train_path), load_sequence(test_path)

    print(f"Calibrating detector on {train_path.name} ({len(train_frames)} frames)...")
    config, calibration_f1 = calibrate(train_frames, args.sample_count)
    config.save(output / "detector_config.json")
    detector = ThermalDetector(config)
    tracker = MultiObjectTracker()
    metrics = MOTMetrics(iou_threshold=0.5)
    first = cv2.imread(str(test_frames[0].image_path)); height, width = first.shape[:2]
    video_path = output / "tracking_result.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not initialize MP4 writer; ensure OpenCV has FFmpeg support")

    started = time.perf_counter()
    for frame in test_frames:
        image = cv2.imread(str(frame.image_path))
        tracks = tracker.update(detector.detect(image))
        metrics.update(frame.annotations, tracks)
        for track in tracks:
            x1, y1, x2, y2 = map(int, track.box)
            cv2.rectangle(image, (x1, y1), (x2, y2), color(track.track_id), 2)
            cv2.putText(image, f"ID {track.track_id}", (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, color(track.track_id), 2, cv2.LINE_AA)
        cv2.putText(image, f"Frame {frame.index + 1}/{len(test_frames)} | Tracks {len(tracks)}",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, (80, 255, 80), 2, cv2.LINE_AA)
        writer.write(image)
    writer.release()
    elapsed = time.perf_counter() - started
    result = metrics.summary()
    result.update({"train_sequence": train_path.name, "test_sequence": test_path.name,
                   "train_frames": len(train_frames), "test_frames": len(test_frames),
                   "calibration_f10_at_iou_0.5": calibration_f1,
                   "runtime_seconds": elapsed, "processing_fps": len(test_frames) / elapsed})
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2)); print(f"Video: {video_path}")


if __name__ == "__main__":
    main()
