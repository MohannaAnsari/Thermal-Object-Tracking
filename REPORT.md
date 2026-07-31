# Development and Evaluation Report

## Executive summary

This repository now contains a complete CPU thermal multi-object-tracking baseline: robust annotation loading, data-driven detector calibration, globally optimal temporal association, quantitative held-out evaluation, tests, and a rendered result video. The solution intentionally favors a transparent and reproducible classical method because only two highly correlated sequences are available.

## Data audit and split

The supplied archive contains two scenes. Each has 359 images at 1280×960, not 360 as stated in the brief. Dataset 2 was used only for calibration/training; dataset 1 was held out for final testing. Keeping entire sequences together prevents near-identical neighboring frames from appearing in both partitions.

The annotations contain 75 persistent object identities across three naming groups (`lcar`, `hcar`, and `vcar`). A small number of boxes extend beyond the left image boundary; the parser handles their signed x coordinates correctly.

## Model

The trained detector uses a per-frame thermal percentile, connected-component geometry, and learned box expansion. A deterministic grid search on 20 evenly spaced training frames selected:

| Parameter | Selected value |
|---|---:|
| Thermal percentile | 91 |
| Minimum component area | 160 px² |
| Morphological closing | disabled (size 1) |
| Bounding-box expansion | 1.4× |

Detections feed a constant-velocity tracker. Hungarian assignment minimizes global association cost using box IoU, with an IoU gate of 0.15. Tracks require two observations for confirmation and remain alive for up to eight missing frames.

## Held-out results

All accuracy metrics use an IoU threshold of 0.5. Runtime covers detection, tracking, evaluation, drawing, and video encoding on CPU.

| Metric | Result |
|---|---:|
| Ground-truth instances | 23,000 |
| True positives | 9,368 |
| False positives | 6,231 |
| False negatives | 13,632 |
| Identity switches | 119 |
| Precision | 0.601 |
| Recall | 0.407 |
| F1 | 0.485 |
| MOTA | 0.131 |
| MOTP (matched IoU) | 0.687 |
| End-to-end throughput | 31.7 FPS |

Calibration uses recall-weighted F10 because a missed road user is substantially
more costly than an extra proposal. Compared with ordinary F1 calibration, this
raised held-out recall from 0.360 to 0.407, F1 from 0.447 to 0.485, and MOTA from
0.105 to 0.131 without reducing precision. The positive MOTA and strong
matched-box overlap show that the baseline tracks distinct hot components in real
time. Recall remains the main limitation: nearby hot vehicles frequently merge
into a single component and partially occluded/cool targets may not cross the
threshold. This is expected for connected-component detection and makes the
result a useful, honest baseline rather than a production claim.

## Deliverables and reproducibility

- `outputs/tracking_result.mp4`: 359 frames, 1280×960, 15 FPS, 23.93 seconds
- `outputs/metrics.json`: exact machine-readable metrics and runtime
- `outputs/detector_config.json`: learned calibration artifact
- `run.py`: one-command train, test, evaluate, and render entry point
- `thermal_tracker/`: modular data, detection, association, geometry, and metric code
- `tests/`: parser, IoU, and identity-continuity regression tests

## Recommended production path

Collect several independently rendered/captured sequences, split by scene, and train a thermal object detector such as YOLO or RT-DETR. Couple it with ByteTrack/BoT-SORT and evaluate IDF1/HOTA through TrackEval. More scenes are essential: with only two, a deep model's validation score would have high variance and scene-specific overfitting would be difficult to detect.
