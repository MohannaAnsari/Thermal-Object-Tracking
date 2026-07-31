# Thermal Multi-Object Tracking

An end-to-end, reproducible solution for the supplied thermal vehicle dataset. It learns detector parameters on one complete scene, tracks vehicles in the held-out scene, evaluates predictions against the hidden-from-inference annotations, and renders an annotated MP4.

## Method

The dataset is unusually small (two 359-frame sequences) and contains no semantic class labels—`lcar*` and `hcar*` are persistent instance identities. A large neural detector would be difficult to validate without leaking near-identical adjacent frames. This project therefore uses a deliberately compact tracking-by-detection baseline:

1. **Thermal detector:** a scene-adaptive hot-region segmenter. Its intensity percentile and component-size filters are selected by grid search on 30 evenly spaced training frames.
2. **Association:** a constant-velocity multi-object tracker predicts each box and applies globally optimal Hungarian matching with an IoU gate.
3. **Lifecycle:** tentative tracks require two hits; unmatched tracks survive short occlusions for eight frames.
4. **Evaluation:** detection precision/recall/F1, MOTA, MOTP (mean matched IoU), and identity switches are computed at IoU 0.5 on the entire held-out sequence.

The split is by sequence, not by random frames. This prevents adjacent-frame leakage and is the most honest evaluation available with two scenes.

## Quick start

Python 3.10+ is recommended.

The raw dataset is intentionally not stored in Git because it is about 645 MB
(and its RAR archive exceeds GitHub's 100 MB per-file limit). Download it using
the link in `Project_Description.pdf`, extract it as `ThermalDataset/`, and keep
the two sequence directories directly inside it.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Artifacts are written to `outputs/`:

- `tracking_result.mp4` — held-out sequence with stable track IDs
- `metrics.json` — machine-readable test metrics and runtime
- `detector_config.json` — learned detector parameters

The included held-out run processes 1280×960 frames at **31.6 FPS** on CPU. It
achieves **0.601 precision**, **0.407 recall**, **0.485 F1**, **0.131 MOTA**, and
**0.687 MOTP IoU**. See [REPORT.md](REPORT.md) for the protocol and interpretation.

To choose the split explicitly:

```bash
python run.py \
  --train ThermalDataset/myCAR_airport_3_dataset1 \
  --test ThermalDataset/myCAR_airport_3-dataset2 \
  --output outputs
```

Run the tests with:

```bash
python -m unittest discover -v
```

## Dataset notes

- Each directory actually contains **359 PNG frames plus one annotation file**, despite the brief describing 360 frames.
- Frame order is taken from `annotation.txt`; lexical filename sorting is incorrect for these names.
- `PixelBoundingBox` is interpreted as `(x1, y1, x2, y2)`.
- Ground-truth annotations from the test scene are accessed only by the evaluator, never by the detector or tracker.

## Limitations and next steps

This is a transparent CPU baseline, not a production autonomous-driving model. Hot objects that merge spatially can become one connected component, while cool or heavily occluded vehicles may be missed. With more independently captured labelled sequences, the next iteration should train a thermal YOLO/RT-DETR detector and use ByteTrack or BoT-SORT, retaining sequence-level cross-validation and adding HOTA/IDF1 through TrackEval.
