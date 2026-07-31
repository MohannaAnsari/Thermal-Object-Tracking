from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Annotation:
    object_id: str
    box: tuple[float, float, float, float]
    visibility: float


@dataclass(frozen=True)
class Frame:
    index: int
    image_path: Path
    annotations: tuple[Annotation, ...]


def load_sequence(path: str | Path) -> list[Frame]:
    """Load frames in annotation order (filenames are not lexically sortable)."""
    root = Path(path)
    annotation_file = root / "annotation.txt"
    if not annotation_file.is_file():
        raise FileNotFoundError(f"Missing annotation file: {annotation_file}")

    ordered_names: list[str] = []
    grouped: dict[str, list[Annotation]] = {}
    with annotation_file.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["<filename>"]
            if name not in grouped:
                grouped[name] = []
                ordered_names.append(name)
            # Hyphen is both the separator and a possible sign. In this dataset
            # horizontal coordinates may be outside the image; y coordinates are not.
            match = re.fullmatch(r"(-?\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)",
                                 row["<PixelBoundingBox>"])
            if not match:
                raise ValueError(f"Malformed bounding box in {annotation_file}: {row}")
            values = [float(value) for value in match.groups()]
            grouped[name].append(
                Annotation(row["<objectname>"], tuple(values), float(row["<Visibility>"]))
            )

    frames = []
    for index, name in enumerate(ordered_names):
        image_path = root / name
        if not image_path.is_file():
            raise FileNotFoundError(f"Annotation references missing image: {image_path}")
        frames.append(Frame(index, image_path, tuple(grouped[name])))
    return frames


def discover_sequences(dataset_root: str | Path) -> list[Path]:
    return sorted(p.parent for p in Path(dataset_root).glob("*/annotation.txt"))
