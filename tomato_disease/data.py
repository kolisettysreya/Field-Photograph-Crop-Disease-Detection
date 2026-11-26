from __future__ import annotations

import random
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _image_id(path: Path) -> str:
    prefix = path.stem.split("___", maxsplit=1)[0]
    try:
        return str(uuid.UUID(prefix))
    except ValueError:
        return path.stem


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: int
    image_id: str


def discover_dataset(data_root: Path) -> tuple[list[str], list[ImageRecord]]:
    """Read one canonical image per sample; derived grayscale/segmented trees are excluded."""
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_root}")

    class_dirs = sorted(path for path in data_root.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No class directories found in {data_root}")

    class_names = [path.name for path in class_dirs]
    records: list[ImageRecord] = []
    seen_ids: set[str] = set()
    for label, class_dir in enumerate(class_dirs):
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image_id = _image_id(path)
            if image_id in seen_ids:
                raise ValueError(f"Duplicate image ID {image_id!r}; avoid cross-view leakage.")
            seen_ids.add(image_id)
            records.append(ImageRecord(path=path, label=label, image_id=image_id))

    if not records:
        raise ValueError(f"No supported images found in {data_root}")
    return class_names, records


def split_records(
    records: list[ImageRecord],
    seed: int = 42,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord]]:
    """Make deterministic, per-class splits with no image ID crossing split boundaries."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    if not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("validation_fraction must leave a non-empty test split")

    grouped: dict[int, list[ImageRecord]] = {}
    for record in records:
        grouped.setdefault(record.label, []).append(record)

    train: list[ImageRecord] = []
    validation: list[ImageRecord] = []
    test: list[ImageRecord] = []
    for label, class_records in sorted(grouped.items()):
        shuffled = sorted(class_records, key=lambda record: record.image_id)
        random.Random(f"{seed}:{label}").shuffle(shuffled)
        train_end = int(len(shuffled) * train_fraction)
        validation_end = train_end + int(len(shuffled) * validation_fraction)
        if train_end == 0 or validation_end == train_end or validation_end == len(shuffled):
            raise ValueError(f"Class {label} has too few images for the requested split")
        train.extend(shuffled[:train_end])
        validation.extend(shuffled[train_end:validation_end])
        test.extend(shuffled[validation_end:])
    return train, validation, test


class LeafDataset(Dataset[tuple[object, int, str]]):
    def __init__(
        self,
        records: list[ImageRecord],
        transform: Callable[[Image.Image], object] | None = None,
        corruption: Callable[[Image.Image, str], Image.Image] | None = None,
        scene: str = "clean",
    ) -> None:
        self.records = records
        self.transform = transform
        self.corruption = corruption
        self.scene = scene

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[object, int, str]:
        record = self.records[index]
        with Image.open(record.path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if self.corruption is not None:
            image = self.corruption(image, self.scene)
        if self.transform is not None:
            image = self.transform(image)
        return image, record.label, str(record.path)
