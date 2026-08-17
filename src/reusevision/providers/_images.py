"""Small image-input helpers shared by provider adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image

from reusevision.domain import ImageInput


def load_rgb_image(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(Path(image).expanduser()).convert("RGB")


def normalize_candidate_labels(
    candidate_labels: Sequence[str],
    *,
    require_nonempty: bool = True,
) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_label in candidate_labels:
        label = str(raw_label).strip()
        if not label:
            raise ValueError("Candidate labels must not be empty.")
        if label in seen:
            raise ValueError(f"Duplicate candidate label: {label}")
        seen.add(label)
        normalized.append(label)
    if require_nonempty and not normalized:
        raise ValueError("At least one candidate label is required.")
    return normalized
