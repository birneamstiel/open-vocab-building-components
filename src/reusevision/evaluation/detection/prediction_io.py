"""Loading and validation for offline COCO detection predictions."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from reusevision.datasets import CocoDataset

from .coco import (
    build_prediction_entry,
    sanitize_coco_bbox,
    segmentation_to_coco_rle,
)


def extract_prediction_list(payload: Any) -> list[Any]:
    """Extract detections from supported COCO-result container shapes."""

    if isinstance(payload, Mapping):
        if "predictions" in payload:
            raw_predictions = payload["predictions"]
        elif "annotations" in payload:
            raw_predictions = payload["annotations"]
        else:
            raise ValueError(
                "Predictions JSON must be a list or contain a 'predictions' "
                "or 'annotations' key."
            )
    else:
        raw_predictions = payload
    if not isinstance(raw_predictions, list):
        raise ValueError("Predictions payload must be a list of detection dicts.")
    return raw_predictions


def load_prediction_payload(path: Path | str) -> Any:
    """Read a JSON prediction input without applying dataset-specific rules."""

    resolved_path = Path(path).expanduser().resolve()
    with resolved_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_prediction_payload(
    *,
    payload: Any,
    dataset: CocoDataset,
    selected_image_ids: Sequence[int],
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Validate, clip, and normalize offline COCO result dictionaries.

    Invalid entries are retained as per-image issues rather than aborting a
    complete evaluation. Predictions for known but unselected images are
    ignored, matching the existing ``--predictions-json`` behavior.
    """

    raw_predictions = extract_prediction_list(payload)
    selected_image_id_set = {int(image_id) for image_id in selected_image_ids}
    category_ids = {int(category_id) for category_id in dataset.cat_id_to_name}
    validated: list[dict[str, Any]] = []
    issues_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for prediction_index, raw_prediction in enumerate(raw_predictions):
        if not isinstance(raw_prediction, Mapping):
            issues_by_image[-1].append(
                {
                    "image_id": None,
                    "prediction_index": prediction_index,
                    "code": "invalid_prediction",
                    "message": "Each prediction must be a mapping.",
                }
            )
            continue

        image_id_value = raw_prediction.get("image_id")
        try:
            image_id = int(image_id_value)
        except Exception:
            image_id = -1

        try:
            if image_id not in dataset.images_by_id:
                raise ValueError(f"Unknown image_id: {image_id_value}")
            if image_id not in selected_image_id_set:
                continue

            category_id = int(raw_prediction["category_id"])
            if category_id not in category_ids:
                raise ValueError(f"Unknown category_id: {category_id}")

            image_record = dataset.images_by_id[image_id]
            image_width = int(image_record["width"])
            image_height = int(image_record["height"])
            if image_width <= 0 or image_height <= 0:
                raise ValueError("Image dimensions must be positive.")
            bbox = sanitize_coco_bbox(
                raw_prediction["bbox"],
                image_width=image_width,
                image_height=image_height,
            )
            score = float(raw_prediction["score"])
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("Prediction score must be finite and within [0, 1].")

            segmentation = None
            if raw_prediction.get("segmentation") is not None:
                segmentation = segmentation_to_coco_rle(
                    raw_prediction["segmentation"],
                    image_height=image_height,
                    image_width=image_width,
                )
            validated.append(
                build_prediction_entry(
                    image_id=image_id,
                    category_id=category_id,
                    score=score,
                    bbox=bbox,
                    segmentation=segmentation,
                )
            )
        except Exception as exc:
            issues_by_image[image_id].append(
                {
                    "image_id": image_id_value,
                    "prediction_index": prediction_index,
                    "code": "invalid_prediction",
                    "message": str(exc),
                }
            )

    return validated, dict(issues_by_image)


def load_predictions_json(
    path: Path | str,
    *,
    dataset: CocoDataset,
    selected_image_ids: Sequence[int],
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Load and validate an offline predictions file in one call."""

    return validate_prediction_payload(
        payload=load_prediction_payload(path),
        dataset=dataset,
        selected_image_ids=selected_image_ids,
    )


# Compatibility/readability alias.
load_and_validate_predictions = load_predictions_json


__all__ = [
    "extract_prediction_list",
    "load_and_validate_predictions",
    "load_prediction_payload",
    "load_predictions_json",
    "validate_prediction_payload",
]
