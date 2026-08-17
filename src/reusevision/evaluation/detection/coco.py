"""COCO conversion and evaluation for canonical detection predictions.

This module is deliberately backend agnostic. Providers return absolute
``xyxy`` boxes and full-image COCO RLE masks; this is the only place where
those values are converted to the ``xywh`` dictionaries consumed by
``pycocotools``.
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from reusevision.domain import DetectionPrediction, SegmentationMask


VALID_IOU_TYPES = ("bbox", "segm")
VALID_IOU_TYPE_ARGS = ("bbox", "segm", "both")
COCO_STAT_INDEX = {
    "AP": 0,
    "AP50": 1,
    "AP75": 2,
    "AP_small": 3,
    "AP_medium": 4,
    "AP_large": 5,
    "AR_1": 6,
    "AR_10": 7,
    "AR_100": 8,
}


def normalize_iou_types(iou_type: str | Sequence[str]) -> tuple[str, ...]:
    """Normalize ``bbox``, ``segm``, or the CLI shorthand ``both``."""

    if isinstance(iou_type, str):
        normalized = iou_type.strip().lower()
        if normalized == "both":
            return VALID_IOU_TYPES
        if normalized in VALID_IOU_TYPES:
            return (normalized,)
        raise ValueError(
            f"Unsupported iou_type '{iou_type}'. Choose from: "
            f"{', '.join(VALID_IOU_TYPE_ARGS)}."
        )

    resolved: list[str] = []
    for item in iou_type:
        normalized_item = str(item).strip().lower()
        if normalized_item not in VALID_IOU_TYPES:
            raise ValueError(
                f"Unsupported iou_type '{item}'. Choose from: "
                f"{', '.join(VALID_IOU_TYPE_ARGS)}."
            )
        if normalized_item not in resolved:
            resolved.append(normalized_item)
    if not resolved:
        raise ValueError("At least one IoU type is required.")
    return tuple(resolved)


def normalize_polygon_list(raw_polygons: Any) -> list[list[float]]:
    """Validate either one flat polygon or a list of COCO polygons."""

    if not isinstance(raw_polygons, list):
        raise ValueError("Segmentation polygons must be a list.")
    if raw_polygons and all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in raw_polygons
    ):
        polygons = [raw_polygons]
    else:
        polygons = raw_polygons

    normalized: list[list[float]] = []
    for polygon in polygons:
        if not isinstance(polygon, list):
            raise ValueError("Each polygon must be a list of coordinates.")
        if len(polygon) < 6 or len(polygon) % 2 != 0:
            raise ValueError(
                "Each polygon must contain an even number of coordinates "
                "and at least 3 points."
            )
        coordinates = [float(value) for value in polygon]
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("Polygon coordinates must be finite.")
        normalized.append(coordinates)
    if not normalized:
        raise ValueError("Segmentation must contain at least one polygon.")
    return normalized


def _json_compatible_rle(rle: Mapping[str, Any]) -> dict[str, Any]:
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    elif isinstance(counts, tuple):
        counts = list(counts)
    return {
        "size": [int(rle["size"][0]), int(rle["size"][1])],
        "counts": counts,
    }


def validate_segmentation_image_size(
    segmentation: Mapping[str, Any],
    *,
    image_height: int,
    image_width: int,
    context: str = "Segmentation",
) -> None:
    """Ensure an RLE is expressed in original-image coordinates."""

    size = segmentation.get("size")
    if (
        not isinstance(size, Sequence)
        or isinstance(size, (str, bytes))
        or len(size) != 2
    ):
        raise ValueError(f"{context} is missing a valid [height, width] size.")
    actual_height, actual_width = int(size[0]), int(size[1])
    if actual_height != image_height or actual_width != image_width:
        raise ValueError(
            f"{context} size [{actual_height}, {actual_width}] does not match "
            f"image size [{image_height}, {image_width}]."
        )


def segmentation_to_coco_rle(
    segmentation: Any,
    *,
    image_height: int,
    image_width: int,
) -> dict[str, Any]:
    """Normalize polygons or compressed/uncompressed RLE to COCO RLE.

    The resulting mapping is JSON-compatible and is guaranteed to match the
    original image size and describe a non-empty mask.
    """

    if image_height <= 0 or image_width <= 0:
        raise ValueError("Image dimensions must be positive.")
    if segmentation is None:
        raise ValueError("Segmentation is required.")

    if isinstance(segmentation, SegmentationMask):
        segmentation = segmentation.as_coco_rle(decode_bytes=False)

    if isinstance(segmentation, np.ndarray):
        if segmentation.ndim != 2:
            raise ValueError("A binary segmentation array must be two-dimensional.")
        if segmentation.shape != (image_height, image_width):
            raise ValueError(
                f"Segmentation shape {list(segmentation.shape)} does not match "
                f"image size [{image_height}, {image_width}]."
            )
        rle: Mapping[str, Any] = mask_utils.encode(
            np.asfortranarray(segmentation.astype(np.uint8))
        )
    elif isinstance(segmentation, list):
        polygons = normalize_polygon_list(segmentation)
        encoded = mask_utils.frPyObjects(polygons, image_height, image_width)
        rle = mask_utils.merge(encoded) if isinstance(encoded, list) else encoded
    elif isinstance(segmentation, Mapping):
        if "counts" not in segmentation:
            raise ValueError("RLE segmentation is missing 'counts'.")
        size = segmentation.get("size", [image_height, image_width])
        candidate = {
            "size": [int(size[0]), int(size[1])],
            "counts": segmentation["counts"],
        }
        validate_segmentation_image_size(
            candidate,
            image_height=image_height,
            image_width=image_width,
        )
        counts = candidate["counts"]
        if isinstance(counts, tuple):
            counts = list(counts)
        if isinstance(counts, list):
            rle = mask_utils.frPyObjects(
                {"size": candidate["size"], "counts": counts},
                image_height,
                image_width,
            )
        elif isinstance(counts, (str, bytes)):
            rle = {"size": candidate["size"], "counts": counts}
        else:
            raise ValueError(
                "RLE counts must be compressed text/bytes or an integer sequence."
            )
    else:
        raise ValueError("Unsupported segmentation type.")

    normalized = _json_compatible_rle(rle)
    validate_segmentation_image_size(
        normalized,
        image_height=image_height,
        image_width=image_width,
    )
    area = float(np.asarray(mask_utils.area(normalized)).reshape(-1)[0])
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError("Segmentation area must be positive.")
    return normalized


def sanitize_coco_bbox(
    bbox: Sequence[Any],
    *,
    image_width: int,
    image_height: int,
) -> list[float]:
    """Clip an absolute COCO ``xywh`` box to the image boundary."""

    if len(bbox) != 4:
        raise ValueError("COCO bbox must contain 4 values.")
    x, y, width, height = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        raise ValueError("COCO bbox values must be finite.")
    if width < 0.0 or height < 0.0:
        raise ValueError("COCO bbox width and height must be non-negative.")
    x1 = max(0.0, min(float(image_width), x))
    y1 = max(0.0, min(float(image_height), y))
    x2 = max(x1, min(float(image_width), x + width))
    y2 = max(y1, min(float(image_height), y + height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive area.")
    return [x1, y1, x2 - x1, y2 - y1]


def xyxy_to_coco_bbox(
    bbox_xyxy: Sequence[Any],
    *,
    image_width: int,
    image_height: int,
) -> list[float]:
    """Convert an absolute canonical ``xyxy`` box to clipped COCO ``xywh``."""

    if len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy must contain 4 values.")
    xmin, ymin, xmax, ymax = (float(value) for value in bbox_xyxy)
    if not all(math.isfinite(value) for value in (xmin, ymin, xmax, ymax)):
        raise ValueError("bbox_xyxy values must be finite.")
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("bbox_xyxy must have positive area.")
    return sanitize_coco_bbox(
        [xmin, ymin, xmax - xmin, ymax - ymin],
        image_width=image_width,
        image_height=image_height,
    )


def build_prediction_entry(
    *,
    image_id: int,
    category_id: int,
    score: float,
    bbox: Sequence[float],
    segmentation: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build the stable JSON-compatible COCO result representation."""

    prediction: dict[str, Any] = {
        "image_id": int(image_id),
        "category_id": int(category_id),
        "score": float(score),
        "bbox": [float(value) for value in bbox],
    }
    if segmentation is not None:
        prediction["segmentation"] = _json_compatible_rle(segmentation)
    return prediction


def detection_prediction_to_coco(
    prediction: DetectionPrediction,
    *,
    image_id: int,
    image_size_wh: tuple[int, int],
    category_name_to_id: Mapping[str, int],
    include_segmentation: bool = True,
) -> dict[str, Any]:
    """Convert one canonical prediction to a COCO result dictionary."""

    image_width, image_height = (int(value) for value in image_size_wh)
    try:
        category_id = int(category_name_to_id[prediction.label])
    except KeyError as exc:
        raise ValueError(f"Unknown detection label: {prediction.label}") from exc
    score = float(prediction.confidence)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Prediction score must be finite and within [0, 1].")
    bbox = xyxy_to_coco_bbox(
        prediction.bbox_xyxy,
        image_width=image_width,
        image_height=image_height,
    )
    segmentation = None
    if include_segmentation and prediction.mask is not None:
        segmentation = segmentation_to_coco_rle(
            prediction.mask,
            image_height=image_height,
            image_width=image_width,
        )
    return build_prediction_entry(
        image_id=image_id,
        category_id=category_id,
        score=score,
        bbox=bbox,
        segmentation=segmentation,
    )


def detection_predictions_to_coco(
    predictions: Iterable[DetectionPrediction],
    *,
    image_id: int,
    image_size_wh: tuple[int, int],
    category_name_to_id: Mapping[str, int],
    include_segmentation: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert predictions while retaining recoverable per-instance issues."""

    converted: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for index, prediction in enumerate(predictions):
        try:
            converted.append(
                detection_prediction_to_coco(
                    prediction,
                    image_id=image_id,
                    image_size_wh=image_size_wh,
                    category_name_to_id=category_name_to_id,
                    include_segmentation=include_segmentation,
                )
            )
        except Exception as exc:
            # A malformed mask must not remove a valid bbox from a run that
            # evaluates both representations.
            if include_segmentation and prediction.mask is not None:
                try:
                    bbox_only = detection_prediction_to_coco(
                        prediction,
                        image_id=image_id,
                        image_size_wh=image_size_wh,
                        category_name_to_id=category_name_to_id,
                        include_segmentation=False,
                    )
                except Exception:
                    bbox_only = None
                if bbox_only is not None:
                    converted.append(bbox_only)
                    issues.append(
                        {
                            "image_id": int(image_id),
                            "label": prediction.label,
                            "prediction_index": index,
                            "code": "invalid_segmentation",
                            "message": str(exc),
                        }
                    )
                    continue
            issues.append(
                {
                    "image_id": int(image_id),
                    "label": getattr(prediction, "label", None),
                    "prediction_index": index,
                    "code": "invalid_detection",
                    "message": str(exc),
                }
            )
    return converted, issues


def coco_prediction_to_detection(
    prediction: Mapping[str, Any],
    *,
    category_id_to_name: Mapping[int, str],
) -> DetectionPrediction:
    """Convert a validated offline COCO result to the canonical contract."""

    category_id = int(prediction["category_id"])
    try:
        label = str(category_id_to_name[category_id])
    except KeyError as exc:
        raise ValueError(f"Unknown category_id: {category_id}") from exc
    x, y, width, height = (float(value) for value in prediction["bbox"])
    mask = None
    raw_segmentation = prediction.get("segmentation")
    if raw_segmentation is not None:
        counts = raw_segmentation["counts"]
        if isinstance(counts, list):
            counts = tuple(int(value) for value in counts)
        mask = SegmentationMask(
            size_hw=(
                int(raw_segmentation["size"][0]),
                int(raw_segmentation["size"][1]),
            ),
            counts=counts,
        )
    return DetectionPrediction(
        label=label,
        confidence=float(prediction["score"]),
        bbox_xyxy=(x, y, x + width, y + height),
        mask=mask,
        metadata={
            "image_id": int(prediction["image_id"]),
            "category_id": category_id,
            "prediction_source": "file",
        },
    )


def prepare_predictions_for_iou_type(
    predictions: Iterable[Mapping[str, Any]],
    *,
    iou_type: str,
) -> list[dict[str, Any]]:
    """Project combined COCO predictions to bbox or segmentation results."""

    if iou_type == "bbox":
        return [
            {
                "image_id": int(prediction["image_id"]),
                "category_id": int(prediction["category_id"]),
                "score": float(prediction["score"]),
                "bbox": [float(value) for value in prediction["bbox"]],
            }
            for prediction in predictions
        ]
    if iou_type == "segm":
        return [
            {
                "image_id": int(prediction["image_id"]),
                "category_id": int(prediction["category_id"]),
                "score": float(prediction["score"]),
                "bbox": [float(value) for value in prediction["bbox"]],
                "segmentation": _json_compatible_rle(prediction["segmentation"]),
            }
            for prediction in predictions
            if prediction.get("segmentation") is not None
        ]
    raise ValueError(f"Unsupported IoU type: {iou_type}")


def build_coco_ground_truth(dataset: Mapping[str, Any]) -> COCO:
    """Build an indexed COCO object without rereading or mutating a source file."""

    coco_gt = COCO()
    coco_gt.dataset = copy.deepcopy(dict(dataset))
    coco_gt.dataset.setdefault("info", {})
    coco_gt.dataset.setdefault("licenses", [])
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
    return coco_gt


def build_empty_coco_results(coco_gt: COCO) -> COCO:
    coco_dt = COCO()
    coco_dt.dataset = {
        "images": copy.deepcopy(coco_gt.dataset.get("images", [])),
        "categories": copy.deepcopy(coco_gt.dataset.get("categories", [])),
        "annotations": [],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt.createIndex()
    return coco_dt


def load_coco_results_safe(
    coco_gt: COCO,
    predictions: Sequence[Mapping[str, Any]],
) -> COCO:
    if not predictions:
        return build_empty_coco_results(coco_gt)
    coco_gt.dataset.setdefault("info", {})
    coco_gt.dataset.setdefault("licenses", [])
    with contextlib.redirect_stdout(io.StringIO()):
        return coco_gt.loadRes(list(predictions))


def coco_eval_metric_value(
    stats: Sequence[float],
    metric_name: str,
) -> Optional[float]:
    metric_index = COCO_STAT_INDEX[metric_name]
    if metric_index >= len(stats):
        return None
    value = float(stats[metric_index])
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


def extract_coco_metrics(coco_eval: COCOeval) -> dict[str, Optional[float]]:
    return {
        metric_name: coco_eval_metric_value(coco_eval.stats, metric_name)
        for metric_name in COCO_STAT_INDEX
    }


def run_coco_eval(
    *,
    coco_gt: COCO,
    predictions: Sequence[Mapping[str, Any]],
    iou_type: str,
    image_ids: Sequence[int],
    cat_ids: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Run COCOeval quietly and expose both the evaluator and metric summary."""

    if iou_type not in VALID_IOU_TYPES:
        raise ValueError(f"Unsupported IoU type: {iou_type}")
    coco_dt = load_coco_results_safe(coco_gt, predictions)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType=iou_type)
    coco_eval.params.imgIds = [int(image_id) for image_id in image_ids]
    if cat_ids is not None:
        coco_eval.params.catIds = [int(cat_id) for cat_id in cat_ids]
    with contextlib.redirect_stdout(io.StringIO()):
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    return {
        "coco_eval": coco_eval,
        "metrics": extract_coco_metrics(coco_eval),
    }


# Explicit aliases that make call sites read naturally.
prediction_to_coco = detection_prediction_to_coco
predictions_to_coco = detection_predictions_to_coco


__all__ = [
    "COCO_STAT_INDEX",
    "VALID_IOU_TYPE_ARGS",
    "VALID_IOU_TYPES",
    "build_coco_ground_truth",
    "build_empty_coco_results",
    "build_prediction_entry",
    "coco_eval_metric_value",
    "coco_prediction_to_detection",
    "detection_prediction_to_coco",
    "detection_predictions_to_coco",
    "extract_coco_metrics",
    "load_coco_results_safe",
    "normalize_iou_types",
    "normalize_polygon_list",
    "prediction_to_coco",
    "predictions_to_coco",
    "prepare_predictions_for_iou_type",
    "run_coco_eval",
    "sanitize_coco_bbox",
    "segmentation_to_coco_rle",
    "validate_segmentation_image_size",
    "xyxy_to_coco_bbox",
]
