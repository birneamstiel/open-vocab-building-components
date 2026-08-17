"""Provider-independent rendering of canonical or COCO detections."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils

from reusevision.domain import DetectionPrediction

from .coco import segmentation_to_coco_rle


PredictionLike = Union[DetectionPrediction, Mapping[str, Any]]


def prediction_color(index: int) -> tuple[int, int, int]:
    palette = (
        (230, 57, 70),
        (29, 53, 87),
        (69, 123, 157),
        (42, 157, 143),
        (233, 196, 106),
        (244, 162, 97),
        (231, 111, 81),
        (118, 200, 147),
    )
    return palette[index % len(palette)]


def _prediction_segmentation(prediction: PredictionLike) -> Any:
    if isinstance(prediction, DetectionPrediction):
        return prediction.mask
    return prediction.get("segmentation")


def decode_prediction_mask(prediction: PredictionLike) -> Optional[np.ndarray]:
    """Decode a full-image prediction mask to a boolean array."""

    segmentation = _prediction_segmentation(prediction)
    if segmentation is None:
        return None
    if hasattr(segmentation, "size_hw"):
        image_height, image_width = segmentation.size_hw
    elif isinstance(segmentation, Mapping):
        size = segmentation.get("size")
        if (
            not isinstance(size, Sequence)
            or isinstance(size, (str, bytes))
            or len(size) != 2
        ):
            raise ValueError("Prediction segmentation has no valid image size.")
        image_height, image_width = int(size[0]), int(size[1])
    else:
        raise ValueError("Prediction segmentation must be a COCO RLE mask.")

    rle = segmentation_to_coco_rle(
        segmentation,
        image_height=int(image_height),
        image_width=int(image_width),
    )
    decoded = mask_utils.decode(rle)
    if decoded.ndim == 3:
        decoded = decoded[:, :, 0]
    return np.asarray(decoded, dtype=bool)


def build_visualization_issue(
    *,
    prediction: Optional[PredictionLike],
    prediction_index: Optional[int],
    code: str,
    message: str,
) -> dict[str, Any]:
    issue: dict[str, Any] = {"code": code, "message": message}
    if prediction_index is not None:
        issue["prediction_index"] = int(prediction_index)
    if isinstance(prediction, DetectionPrediction):
        issue["label"] = prediction.label
    elif prediction is not None and prediction.get("category_id") is not None:
        issue["category_id"] = int(prediction["category_id"])
    return issue


def _prediction_box_xyxy(prediction: PredictionLike) -> tuple[float, ...]:
    if isinstance(prediction, DetectionPrediction):
        return tuple(float(value) for value in prediction.bbox_xyxy)
    x, y, width, height = (float(value) for value in prediction["bbox"])
    return x, y, x + width, y + height


def _prediction_label(
    prediction: PredictionLike,
    category_id_to_name: Mapping[int, str],
) -> str:
    if isinstance(prediction, DetectionPrediction):
        return prediction.label
    category_id = int(prediction["category_id"])
    return category_id_to_name.get(category_id, str(category_id))


def _prediction_score(prediction: PredictionLike) -> float:
    if isinstance(prediction, DetectionPrediction):
        return float(prediction.confidence)
    return float(prediction["score"])


def render_detection_visualization(
    *,
    pil_image: Image.Image,
    predictions: Sequence[PredictionLike],
    category_id_to_name: Optional[Mapping[int, str]] = None,
    draw_labels: bool = True,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Render masks, boxes, and labels without writing an artifact."""

    names = category_id_to_name or {}
    base = pil_image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay_pixels = np.array(overlay, dtype=np.uint8)
    expected_mask_shape = (base.height, base.width)
    issues: list[dict[str, Any]] = []

    for index, prediction in enumerate(predictions):
        try:
            mask = decode_prediction_mask(prediction)
            if mask is not None and mask.shape != expected_mask_shape:
                raise ValueError(
                    f"Decoded mask shape {list(mask.shape)} does not match "
                    f"image shape {list(expected_mask_shape)}."
                )
        except Exception as exc:
            issues.append(
                build_visualization_issue(
                    prediction=prediction,
                    prediction_index=index,
                    code="invalid_visualization_mask",
                    message=str(exc),
                )
            )
            continue
        if mask is None:
            continue
        color = prediction_color(index)
        overlay_pixels[mask] = np.array(
            [color[0], color[1], color[2], 90],
            dtype=np.uint8,
        )

    composited = Image.alpha_composite(base, Image.fromarray(overlay_pixels))
    draw = ImageDraw.Draw(composited)
    for index, prediction in enumerate(predictions):
        try:
            x1, y1, x2, y2 = _prediction_box_xyxy(prediction)
            color = prediction_color(index)
            draw.rectangle(
                [x1, y1, x2, y2],
                outline=color + (255,),
                width=3,
            )
            if draw_labels:
                label = (
                    f"{_prediction_label(prediction, names)} "
                    f"{_prediction_score(prediction):.2f}"
                )
                draw.text(
                    (x1 + 2, max(0.0, y1 - 14)),
                    label,
                    fill=color + (255,),
                )
        except Exception as exc:
            issues.append(
                build_visualization_issue(
                    prediction=prediction,
                    prediction_index=index,
                    code="invalid_visualization_bbox",
                    message=str(exc),
                )
            )

    return composited.convert("RGB"), issues


def render_and_save_detection_visualization(
    *,
    pil_image: Image.Image,
    predictions: Sequence[PredictionLike],
    out_path: Path | str,
    category_id_to_name: Optional[Mapping[int, str]] = None,
    draw_labels: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Render detections and save the result at an explicitly supplied path."""

    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    rendered, issues = render_detection_visualization(
        pil_image=pil_image,
        predictions=predictions,
        category_id_to_name=category_id_to_name,
        draw_labels=draw_labels,
    )
    rendered.save(target_path)
    return str(target_path), issues


# Compatibility names retained while the root AP command is a shim.
render_and_save_ap_viz = render_and_save_detection_visualization
render_and_save_visualization = render_and_save_detection_visualization


__all__ = [
    "build_visualization_issue",
    "decode_prediction_mask",
    "prediction_color",
    "render_and_save_ap_viz",
    "render_and_save_detection_visualization",
    "render_and_save_visualization",
    "render_detection_visualization",
]
