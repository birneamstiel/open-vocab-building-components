from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from PIL import Image

DEFAULT_YOLOE_MODEL = "yoloe-11l-seg.pt"
YOLOE_MODEL_ALIASES = {
    "s": "yoloe-11s-seg.pt",
    "small": "yoloe-11s-seg.pt",
    "m": "yoloe-11m-seg.pt",
    "medium": "yoloe-11m-seg.pt",
    "l": "yoloe-11l-seg.pt",
    "large": "yoloe-11l-seg.pt",
}


@dataclass
class YoloeRuntime:
    model: Any
    checkpoint_name: str
    threshold: float


def resolve_yoloe_model_name(model_name: Optional[str] = None) -> str:
    if model_name is None:
        return DEFAULT_YOLOE_MODEL

    normalized = model_name.strip().lower()
    if not normalized:
        return DEFAULT_YOLOE_MODEL
    return YOLOE_MODEL_ALIASES.get(normalized, model_name.strip())


def import_yoloe_class() -> type[Any]:
    try:
        from ultralytics import YOLOE
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Python dependency: ultralytics. Install project dependencies first."
        ) from exc
    return YOLOE


def load_yoloe_runtime(
    model_name: Optional[str] = None,
    threshold: float = 0.5,
) -> YoloeRuntime:
    yoloe_class = import_yoloe_class()
    resolved_model_name = resolve_yoloe_model_name(model_name)
    model = yoloe_class(resolved_model_name)
    return YoloeRuntime(
        model=model,
        checkpoint_name=resolved_model_name,
        threshold=threshold,
    )


def clamp_normalized_coordinate(value: float) -> float:
    return max(0.0, min(1000.0, value))


def normalize_xyxy_box(
    xyxy: Sequence[float],
    image_size_wh: tuple[int, int],
) -> dict[str, float]:
    width, height = image_size_wh
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {image_size_wh}")
    return {
        "xmin": clamp_normalized_coordinate(float(xyxy[0]) / width * 1000.0),
        "ymin": clamp_normalized_coordinate(float(xyxy[1]) / height * 1000.0),
        "xmax": clamp_normalized_coordinate(float(xyxy[2]) / width * 1000.0),
        "ymax": clamp_normalized_coordinate(float(xyxy[3]) / height * 1000.0),
    }


def normalize_xywh_box(
    xyxy: Sequence[float],
    image_size_wh: tuple[int, int],
) -> list[float]:
    width, height = image_size_wh
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {image_size_wh}")
    x1 = max(0.0, min(float(xyxy[0]), float(width)))
    y1 = max(0.0, min(float(xyxy[1]), float(height)))
    x2 = max(x1, min(float(xyxy[2]), float(width)))
    y2 = max(y1, min(float(xyxy[3]), float(height)))
    return [
        x1 / width,
        y1 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    ]


def encode_binary_mask(mask: Any) -> dict[str, Any]:
    import numpy as np
    import pycocotools.mask as mask_utils

    mask_array = np.asfortranarray(np.asarray(mask, dtype=np.uint8))
    rle = mask_utils.encode(mask_array)
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return {
        "size": [int(rle["size"][0]), int(rle["size"][1])],
        "counts": counts,
    }


def serialize_mask_polygon(mask_segment: Any) -> Optional[list[float]]:
    if mask_segment is None:
        return None

    coordinates = getattr(mask_segment, "tolist", lambda: mask_segment)()
    if not isinstance(coordinates, list) or not coordinates:
        return None

    flattened: list[float] = []
    for point in coordinates:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("YOLOE mask segment must contain [x, y] points.")
        flattened.extend([float(point[0]), float(point[1])])
    if len(flattened) < 6:
        return None
    return flattened


def lookup_label(
    names: Any,
    class_id: int,
    class_names: Sequence[str],
) -> str:
    if isinstance(names, Mapping):
        resolved = names.get(class_id)
        if resolved is not None:
            return str(resolved)
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        if 0 <= class_id < len(names):
            return str(names[class_id])
    if 0 <= class_id < len(class_names):
        return str(class_names[class_id])
    return str(class_id)


def serialize_yoloe_result(
    result: Any,
    class_names: Sequence[str],
    image_size_wh: tuple[int, int],
) -> dict[str, Any]:
    orig_width, orig_height = image_size_wh
    boxes = getattr(result, "boxes", None)
    names = getattr(result, "names", None)
    masks = getattr(result, "masks", None)
    detections = []
    pred_boxes = []
    pred_scores = []
    pred_labels = []
    pred_masks = []
    if boxes is None or getattr(boxes, "xyxy", None) is None:
        return {
            "orig_img_h": orig_height,
            "orig_img_w": orig_width,
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "pred_labels": pred_labels,
            "pred_masks": pred_masks,
            "detections": detections,
            "class_names": list(class_names),
        }

    xyxy_values = boxes.xyxy.detach().cpu().tolist()
    confidence_values = boxes.conf.detach().cpu().tolist()
    class_id_values = boxes.cls.detach().cpu().tolist()
    mask_segments = list(getattr(masks, "xy", [])) if masks is not None else []

    for index, (xyxy, confidence, class_id) in enumerate(
        zip(
            xyxy_values,
            confidence_values,
            class_id_values,
        )
    ):
        resolved_class_id = int(class_id)
        resolved_label = lookup_label(names, resolved_class_id, class_names)
        detections.append(
            {
                "label": resolved_label,
                "confidence": float(confidence),
                "box_2d": normalize_xyxy_box(xyxy, image_size_wh),
            }
        )
        pred_boxes.append(normalize_xywh_box(xyxy, image_size_wh))
        pred_scores.append(float(confidence))
        pred_labels.append(resolved_label)

        mask_polygon = None
        if index < len(mask_segments):
            mask_polygon = serialize_mask_polygon(mask_segments[index])
        pred_masks.append(mask_polygon)

    return {
        "orig_img_h": orig_height,
        "orig_img_w": orig_width,
        "pred_boxes": pred_boxes,
        "pred_scores": pred_scores,
        "pred_labels": pred_labels,
        "pred_masks": pred_masks,
        "detections": detections,
        "class_names": list(class_names),
    }


def run_yoloe_inference(
    image_path: Path | str,
    class_names: Sequence[str],
    runtime: YoloeRuntime,
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    resolved_image_path = Path(image_path).expanduser().resolve()
    with Image.open(resolved_image_path) as image:
        image_size_wh = image.convert("RGB").size
    if not class_names:
        empty_response = {"detections": [], "class_names": []}
        return {
            "serialized_response": empty_response,
            "detections": [],
            "input_image_size_wh": image_size_wh,
        }

    effective_threshold = runtime.threshold if threshold is None else threshold
    labels = list(class_names)
    runtime.model.set_classes(labels, runtime.model.get_text_pe(labels))
    results = runtime.model(source=str(resolved_image_path), conf=effective_threshold)

    if not results:
        serialized_response = {"detections": [], "class_names": labels}
        return {
            "serialized_response": serialized_response,
            "detections": [],
            "input_image_size_wh": image_size_wh,
        }
    serialized_response = serialize_yoloe_result(
        result=results[0],
        class_names=labels,
        image_size_wh=image_size_wh,
    )
    return {
        "serialized_response": serialized_response,
        "detections": serialized_response["detections"],
        "input_image_size_wh": image_size_wh,
    }
