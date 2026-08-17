"""Lazy YOLOE model loading and native-result serialization."""

from __future__ import annotations

from dataclasses import dataclass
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
            "Missing Python dependency: ultralytics. Install the YOLOE provider dependencies."
        ) from exc
    return YOLOE


def load_yoloe_runtime(
    model_name: Optional[str] = None, threshold: float = 0.5
) -> YoloeRuntime:
    resolved_model_name = resolve_yoloe_model_name(model_name)
    model = import_yoloe_class()(resolved_model_name)
    return YoloeRuntime(
        model=model,
        checkpoint_name=resolved_model_name,
        threshold=float(threshold),
    )


def _normalize_xywh_box(
    xyxy: Sequence[float], image_size_wh: tuple[int, int]
) -> list[float]:
    width, height = image_size_wh
    x1 = max(0.0, min(float(xyxy[0]), float(width)))
    y1 = max(0.0, min(float(xyxy[1]), float(height)))
    x2 = max(x1, min(float(xyxy[2]), float(width)))
    y2 = max(y1, min(float(xyxy[3]), float(height)))
    return [x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height]


def _serialize_mask_polygon(mask_segment: Any) -> Optional[list[float]]:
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
    return flattened if len(flattened) >= 6 else None


def _lookup_label(names: Any, class_id: int, class_names: Sequence[str]) -> str:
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
    width, height = image_size_wh
    serialized: dict[str, Any] = {
        "orig_img_h": height,
        "orig_img_w": width,
        "pred_boxes": [],
        "pred_scores": [],
        "pred_labels": [],
        "pred_masks": [],
        "class_names": list(class_names),
    }
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "xyxy", None) is None:
        return serialized
    names = getattr(result, "names", None)
    masks = getattr(result, "masks", None)
    mask_segments = list(getattr(masks, "xy", [])) if masks is not None else []
    for index, (xyxy, confidence, class_id) in enumerate(
        zip(
            boxes.xyxy.detach().cpu().tolist(),
            boxes.conf.detach().cpu().tolist(),
            boxes.cls.detach().cpu().tolist(),
        )
    ):
        serialized["pred_boxes"].append(_normalize_xywh_box(xyxy, image_size_wh))
        serialized["pred_scores"].append(float(confidence))
        serialized["pred_labels"].append(
            _lookup_label(names, int(class_id), class_names)
        )
        serialized["pred_masks"].append(
            _serialize_mask_polygon(mask_segments[index])
            if index < len(mask_segments)
            else None
        )
    return serialized


def run_yoloe_inference(
    image: Image.Image,
    class_names: Sequence[str],
    runtime: YoloeRuntime,
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    rgb_image = image.convert("RGB")
    labels = list(class_names)
    if not labels:
        return {
            "orig_img_h": rgb_image.height,
            "orig_img_w": rgb_image.width,
            "pred_boxes": [],
            "pred_scores": [],
            "pred_labels": [],
            "pred_masks": [],
            "class_names": [],
        }
    effective_threshold = runtime.threshold if threshold is None else float(threshold)
    runtime.model.set_classes(labels, runtime.model.get_text_pe(labels))
    results = runtime.model(source=rgb_image, conf=effective_threshold)
    if not results:
        return {
            "orig_img_h": rgb_image.height,
            "orig_img_w": rgb_image.width,
            "pred_boxes": [],
            "pred_scores": [],
            "pred_labels": [],
            "pred_masks": [],
            "class_names": labels,
        }
    return serialize_yoloe_result(results[0], labels, rgb_image.size)
