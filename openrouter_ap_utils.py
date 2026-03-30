from __future__ import annotations

import contextlib
import copy
import base64
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pycocotools.mask as mask_utils
import wandb
from openai import OpenAI
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from openrouter_counting_utils import (
    CocoDataset,
    DEFAULT_COUNTING_MODE,
    DEFAULT_REASONING_EFFORT,
    append_jsonl,
    create_openrouter_client,
    create_wandb_run,
    dataframe_to_wandb_table,
    extract_json_text,
    infer_model_config,
    log_wandb_metrics,
    log_wandb_output_artifact,
    make_run_dir,
    normalize_classes_mode,
    normalize_provider,
    normalize_reasoning_effort,
    pil_to_data_url,
    resize_preserving_aspect,
    resolve_effective_reasoning_effort,
    update_wandb_summary,
    write_json,
)
from gemini_inference import resolve_gemini_reasoning_effort, run_gemini_inference_on_image

if TYPE_CHECKING:
    from sam3_inference import Sam3Runtime
    from yoloe_inference import YoloeRuntime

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
ILR_PER_IMAGE_COLUMNS = (
    "num_gt_classes",
    "num_pred_classes_ilr",
    "num_recovered_gt_classes",
    "image_level_recall",
    "image_level_recall_threshold",
)


def normalize_iou_types(iou_type: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(iou_type, str):
        normalized = iou_type.strip().lower()
        if normalized == "both":
            return list(VALID_IOU_TYPES)
        if normalized in VALID_IOU_TYPES:
            return [normalized]
        raise ValueError(
            f"Unsupported iou_type '{iou_type}'. Choose from: {', '.join(VALID_IOU_TYPE_ARGS)}."
        )

    resolved: List[str] = []
    for item in iou_type:
        normalized_item = item.strip().lower()
        if normalized_item not in VALID_IOU_TYPES:
            raise ValueError(
                f"Unsupported iou_type '{item}'. Choose from: {', '.join(VALID_IOU_TYPE_ARGS)}."
            )
        if normalized_item not in resolved:
            resolved.append(normalized_item)
    if not resolved:
        raise ValueError("At least one IoU type is required.")
    return resolved


def dataset_name_from_coco(dataset: CocoDataset) -> str:
    info = dataset.coco.get("info")
    if isinstance(info, Mapping):
        for key in ("dataset_name", "name", "description"):
            value = info.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return dataset.coco_json_path.stem


def category_name_to_id_map(dataset: CocoDataset) -> Dict[str, int]:
    return {
        str(category_name): int(category_id)
        for category_id, category_name in dataset.cat_id_to_name.items()
    }


def selected_category_ids(dataset: CocoDataset, image_ids: Sequence[int]) -> List[int]:
    selected_image_ids = {int(image_id) for image_id in image_ids}
    category_ids = {
        int(annotation["category_id"])
        for annotation in dataset.coco.get("annotations", [])
        if int(annotation["image_id"]) in selected_image_ids
    }
    return sorted(category_ids)


def gt_instance_counts_for_categories(
    dataset: CocoDataset,
    image_ids: Sequence[int],
) -> Dict[int, int]:
    selected_image_ids = {int(image_id) for image_id in image_ids}
    counts: Dict[int, int] = defaultdict(int)
    for annotation in dataset.coco.get("annotations", []):
        if int(annotation["image_id"]) in selected_image_ids:
            counts[int(annotation["category_id"])] += 1
    return dict(counts)


def build_ap_response_format(
    classes: Sequence[str],
    *,
    include_segmentation: bool,
) -> Dict[str, Any]:
    class_list = list(classes)
    polygon_schema = {
        "type": "array",
        "items": {"type": "number", "minimum": 0, "maximum": 1000},
        "minItems": 6,
    }
    detection_properties: Dict[str, Any] = {
        "label": {
            "type": "string",
            "enum": class_list,
            "description": "Exact class name from the allowed class list.",
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },
        "box_2d": {
            "type": "object",
            "properties": {
                "xmin": {"type": "number", "minimum": 0, "maximum": 1000},
                "ymin": {"type": "number", "minimum": 0, "maximum": 1000},
                "xmax": {"type": "number", "minimum": 0, "maximum": 1000},
                "ymax": {"type": "number", "minimum": 0, "maximum": 1000},
            },
            "required": ["xmin", "ymin", "xmax", "ymax"],
            "additionalProperties": False,
        },
    }
    required_fields = ["label", "confidence", "box_2d"]
    if include_segmentation:
        detection_properties["segmentation"] = {
            "type": "object",
            "properties": {
                "polygons": {
                    "type": "array",
                    "items": polygon_schema,
                }
            },
            "required": ["polygons"],
            "additionalProperties": False,
        }
        required_fields.append("segmentation")

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "coco_ap_detections",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "detections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": detection_properties,
                            "required": required_fields,
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["detections"],
                "additionalProperties": False,
            },
        },
    }


def build_ap_prompt(classes: Sequence[str], *, include_segmentation: bool) -> str:
    class_list = ", ".join(classes)
    prompt = (
        "Carefully examine this image and detect every visible object instance.\n\n"
        "Return detections only for the valid object classes listed below.\n"
        "Bounding boxes must be tight and normalized to the 0-1000 range.\n"
        "If there are no objects, return an empty detections list.\n"
    )
    if include_segmentation:
        prompt += (
            "For every detection, also return one or more polygon segmentations.\n"
            "Each polygon must be normalized to the 0-1000 range, tightly follow the visible object, "
            "and contain at least 3 points represented as [x1, y1, x2, y2, ...].\n"
        )
    prompt += f"\nValid object classes: {class_list}\n"
    return prompt


def parse_ap_response(response_text: str) -> Dict[str, Any]:
    data = json.loads(extract_json_text(response_text))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object response, got {type(data).__name__}.")
    detections = data.get("detections")
    if not isinstance(detections, list):
        raise ValueError("Structured output is missing a 'detections' list.")
    return data


def run_openrouter_ap_inference_on_image(
    pil_image: Image.Image,
    classes: Sequence[str],
    model_name: str,
    *,
    include_segmentation: bool,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    client: Optional[OpenAI] = None,
) -> Dict[str, Any]:
    model_config = infer_model_config(model_name)
    # resized_image = resize_preserving_aspect(pil_image, model_config.resize_long_edge)
    resized_image = pil_image
    prompt = build_ap_prompt(classes, include_segmentation=include_segmentation)
    response_format = build_ap_response_format(
        classes=classes,
        include_segmentation=include_segmentation,
    )
    image_data_url = pil_to_data_url(resized_image)
    openrouter_client = client or create_openrouter_client()
    normalized_reasoning_effort = normalize_reasoning_effort(reasoning_effort)

    response = openrouter_client.chat.completions.create(
        model=model_config.openrouter_model,
        temperature=model_config.temperature,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        response_format=response_format,
        extra_body={
            "reasoning": {
                "effort": normalized_reasoning_effort,
            }
        },
    )

    content = response.choices[0].message.content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The OpenRouter response did not contain a JSON text payload.")

    response_json = parse_ap_response(content)
    return {
        "response_text": content,
        "response_json": response_json,
        "input_image_size_wh": resized_image.size,
    }


def normalize_polygon_list(raw_polygons: Any) -> List[List[float]]:
    if not isinstance(raw_polygons, list):
        raise ValueError("Segmentation polygons must be a list.")
    if raw_polygons and all(isinstance(value, (int, float)) for value in raw_polygons):
        polygons = [raw_polygons]
    else:
        polygons = raw_polygons
    normalized: List[List[float]] = []
    for polygon in polygons:
        if not isinstance(polygon, list):
            raise ValueError("Each polygon must be a list of coordinates.")
        if len(polygon) < 6 or len(polygon) % 2 != 0:
            raise ValueError("Each polygon must contain an even number of coordinates and at least 3 points.")
        normalized.append([float(value) for value in polygon])
    return normalized


def normalized_polygons_to_absolute(
    polygons: Sequence[Sequence[float]],
    image_size_wh: Tuple[int, int],
) -> List[List[float]]:
    width, height = image_size_wh
    absolute: List[List[float]] = []
    for polygon in polygons:
        coordinates: List[float] = []
        for index, value in enumerate(polygon):
            if index % 2 == 0:
                coordinates.append(max(0.0, min(width, float(value) / 1000.0 * width)))
            else:
                coordinates.append(max(0.0, min(height, float(value) / 1000.0 * height)))
        absolute.append(coordinates)
    return absolute


def segmentation_to_coco_rle(
    segmentation: Any,
    *,
    image_height: int,
    image_width: int,
) -> Dict[str, Any]:
    if segmentation is None:
        raise ValueError("Segmentation is required.")

    if isinstance(segmentation, list):
        polygons = normalize_polygon_list(segmentation)
        rles = mask_utils.frPyObjects(polygons, image_height, image_width)
        rle = mask_utils.merge(rles) if isinstance(rles, list) else rles
    elif isinstance(segmentation, Mapping):
        if "counts" not in segmentation:
            raise ValueError("RLE segmentation is missing 'counts'.")
        if "size" in segmentation:
            size = segmentation["size"]
            if (
                not isinstance(size, Sequence)
                or len(size) != 2
            ):
                raise ValueError("RLE segmentation 'size' must contain [height, width].")
            rle = {
                "size": [int(size[0]), int(size[1])],
                "counts": segmentation["counts"],
            }
        else:
            rle = mask_utils.frPyObjects(
                {"size": [image_height, image_width], "counts": segmentation["counts"]},
                image_height,
                image_width,
            )
    else:
        raise ValueError("Unsupported segmentation type.")

    area = float(mask_utils.area(rle))
    if area <= 0:
        raise ValueError("Segmentation area must be positive.")
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return {
        "size": [int(rle["size"][0]), int(rle["size"][1])],
        "counts": counts,
    }


def validate_segmentation_image_size(
    segmentation: Mapping[str, Any],
    *,
    image_height: int,
    image_width: int,
    context: str,
) -> None:
    size = segmentation.get("size")
    if (
        not isinstance(size, Sequence)
        or len(size) != 2
    ):
        raise ValueError(f"{context} is missing a valid [height, width] size.")

    actual_height = int(size[0])
    actual_width = int(size[1])
    if actual_height != image_height or actual_width != image_width:
        raise ValueError(
            f"{context} size [{actual_height}, {actual_width}] does not match "
            f"image size [{image_height}, {image_width}]."
        )


def normalized_box_to_coco_bbox(
    box: Mapping[str, Any],
    image_size_wh: Tuple[int, int],
) -> List[float]:
    width, height = image_size_wh
    x1 = max(0.0, min(width, float(box["xmin"]) / 1000.0 * width))
    y1 = max(0.0, min(height, float(box["ymin"]) / 1000.0 * height))
    x2 = max(0.0, min(width, float(box["xmax"]) / 1000.0 * width))
    y2 = max(0.0, min(height, float(box["ymax"]) / 1000.0 * height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive area.")
    return [x1, y1, x2 - x1, y2 - y1]


def sanitize_coco_bbox(
    bbox: Sequence[Any],
    *,
    image_width: int,
    image_height: int,
) -> List[float]:
    if len(bbox) != 4:
        raise ValueError("COCO bbox must contain 4 values.")
    x, y, width, height = [float(value) for value in bbox]
    if width < 0 or height < 0:
        raise ValueError("COCO bbox width and height must be non-negative.")
    x1 = max(0.0, min(float(image_width), x))
    y1 = max(0.0, min(float(image_height), y))
    x2 = max(x1, min(float(image_width), x + width))
    y2 = max(y1, min(float(image_height), y + height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive area.")
    return [x1, y1, x2 - x1, y2 - y1]


def build_prediction_entry(
    *,
    image_id: int,
    category_id: int,
    score: float,
    bbox: Sequence[float],
    segmentation: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    prediction = {
        "image_id": int(image_id),
        "category_id": int(category_id),
        "score": float(score),
        "bbox": [float(value) for value in bbox],
    }
    if segmentation is not None:
        prediction["segmentation"] = {
            "size": [int(segmentation["size"][0]), int(segmentation["size"][1])],
            "counts": segmentation["counts"],
        }
    return prediction


def openrouter_response_to_coco_predictions(
    *,
    response_json: Mapping[str, Any],
    image_id: int,
    image_size_wh: Tuple[int, int],
    cat_name_to_id: Mapping[str, int],
    include_segmentation: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    predictions: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    image_width, image_height = image_size_wh

    for detection in response_json.get("detections", []):
        try:
            label = str(detection["label"])
            category_id = cat_name_to_id[label]
            score = float(detection["confidence"])
            if not 0.0 <= score <= 1.0:
                raise ValueError("Confidence must be within [0, 1].")
            bbox = normalized_box_to_coco_bbox(detection["box_2d"], image_size_wh)
            segmentation = None
            if include_segmentation:
                raw_segmentation = detection.get("segmentation")
                polygons = normalize_polygon_list(raw_segmentation["polygons"])
                absolute_polygons = normalized_polygons_to_absolute(
                    polygons,
                    image_size_wh=image_size_wh,
                )
                segmentation = segmentation_to_coco_rle(
                    absolute_polygons,
                    image_height=image_height,
                    image_width=image_width,
                )
            predictions.append(
                build_prediction_entry(
                    image_id=image_id,
                    category_id=category_id,
                    score=score,
                    bbox=bbox,
                    segmentation=segmentation,
                )
            )
        except Exception as exc:
            issues.append(
                {
                    "image_id": image_id,
                    "label": detection.get("label"),
                    "code": "invalid_openrouter_detection",
                    "message": str(exc),
                }
            )
    return predictions, issues


def decode_base64_mask_image(mask_payload: str) -> Image.Image:
    normalized = mask_payload.strip()
    if normalized.startswith("data:"):
        normalized = normalized.split(",", 1)[1]
    mask_bytes = base64.b64decode(normalized)
    with Image.open(io.BytesIO(mask_bytes)) as mask_image:
        return mask_image.convert("L")


def normalized_box_to_absolute_xyxy(
    box: Mapping[str, Any],
    image_size_wh: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    x, y, width, height = normalized_box_to_coco_bbox(box, image_size_wh)
    image_width, image_height = image_size_wh
    x0 = max(0, min(image_width, int(np.floor(x))))
    y0 = max(0, min(image_height, int(np.floor(y))))
    x1 = max(x0 + 1, min(image_width, int(np.ceil(x + width))))
    y1 = max(y0 + 1, min(image_height, int(np.ceil(y + height))))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Bounding box must have positive pixel area.")
    return x0, y0, x1, y1


def bbox_mask_to_coco_rle(
    mask_payload: str,
    *,
    box: Mapping[str, Any],
    image_size_wh: Tuple[int, int],
) -> Dict[str, Any]:
    x0, y0, x1, y1 = normalized_box_to_absolute_xyxy(box, image_size_wh)
    image_width, image_height = image_size_wh
    mask_image = decode_base64_mask_image(mask_payload)
    mask_image = mask_image.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
    mask_array = np.asarray(mask_image, dtype=np.uint8) > 127
    if not np.any(mask_array):
        raise ValueError("Mask thresholded to empty.")
    full_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    full_mask[y0:y1, x0:x1][mask_array] = 1
    encoded = mask_utils.encode(np.asfortranarray(full_mask))
    counts = encoded["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return {
        "size": [int(encoded["size"][0]), int(encoded["size"][1])],
        "counts": counts,
    }


def gemini_response_to_coco_predictions(
    *,
    response_json: Mapping[str, Any],
    image_id: int,
    image_size_wh: Tuple[int, int],
    cat_name_to_id: Mapping[str, int],
    include_segmentation: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    predictions: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []

    for detection in response_json.get("detections", []):
        try:
            label = str(detection["label"])
            category_id = cat_name_to_id[label]
            raw_score = detection.get("confidence")
            score = 1.0
            if raw_score:
                score = float(raw_score)
            if not 0.0 <= score <= 1.0:
                raise ValueError("Confidence must be within [0, 1].")
            bbox = normalized_box_to_coco_bbox(detection["box_2d"], image_size_wh)
            segmentation = None
            if include_segmentation:
                raw_mask = str(detection.get("mask", "")).strip()
                if not raw_mask:
                    issues.append(
                        {
                            "image_id": image_id,
                            "label": detection.get("label"),
                            "code": "invalid_gemini_mask",
                            "message": "Segmentation mask is missing.",
                        }
                    )
                else:
                    try:
                        segmentation = bbox_mask_to_coco_rle(
                            raw_mask,
                            box=detection["box_2d"],
                            image_size_wh=image_size_wh,
                        )
                    except Exception as exc:
                        issues.append(
                            {
                                "image_id": image_id,
                                "label": detection.get("label"),
                                "code": "invalid_gemini_mask",
                                "message": str(exc),
                            }
                        )
            predictions.append(
                build_prediction_entry(
                    image_id=image_id,
                    category_id=category_id,
                    score=score,
                    bbox=bbox,
                    segmentation=segmentation,
                )
            )
        except Exception as exc:
            issues.append(
                {
                    "image_id": image_id,
                    "label": detection.get("label"),
                    "code": "invalid_gemini_detection",
                    "message": str(exc),
                }
            )
    return predictions, issues


def sam3_response_to_coco_predictions(
    *,
    serialized_response: Mapping[str, Any],
    image_id: int,
    cat_name_to_id: Mapping[str, int],
    include_segmentation: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    predictions: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    image_height = int(serialized_response["orig_img_h"])
    image_width = int(serialized_response["orig_img_w"])

    for label, score, bbox, mask_counts in zip(
        serialized_response.get("pred_labels", []),
        serialized_response.get("pred_scores", []),
        serialized_response.get("pred_boxes", []),
        serialized_response.get("pred_masks", []),
    ):
        try:
            label_str = str(label)
            category_id = cat_name_to_id[label_str]
            x, y, width, height = [float(value) for value in bbox]
            coco_bbox = sanitize_coco_bbox(
                [
                    x * image_width,
                    y * image_height,
                    width * image_width,
                    height * image_height,
                ],
                image_width=image_width,
                image_height=image_height,
            )
            segmentation = None
            if include_segmentation:
                segmentation = segmentation_to_coco_rle(
                    {"size": [image_height, image_width], "counts": mask_counts},
                    image_height=image_height,
                    image_width=image_width,
                )
            predictions.append(
                build_prediction_entry(
                    image_id=image_id,
                    category_id=category_id,
                    score=float(score),
                    bbox=coco_bbox,
                    segmentation=segmentation,
                )
            )
        except Exception as exc:
            issues.append(
                {
                    "image_id": image_id,
                    "label": label,
                    "code": "invalid_sam3_detection",
                    "message": str(exc),
                }
            )
    return predictions, issues


def yoloe_response_to_coco_predictions(
    *,
    serialized_response: Mapping[str, Any],
    image_id: int,
    cat_name_to_id: Mapping[str, int],
    include_segmentation: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    predictions: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    image_height = int(serialized_response["orig_img_h"])
    image_width = int(serialized_response["orig_img_w"])

    pred_masks = list(serialized_response.get("pred_masks", []))
    for index, (label, score, bbox) in enumerate(
        zip(
            serialized_response.get("pred_labels", []),
            serialized_response.get("pred_scores", []),
            serialized_response.get("pred_boxes", []),
        )
    ):
        try:
            label_str = str(label)
            category_id = cat_name_to_id[label_str]
            x, y, width, height = [float(value) for value in bbox]
            coco_bbox = sanitize_coco_bbox(
                [
                    x * image_width,
                    y * image_height,
                    width * image_width,
                    height * image_height,
                ],
                image_width=image_width,
                image_height=image_height,
            )
            segmentation = None
            if include_segmentation:
                raw_mask = pred_masks[index] if index < len(pred_masks) else None
                if raw_mask is not None:
                    segmentation = segmentation_to_coco_rle(
                        raw_mask,
                        image_height=image_height,
                        image_width=image_width,
                    )
                    validate_segmentation_image_size(
                        segmentation,
                        image_height=image_height,
                        image_width=image_width,
                        context="YOLOE segmentation",
                    )
            predictions.append(
                build_prediction_entry(
                    image_id=image_id,
                    category_id=category_id,
                    score=float(score),
                    bbox=coco_bbox,
                    segmentation=segmentation,
                )
            )
        except Exception as exc:
            issues.append(
                {
                    "image_id": image_id,
                    "label": label,
                    "code": "invalid_yoloe_detection",
                    "message": str(exc),
                }
            )
    return predictions, issues


def prepare_predictions_for_iou_type(
    predictions: Iterable[Mapping[str, Any]],
    *,
    iou_type: str,
) -> List[Dict[str, Any]]:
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
                "segmentation": prediction["segmentation"],
            }
            for prediction in predictions
            if prediction.get("segmentation") is not None
        ]
    raise ValueError(f"Unsupported IoU type: {iou_type}")


def build_empty_coco_results(coco_gt: COCO) -> COCO:
    coco_dt = COCO()
    coco_dt.dataset = {
        "images": copy.deepcopy(coco_gt.dataset.get("images", [])),
        "categories": copy.deepcopy(coco_gt.dataset.get("categories", [])),
        "annotations": [],
    }
    coco_dt.createIndex()
    return coco_dt


def load_coco_results_safe(coco_gt: COCO, predictions: Sequence[Mapping[str, Any]]) -> COCO:
    if not predictions:
        return build_empty_coco_results(coco_gt)
    coco_gt.dataset.setdefault("info", {})
    coco_gt.dataset.setdefault("licenses", [])
    with contextlib.redirect_stdout(io.StringIO()):
        return coco_gt.loadRes(list(predictions))


def coco_eval_metric_value(stats: Sequence[float], metric_name: str) -> Optional[float]:
    metric_index = COCO_STAT_INDEX[metric_name]
    if metric_index >= len(stats):
        return None
    value = float(stats[metric_index])
    if value < 0:
        return None
    return value


def extract_coco_metrics(coco_eval: COCOeval) -> Dict[str, Optional[float]]:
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
) -> Dict[str, Any]:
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


def validate_prediction_payload(
    *,
    payload: Any,
    dataset: CocoDataset,
    selected_image_ids: Sequence[int],
) -> Tuple[List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    if isinstance(payload, Mapping):
        if "predictions" in payload:
            raw_predictions = payload["predictions"]
        elif "annotations" in payload:
            raw_predictions = payload["annotations"]
        else:
            raise ValueError("Predictions JSON must be a list or contain a 'predictions' key.")
    else:
        raw_predictions = payload
    if not isinstance(raw_predictions, list):
        raise ValueError("Predictions payload must be a list of detection dicts.")

    selected_image_id_set = {int(image_id) for image_id in selected_image_ids}
    category_ids = set(dataset.cat_id_to_name)
    validated: List[Dict[str, Any]] = []
    issues_by_image: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    for raw_prediction in raw_predictions:
        image_id_value = raw_prediction.get("image_id")
        try:
            image_id = int(image_id_value)
        except Exception:
            image_id = -1
        issue_target = image_id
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
            bbox = sanitize_coco_bbox(
                raw_prediction["bbox"],
                image_width=image_width,
                image_height=image_height,
            )
            score = float(raw_prediction["score"])
            if not 0.0 <= score <= 1.0:
                raise ValueError("Prediction score must be within [0, 1].")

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
            issues_by_image[issue_target].append(
                {
                    "image_id": image_id_value,
                    "code": "invalid_prediction",
                    "message": str(exc),
                }
            )
    return validated, dict(issues_by_image)


def build_ap_wandb_tables(
    per_image_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
) -> Dict[str, wandb.Table]:
    return {
        "tables/per_image_ap_summary": dataframe_to_wandb_table(per_image_df),
        "tables/per_class_ap": dataframe_to_wandb_table(per_class_df),
    }


def prediction_color(index: int) -> Tuple[int, int, int]:
    palette = [
        (230, 57, 70),
        (29, 53, 87),
        (69, 123, 157),
        (42, 157, 143),
        (233, 196, 106),
        (244, 162, 97),
        (231, 111, 81),
        (118, 200, 147),
    ]
    return palette[index % len(palette)]


def decode_prediction_mask(prediction: Mapping[str, Any]) -> Optional[np.ndarray]:
    segmentation = prediction.get("segmentation")
    if segmentation is None:
        return None
    if not isinstance(segmentation, Mapping):
        raise ValueError("Prediction segmentation must be a mapping.")
    decoded = mask_utils.decode(
        {
            "size": [int(segmentation["size"][0]), int(segmentation["size"][1])],
            "counts": segmentation["counts"],
        }
    )
    if decoded.ndim == 3:
        decoded = decoded[:, :, 0]
    return np.asarray(decoded, dtype=bool)


def build_visualization_issue(
    *,
    prediction: Optional[Mapping[str, Any]],
    prediction_index: Optional[int],
    code: str,
    message: str,
) -> Dict[str, Any]:
    issue: Dict[str, Any] = {
        "code": code,
        "message": message,
    }
    if prediction_index is not None:
        issue["prediction_index"] = int(prediction_index)
    if prediction is not None and prediction.get("category_id") is not None:
        issue["category_id"] = int(prediction["category_id"])
    return issue


def log_visualization_issues(
    *,
    image_id: int,
    file_name: Any,
    issues: Sequence[Mapping[str, Any]],
    category_id_to_name: Mapping[int, str],
) -> None:
    image_label = f"image_id={image_id}"
    if file_name:
        image_label += f" file_name={file_name}"

    for issue in issues:
        category_text = ""
        if issue.get("category_id") is not None:
            category_id = int(issue["category_id"])
            category_name = category_id_to_name.get(category_id, str(category_id))
            category_text = f" category={category_name}"
        prediction_text = ""
        if issue.get("prediction_index") is not None:
            prediction_text = f" prediction_index={int(issue['prediction_index'])}"
        tqdm.write(
            f"[warn] AP visualization issue for {image_label}{prediction_text}{category_text}: "
            f"{issue['code']}: {issue['message']}"
        )


def render_and_save_ap_viz(
    *,
    pil_image: Image.Image,
    predictions: Sequence[Mapping[str, Any]],
    category_id_to_name: Mapping[int, str],
    out_path: Union[Path, str],
    draw_labels: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    base = pil_image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay_pixels = np.array(overlay, dtype=np.uint8)
    expected_mask_shape = (base.height, base.width)
    viz_issues: List[Dict[str, Any]] = []

    for index, prediction in enumerate(predictions):
        try:
            mask = decode_prediction_mask(prediction)
            if mask is not None and mask.shape != expected_mask_shape:
                raise ValueError(
                    f"Decoded mask shape {list(mask.shape)} does not match "
                    f"image shape {list(expected_mask_shape)}."
                )
        except Exception as exc:
            viz_issues.append(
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
        overlay_pixels[mask] = np.array([color[0], color[1], color[2], 90], dtype=np.uint8)

    composited = Image.alpha_composite(base, Image.fromarray(overlay_pixels, mode="RGBA"))
    draw = ImageDraw.Draw(composited)

    for index, prediction in enumerate(predictions):
        color = prediction_color(index)
        x, y, width, height = [float(value) for value in prediction["bbox"]]
        draw.rectangle(
            [x, y, x + width, y + height],
            outline=color + (255,),
            width=3,
        )
        if draw_labels:
            category_name = category_id_to_name.get(
                int(prediction["category_id"]),
                str(prediction["category_id"]),
            )
            label = f"{category_name} {float(prediction['score']):.2f}"
            text_origin = (x + 2, max(0.0, y - 14))
            draw.text(text_origin, label, fill=color + (255,))

    composited.convert("RGB").save(target_path)
    return str(target_path), viz_issues


def build_per_class_metrics(
    *,
    coco_gt: COCO,
    dataset: CocoDataset,
    image_ids: Sequence[int],
    category_ids: Sequence[int],
    all_predictions: Sequence[Mapping[str, Any]],
    requested_iou_types: Sequence[str],
) -> pd.DataFrame:
    gt_counts = gt_instance_counts_for_categories(dataset, image_ids)
    rows: List[Dict[str, Any]] = []

    for category_id in category_ids:
        row: Dict[str, Any] = {
            "category_id": int(category_id),
            "category_name": dataset.cat_id_to_name.get(int(category_id), str(category_id)),
            "num_gt_instances": int(gt_counts.get(int(category_id), 0)),
            "bbox_AP50": None,
            "bbox_AP": None,
            "segm_AP50": None,
            "segm_AP": None,
        }
        if row["num_gt_instances"] > 0:
            for iou_type in requested_iou_types:
                predictions = prepare_predictions_for_iou_type(all_predictions, iou_type=iou_type)
                eval_result = run_coco_eval(
                    coco_gt=coco_gt,
                    predictions=predictions,
                    iou_type=iou_type,
                    image_ids=image_ids,
                    cat_ids=[int(category_id)],
                )
                metrics = eval_result["metrics"]
                row[f"{iou_type}_AP50"] = metrics["AP50"]
                row[f"{iou_type}_AP"] = metrics["AP"]
        rows.append(row)

    dataframe = pd.DataFrame(
        rows,
        columns=[
            "category_id",
            "category_name",
            "num_gt_instances",
            "bbox_AP50",
            "bbox_AP",
            "segm_AP50",
            "segm_AP",
        ],
    )
    if not dataframe.empty:
        dataframe = dataframe.sort_values(["category_name", "category_id"])
    return dataframe


def build_zero_hit_class_rate_metrics(
    per_class_df: pd.DataFrame,
    *,
    iou_type: str,
) -> Dict[str, Optional[float]]:
    ap50_column = f"{iou_type}_AP50"
    if ap50_column not in per_class_df.columns:
        raise ValueError(f"Per-class metrics are missing the required column: {ap50_column}")

    evaluated_rows = per_class_df.loc[
        pd.to_numeric(per_class_df.get("num_gt_instances"), errors="coerce").fillna(0) > 0
    ]
    total_classes = int(len(evaluated_rows))
    if total_classes == 0:
        return {
            "zero_hit_class_rate_50": None,
            "zero_hit_classes_50": 0,
            "hit_classes_50": 0,
            "evaluated_classes_50": 0,
        }

    ap50_values = pd.to_numeric(evaluated_rows[ap50_column], errors="coerce").fillna(0.0)
    zero_hit_classes = int(np.isclose(ap50_values, 0.0).sum())
    hit_classes = total_classes - zero_hit_classes
    return {
        "zero_hit_class_rate_50": zero_hit_classes / total_classes,
        "zero_hit_classes_50": zero_hit_classes,
        "hit_classes_50": hit_classes,
        "evaluated_classes_50": total_classes,
    }


def validate_probability_threshold(value: float, *, name: str) -> float:
    normalized = float(value)
    if not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be within [0.0, 1.0].")
    return normalized


def resolve_image_level_recall_threshold(
    *,
    image_level_recall_threshold: Optional[float],
    conf_threshold: Optional[float],
) -> float:
    if image_level_recall_threshold is not None:
        return validate_probability_threshold(
            image_level_recall_threshold,
            name="image_level_recall_threshold",
        )
    if conf_threshold is not None:
        return validate_probability_threshold(
            conf_threshold,
            name="conf_threshold",
        )
    return 0.0


def ground_truth_class_ids_for_image(dataset: CocoDataset, image_id: int) -> List[int]:
    category_ids = {
        int(annotation["category_id"])
        for annotation in dataset.ann_by_image_id.get(int(image_id), [])
        if int(annotation["category_id"]) in dataset.cat_id_to_name
    }
    return sorted(category_ids)


def predicted_class_ids_for_image(
    predictions: Sequence[Mapping[str, Any]],
    *,
    score_threshold: float,
) -> List[int]:
    category_ids = {
        int(prediction["category_id"])
        for prediction in predictions
        if float(prediction["score"]) >= score_threshold
    }
    return sorted(category_ids)


def build_image_level_recall_details(
    *,
    dataset: CocoDataset,
    image_id: int,
    predictions: Sequence[Mapping[str, Any]],
    score_threshold: float,
) -> Dict[str, Any]:
    gt_class_ids = ground_truth_class_ids_for_image(dataset, image_id)
    pred_class_ids = predicted_class_ids_for_image(
        predictions,
        score_threshold=score_threshold,
    )
    recovered_class_ids = sorted(set(gt_class_ids).intersection(pred_class_ids))
    num_gt_classes = len(gt_class_ids)
    image_level_recall = None
    if num_gt_classes > 0:
        image_level_recall = len(recovered_class_ids) / num_gt_classes

    def category_names(category_ids: Sequence[int]) -> List[str]:
        return [dataset.cat_id_to_name.get(int(category_id), str(category_id)) for category_id in category_ids]

    return {
        "num_gt_classes": num_gt_classes,
        "num_pred_classes_ilr": len(pred_class_ids),
        "num_recovered_gt_classes": len(recovered_class_ids),
        "image_level_recall": image_level_recall,
        "image_level_recall_threshold": score_threshold,
        "gt_class_ids": gt_class_ids,
        "pred_class_ids_ilr": pred_class_ids,
        "recovered_class_ids": recovered_class_ids,
        "gt_class_names": category_names(gt_class_ids),
        "pred_class_names_ilr": category_names(pred_class_ids),
        "recovered_class_names": category_names(recovered_class_ids),
    }


def build_image_level_recall_summary(
    per_image_rows: Sequence[Mapping[str, Any]],
    *,
    score_threshold: float,
) -> Dict[str, Any]:
    evaluated_rows = [
        row for row in per_image_rows
        if row.get("image_level_recall") is not None
    ]
    num_images = len(per_image_rows)
    num_images_with_gt_classes = len(evaluated_rows)
    if num_images_with_gt_classes == 0:
        return {
            "threshold": score_threshold,
            "mean": None,
            "num_images": num_images,
            "num_images_with_gt_classes": 0,
            "mean_num_gt_classes": None,
            "mean_num_pred_classes": None,
            "mean_num_recovered_gt_classes": None,
            "fully_recalled_images": 0,
            "fully_recalled_image_rate": None,
        }

    def mean_value(key: str) -> float:
        values = [float(row[key]) for row in evaluated_rows]
        return float(sum(values) / len(values))

    fully_recalled_images = int(
        sum(np.isclose(float(row["image_level_recall"]), 1.0) for row in evaluated_rows)
    )
    return {
        "threshold": score_threshold,
        "mean": mean_value("image_level_recall"),
        "num_images": num_images,
        "num_images_with_gt_classes": num_images_with_gt_classes,
        "mean_num_gt_classes": mean_value("num_gt_classes"),
        "mean_num_pred_classes": mean_value("num_pred_classes_ilr"),
        "mean_num_recovered_gt_classes": mean_value("num_recovered_gt_classes"),
        "fully_recalled_images": fully_recalled_images,
        "fully_recalled_image_rate": fully_recalled_images / num_images_with_gt_classes,
    }


def build_run_payload(
    *,
    dataset: CocoDataset,
    provider: str,
    model_name: str,
    wandb_project: str,
    run_dir: Path,
    command_mode: str,
    classes_mode: str,
    image_ids: Sequence[int],
    category_ids: Sequence[int],
    requested_iou_types: Sequence[str],
    conf_threshold: Optional[float],
    image_level_recall_threshold: float,
    reasoning_effort_requested: Optional[str],
    reasoning_effort_used: Optional[str],
    predictions_json: Optional[Union[Path, str]],
    summary_metrics: Mapping[str, Any],
    sam3_checkpoint: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "mode": command_mode,
        "provider": provider,
        "model_name": model_name,
        "wandb_project": wandb_project,
        "prediction_source": "file" if predictions_json is not None else "live",
        "predictions_json": str(Path(predictions_json).expanduser().resolve())
        if predictions_json is not None
        else None,
        "coco_json": str(dataset.coco_json_path),
        "dataset_name": dataset_name_from_coco(dataset),
        "num_images": len(image_ids),
        "num_categories": len(category_ids),
        "iou_type": list(requested_iou_types),
        "classes_mode": normalize_classes_mode(classes_mode),
        "image_ids": [int(image_id) for image_id in image_ids],
        "category_ids": [int(category_id) for category_id in category_ids],
        "conf_threshold": conf_threshold,
        "image_level_recall_threshold": image_level_recall_threshold,
        "reasoning_effort_requested": reasoning_effort_requested,
        "reasoning_effort_used": reasoning_effort_used,
    }
    if sam3_checkpoint is not None:
        payload["sam3_checkpoint"] = str(Path(sam3_checkpoint).expanduser().resolve())
    payload.update(summary_metrics)
    return payload


def create_ap_wandb_run(
    *,
    dataset: CocoDataset,
    provider: str,
    model_name: str,
    wandb_project: str,
    output_root: Union[Path, str],
    run_dir: Path,
    command_mode: str,
    classes_mode: str,
    conf_threshold: Optional[float],
    image_level_recall_threshold: float,
    max_images: Optional[int],
    image_name: Optional[str],
    requested_iou_types: Sequence[str],
    predictions_json: Optional[Union[Path, str]],
    reasoning_effort_used: Optional[str],
    sam3_checkpoint: Optional[Union[Path, str]],
) -> Any:
    wandb_run = create_wandb_run(
        command_mode=command_mode,
        dataset=dataset,
        model_name=model_name,
        wandb_project=wandb_project,
        provider=provider,
        counting_mode=DEFAULT_COUNTING_MODE,
        classes_mode=classes_mode,
        conf_threshold=conf_threshold,
        output_root=output_root,
        run_dir=run_dir,
        max_images=max_images,
        image_name=image_name,
        reasoning_effort_used=reasoning_effort_used,
        sam3_checkpoint=sam3_checkpoint,
    )
    wandb_run.config.update(
        {
            "iou_type": list(requested_iou_types),
            "image_level_recall_threshold": image_level_recall_threshold,
            "predictions_json": str(Path(predictions_json).expanduser().resolve())
            if predictions_json is not None
            else None,
        },
        allow_val_change=True,
    )
    return wandb_run


def build_empty_ap_live_result(
    *,
    image_path: Path,
    classes_for_prompt: Sequence[str],
    input_wh: Tuple[int, int],
) -> Dict[str, Any]:
    response_json = {"detections": []}
    return {
        "image_path": str(image_path),
        "classes_for_prompt": list(classes_for_prompt),
        "predictions": [],
        "issues": [],
        "response_text": json.dumps(response_json, ensure_ascii=False),
        "response_json": response_json,
        "input_wh": input_wh,
    }


def collect_live_predictions_for_image(
    *,
    dataset: CocoDataset,
    image_record: Mapping[str, Any],
    provider: str,
    model_name: str,
    classes_for_prompt: Sequence[str],
    requested_iou_types: Sequence[str],
    reasoning_effort: Optional[str],
    client: Optional[OpenAI],
    sam3_runtime: Optional[Sam3Runtime],
    yoloe_runtime: Optional[YoloeRuntime],
) -> Dict[str, Any]:
    image_id = int(image_record["id"])
    pil_image, image_path = dataset.load_pil_image(image_record)
    cat_name_to_id = category_name_to_id_map(dataset)
    include_segmentation = "segm" in requested_iou_types

    if not classes_for_prompt:
        return build_empty_ap_live_result(
            image_path=image_path,
            classes_for_prompt=classes_for_prompt,
            input_wh=pil_image.size,
        )

    if provider == "openrouter":
        inference = run_openrouter_ap_inference_on_image(
            pil_image=pil_image,
            classes=classes_for_prompt,
            model_name=model_name,
            include_segmentation=include_segmentation,
            reasoning_effort=reasoning_effort or DEFAULT_REASONING_EFFORT,
            client=client,
        )
        predictions, issues = openrouter_response_to_coco_predictions(
            response_json=inference["response_json"],
            image_id=image_id,
            image_size_wh=inference["input_image_size_wh"],
            cat_name_to_id=cat_name_to_id,
            include_segmentation=include_segmentation,
        )
        return {
            "image_path": str(image_path),
            "classes_for_prompt": classes_for_prompt,
            "predictions": predictions,
            "issues": issues,
            "response_text": inference["response_text"],
            "response_json": inference["response_json"],
            "input_wh": inference["input_image_size_wh"],
        }

    if provider == "gemini":
        inference = run_gemini_inference_on_image(
            pil_image=pil_image,
            classes=classes_for_prompt,
            model_name=model_name,
            include_segmentation=include_segmentation,
            reasoning_effort=reasoning_effort or DEFAULT_REASONING_EFFORT,
            client=client,
        )
        predictions, issues = gemini_response_to_coco_predictions(
            response_json=inference["response_json"],
            image_id=image_id,
            image_size_wh=inference["input_image_size_wh"],
            cat_name_to_id=cat_name_to_id,
            include_segmentation=include_segmentation,
        )
        return {
            "image_path": str(image_path),
            "classes_for_prompt": classes_for_prompt,
            "predictions": predictions,
            "issues": issues,
            "response_text": inference["response_text"],
            "response_json": inference["response_json"],
            "input_wh": inference["input_image_size_wh"],
        }

    if provider == "sam3":
        from sam3_inference import run_sam3_multiclass_inference

        if sam3_runtime is None:
            raise RuntimeError("SAM3 runtime is not initialized.")
        inference = run_sam3_multiclass_inference(
            image_path=image_path,
            class_names=classes_for_prompt,
            runtime=sam3_runtime,
        )
        predictions, issues = sam3_response_to_coco_predictions(
            serialized_response=inference["serialized_response"],
            image_id=image_id,
            cat_name_to_id=cat_name_to_id,
            include_segmentation=include_segmentation,
        )
        return {
            "image_path": str(image_path),
            "classes_for_prompt": classes_for_prompt,
            "predictions": predictions,
            "issues": issues,
            "response_text": json.dumps(inference["serialized_response"], ensure_ascii=False),
            "response_json": inference["serialized_response"],
            "input_wh": inference["input_image_size_wh"],
        }

    if provider != "yoloe":
        raise RuntimeError(f"Unsupported AP provider: {provider}")

    from yoloe_inference import run_yoloe_inference

    if yoloe_runtime is None:
        raise RuntimeError("YOLOE runtime is not initialized.")
    inference = run_yoloe_inference(
        image_path=image_path,
        class_names=classes_for_prompt,
        runtime=yoloe_runtime,
    )
    predictions, issues = yoloe_response_to_coco_predictions(
        serialized_response=inference["serialized_response"],
        image_id=image_id,
        cat_name_to_id=cat_name_to_id,
        include_segmentation=include_segmentation,
    )
    return {
        "image_path": str(image_path),
        "classes_for_prompt": classes_for_prompt,
        "predictions": predictions,
        "issues": issues,
        "response_text": json.dumps(inference["serialized_response"], ensure_ascii=False),
        "response_json": inference["serialized_response"],
        "input_wh": inference["input_image_size_wh"],
    }


def run_ap_evaluation(
    *,
    dataset: CocoDataset,
    model_name: str,
    wandb_project: str,
    output_root: Union[Path, str],
    provider: str,
    requested_iou_types: Sequence[str],
    command_mode: str,
    classes_mode: str,
    run_name: Optional[str] = None,
    conf_threshold: Optional[float] = None,
    image_level_recall_threshold: Optional[float] = None,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    predictions_json: Optional[Union[Path, str]] = None,
    max_images: Optional[int] = None,
    image_name: Optional[str] = None,
    image_id: Optional[int] = None,
    client: Optional[OpenAI] = None,
    sam3_runtime: Optional[Sam3Runtime] = None,
    yoloe_runtime: Optional[YoloeRuntime] = None,
    sam3_checkpoint: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    normalized_provider = normalize_provider(provider)
    normalized_iou_types = normalize_iou_types(requested_iou_types)
    normalized_classes_mode = normalize_classes_mode(classes_mode)
    requested_reasoning_effort = normalize_reasoning_effort(reasoning_effort)
    effective_reasoning_effort = resolve_effective_reasoning_effort(
        normalized_provider,
        requested_reasoning_effort,
    )
    resolved_image_level_recall_threshold = resolve_image_level_recall_threshold(
        image_level_recall_threshold=image_level_recall_threshold,
        conf_threshold=conf_threshold,
    )
    if normalized_provider == "gemini":
        effective_reasoning_effort = resolve_gemini_reasoning_effort(
            model_name,
            requested_reasoning_effort,
        )

    if image_name is not None or image_id is not None:
        image_record = dataset.get_image_record(image_id=image_id, file_name=image_name)
        selected_images = [image_record]
    else:
        selected_images = dataset.iter_images(max_images=max_images)

    selected_image_ids = [int(image["id"]) for image in selected_images]
    evaluated_classes = (
        dataset.classes_present_in_images(selected_image_ids)
        if normalized_classes_mode == "evaluated_images"
        else None
    )
    category_ids = selected_category_ids(dataset, selected_image_ids)
    run_dir = make_run_dir(output_root=output_root, run_name=run_name or model_name.replace("/", "__"))
    details_path = run_dir / "per_image_details.jsonl"
    summary_csv_path = run_dir / "per_image_summary.csv"
    predictions_path = run_dir / "predictions.json"
    summary_path = run_dir / "summary.json"
    per_class_path = run_dir / "per_class_ap.csv"
    run_json_path = run_dir / "run.json"

    wandb_run = create_ap_wandb_run(
        dataset=dataset,
        provider=normalized_provider,
        model_name=model_name,
        wandb_project=wandb_project,
        output_root=output_root,
        run_dir=run_dir,
        command_mode=command_mode,
        classes_mode=normalized_classes_mode,
        conf_threshold=conf_threshold,
        image_level_recall_threshold=resolved_image_level_recall_threshold,
        max_images=max_images,
        image_name=image_name,
        requested_iou_types=normalized_iou_types,
        predictions_json=predictions_json,
        reasoning_effort_used=effective_reasoning_effort,
        sam3_checkpoint=sam3_checkpoint,
    )

    all_predictions: List[Dict[str, Any]] = []
    per_image_rows: List[Dict[str, Any]] = []
    visualization_paths: List[Path] = []
    coco_gt = COCO(str(dataset.coco_json_path))

    try:
        if predictions_json is not None:
            predictions_path_input = Path(predictions_json).expanduser().resolve()
            with predictions_path_input.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            all_predictions, issues_by_image = validate_prediction_payload(
                payload=payload,
                dataset=dataset,
                selected_image_ids=selected_image_ids,
            )
            predictions_by_image: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for prediction in all_predictions:
                predictions_by_image[int(prediction["image_id"])].append(prediction)

            for image_record in selected_images:
                current_image_id = int(image_record["id"])
                current_predictions = predictions_by_image.get(current_image_id, [])
                image_issues = list(issues_by_image.get(current_image_id, []))
                viz_path_str = None
                viz_error = None
                try:
                    pil_image, _ = dataset.load_pil_image(image_record)
                    viz_name = (
                        f"{current_image_id}_"
                        f"{Path(str(image_record.get('file_name', 'image'))).name.replace('/', '_')}.png"
                    )
                    viz_path_str, viz_issues = render_and_save_ap_viz(
                        pil_image=pil_image,
                        predictions=current_predictions,
                        category_id_to_name=dataset.cat_id_to_name,
                        out_path=run_dir / "visualizations" / viz_name,
                    )
                    visualization_paths.append(Path(viz_path_str))
                    if viz_issues:
                        log_visualization_issues(
                            image_id=current_image_id,
                            file_name=image_record.get("file_name"),
                            issues=viz_issues,
                            category_id_to_name=dataset.cat_id_to_name,
                        )
                        image_issues.extend(viz_issues)
                except Exception as exc:
                    viz_error = repr(exc)
                    viz_issue = build_visualization_issue(
                        prediction=None,
                        prediction_index=None,
                        code="invalid_visualization",
                        message=str(exc),
                    )
                    image_issues.append(viz_issue)
                    log_visualization_issues(
                        image_id=current_image_id,
                        file_name=image_record.get("file_name"),
                        issues=[viz_issue],
                        category_id_to_name=dataset.cat_id_to_name,
                    )
                image_level_recall_details = build_image_level_recall_details(
                    dataset=dataset,
                    image_id=current_image_id,
                    predictions=current_predictions,
                    score_threshold=resolved_image_level_recall_threshold,
                )
                row = {
                    "image_id": current_image_id,
                    "file_name": image_record.get("file_name"),
                    "status": "ok",
                    "num_predictions": len(current_predictions),
                    "num_segm_predictions": sum(
                        1 for prediction in current_predictions if prediction.get("segmentation") is not None
                    ),
                    "num_issues": len(image_issues),
                    "prediction_source": "file",
                    "viz_path": viz_path_str,
                    "viz_error": viz_error,
                }
                row.update({
                    key: image_level_recall_details[key]
                    for key in ILR_PER_IMAGE_COLUMNS
                })
                per_image_rows.append(row)
                append_jsonl(
                    details_path,
                    {
                        **row,
                        "gt_class_ids": image_level_recall_details["gt_class_ids"],
                        "pred_class_ids_ilr": image_level_recall_details["pred_class_ids_ilr"],
                        "recovered_class_ids": image_level_recall_details["recovered_class_ids"],
                        "gt_class_names": image_level_recall_details["gt_class_names"],
                        "pred_class_names_ilr": image_level_recall_details["pred_class_names_ilr"],
                        "recovered_class_names": image_level_recall_details["recovered_class_names"],
                        "issues": image_issues,
                    },
                )
        else:
            iterator: Iterable[Mapping[str, Any]]
            if len(selected_images) == 1:
                iterator = selected_images
            else:
                iterator = tqdm(selected_images, desc="Evaluating AP images")

            for step_index, image_record in enumerate(iterator, start=1):
                current_image_id = int(image_record["id"])
                try:
                    classes_for_prompt, _ = dataset.select_classes_for_image(
                        current_image_id,
                        normalized_classes_mode,
                        evaluated_classes=evaluated_classes,
                    )
                    image_result = collect_live_predictions_for_image(
                        dataset=dataset,
                        image_record=image_record,
                        provider=normalized_provider,
                        model_name=model_name,
                        classes_for_prompt=classes_for_prompt,
                        requested_iou_types=normalized_iou_types,
                        reasoning_effort=requested_reasoning_effort,
                        client=client,
                        sam3_runtime=sam3_runtime,
                        yoloe_runtime=yoloe_runtime,
                    )
                    current_predictions = image_result["predictions"]
                    image_issues = list(image_result["issues"])
                    all_predictions.extend(current_predictions)
                    viz_path_str = None
                    viz_error = None
                    try:
                        pil_image, _ = dataset.load_pil_image(image_record)
                        viz_name = (
                            f"{current_image_id}_"
                            f"{Path(str(image_record.get('file_name', 'image'))).name.replace('/', '_')}.png"
                        )
                        viz_path_str, viz_issues = render_and_save_ap_viz(
                            pil_image=pil_image,
                            predictions=current_predictions,
                            category_id_to_name=dataset.cat_id_to_name,
                            out_path=run_dir / "visualizations" / viz_name,
                        )
                        visualization_paths.append(Path(viz_path_str))
                        if viz_issues:
                            log_visualization_issues(
                                image_id=current_image_id,
                                file_name=image_record.get("file_name"),
                                issues=viz_issues,
                                category_id_to_name=dataset.cat_id_to_name,
                            )
                            image_issues.extend(viz_issues)
                    except Exception as exc:
                        viz_error = repr(exc)
                        viz_issue = build_visualization_issue(
                            prediction=None,
                            prediction_index=None,
                            code="invalid_visualization",
                            message=str(exc),
                        )
                        image_issues.append(viz_issue)
                        log_visualization_issues(
                            image_id=current_image_id,
                            file_name=image_record.get("file_name"),
                            issues=[viz_issue],
                            category_id_to_name=dataset.cat_id_to_name,
                        )
                    image_level_recall_details = build_image_level_recall_details(
                        dataset=dataset,
                        image_id=current_image_id,
                        predictions=current_predictions,
                        score_threshold=resolved_image_level_recall_threshold,
                    )
                    row = {
                        "image_id": current_image_id,
                        "file_name": image_record.get("file_name"),
                        "status": "ok",
                        "num_predictions": len(current_predictions),
                        "num_segm_predictions": sum(
                            1 for prediction in current_predictions if prediction.get("segmentation") is not None
                        ),
                        "num_issues": len(image_issues),
                        "prediction_source": "live",
                        "viz_path": viz_path_str,
                        "viz_error": viz_error,
                    }
                    row.update({
                        key: image_level_recall_details[key]
                        for key in ILR_PER_IMAGE_COLUMNS
                    })
                    per_image_rows.append(row)
                    append_jsonl(
                        details_path,
                        {
                            **row,
                            "img_path": image_result["image_path"],
                            "classes_for_prompt": list(image_result["classes_for_prompt"]),
                            "issues": image_issues,
                            "response_text": image_result["response_text"],
                            "response_json": image_result["response_json"],
                            "input_wh": image_result["input_wh"],
                            "viz_path": viz_path_str,
                            "viz_error": viz_error,
                            "gt_class_ids": image_level_recall_details["gt_class_ids"],
                            "pred_class_ids_ilr": image_level_recall_details["pred_class_ids_ilr"],
                            "recovered_class_ids": image_level_recall_details["recovered_class_ids"],
                            "gt_class_names": image_level_recall_details["gt_class_names"],
                            "pred_class_names_ilr": image_level_recall_details["pred_class_names_ilr"],
                            "recovered_class_names": image_level_recall_details["recovered_class_names"],
                        },
                    )
                    log_wandb_metrics(
                        wandb_run,
                        {
                            "images_processed": step_index,
                            "num_predictions": row["num_predictions"],
                            "num_segm_predictions": row["num_segm_predictions"],
                            "image_level_recall": row["image_level_recall"],
                        },
                        prefix="per_image",
                        step=step_index,
                    )
                except FileNotFoundError as exc:
                    image_level_recall_details = build_image_level_recall_details(
                        dataset=dataset,
                        image_id=current_image_id,
                        predictions=[],
                        score_threshold=resolved_image_level_recall_threshold,
                    )
                    row = {
                        "image_id": current_image_id,
                        "file_name": image_record.get("file_name"),
                        "status": "missing_file",
                        "num_predictions": 0,
                        "num_segm_predictions": 0,
                        "num_issues": 1,
                        "prediction_source": "live",
                        "error": str(exc),
                    }
                    row.update({
                        key: image_level_recall_details[key]
                        for key in ILR_PER_IMAGE_COLUMNS
                    })
                    per_image_rows.append(row)
                    append_jsonl(
                        details_path,
                        {
                            **row,
                            "gt_class_ids": image_level_recall_details["gt_class_ids"],
                            "pred_class_ids_ilr": image_level_recall_details["pred_class_ids_ilr"],
                            "recovered_class_ids": image_level_recall_details["recovered_class_ids"],
                            "gt_class_names": image_level_recall_details["gt_class_names"],
                            "pred_class_names_ilr": image_level_recall_details["pred_class_names_ilr"],
                            "recovered_class_names": image_level_recall_details["recovered_class_names"],
                        },
                    )
                except Exception as exc:
                    if len(selected_images) == 1:
                        raise
                    image_level_recall_details = build_image_level_recall_details(
                        dataset=dataset,
                        image_id=current_image_id,
                        predictions=[],
                        score_threshold=resolved_image_level_recall_threshold,
                    )
                    row = {
                        "image_id": current_image_id,
                        "file_name": image_record.get("file_name"),
                        "status": "error",
                        "num_predictions": 0,
                        "num_segm_predictions": 0,
                        "num_issues": 1,
                        "prediction_source": "live",
                        "error": repr(exc),
                    }
                    row.update({
                        key: image_level_recall_details[key]
                        for key in ILR_PER_IMAGE_COLUMNS
                    })
                    per_image_rows.append(row)
                    append_jsonl(
                        details_path,
                        {
                            **row,
                            "gt_class_ids": image_level_recall_details["gt_class_ids"],
                            "pred_class_ids_ilr": image_level_recall_details["pred_class_ids_ilr"],
                            "recovered_class_ids": image_level_recall_details["recovered_class_ids"],
                            "gt_class_names": image_level_recall_details["gt_class_names"],
                            "pred_class_names_ilr": image_level_recall_details["pred_class_names_ilr"],
                            "recovered_class_names": image_level_recall_details["recovered_class_names"],
                        },
                    )

        per_image_df = pd.DataFrame(per_image_rows)
        if not per_image_df.empty:
            per_image_df = per_image_df.sort_values("image_id")
        per_image_df.to_csv(summary_csv_path, index=False)

        write_json(predictions_path, all_predictions)

        summary_payload: Dict[str, Any] = {
            "dataset_name": dataset_name_from_coco(dataset),
            "num_images": len(selected_image_ids),
            "num_categories": len(category_ids),
            "iou_type": list(normalized_iou_types),
            "image_level_recall": build_image_level_recall_summary(
                per_image_rows,
                score_threshold=resolved_image_level_recall_threshold,
            ),
        }
        for iou_type in VALID_IOU_TYPES:
            if iou_type in normalized_iou_types:
                predictions = prepare_predictions_for_iou_type(all_predictions, iou_type=iou_type)
                summary_payload[iou_type] = run_coco_eval(
                    coco_gt=coco_gt,
                    predictions=predictions,
                    iou_type=iou_type,
                    image_ids=selected_image_ids,
                )["metrics"]
            else:
                summary_payload[iou_type] = None

        per_class_df = build_per_class_metrics(
            coco_gt=coco_gt,
            dataset=dataset,
            image_ids=selected_image_ids,
            category_ids=category_ids,
            all_predictions=all_predictions,
            requested_iou_types=normalized_iou_types,
        )
        for iou_type in normalized_iou_types:
            if summary_payload.get(iou_type) is not None:
                summary_payload[iou_type].update(
                    build_zero_hit_class_rate_metrics(per_class_df, iou_type=iou_type)
                )
        per_class_df.to_csv(per_class_path, index=False)
        write_json(summary_path, summary_payload)

        run_payload = build_run_payload(
            dataset=dataset,
            provider=normalized_provider,
            model_name=model_name,
            wandb_project=wandb_project,
            run_dir=run_dir,
            command_mode=command_mode,
            classes_mode=normalized_classes_mode,
            image_ids=selected_image_ids,
            category_ids=category_ids,
            requested_iou_types=normalized_iou_types,
            conf_threshold=conf_threshold,
            image_level_recall_threshold=resolved_image_level_recall_threshold,
            reasoning_effort_requested=requested_reasoning_effort,
            reasoning_effort_used=effective_reasoning_effort,
            predictions_json=predictions_json,
            summary_metrics=summary_payload,
            sam3_checkpoint=sam3_checkpoint,
        )
        write_json(run_json_path, run_payload)

        update_wandb_summary(
            wandb_run,
            {
                "status": "ok",
                "dataset_name": summary_payload["dataset_name"],
                "num_images": summary_payload["num_images"],
                "num_categories": summary_payload["num_categories"],
            },
        )
        log_wandb_metrics(
            wandb_run,
            summary_payload["image_level_recall"],
            prefix="image_level_recall",
        )
        update_wandb_summary(
            wandb_run,
            summary_payload["image_level_recall"],
            prefix="image_level_recall",
        )
        for iou_type in normalized_iou_types:
            if summary_payload.get(iou_type):
                log_wandb_metrics(wandb_run, summary_payload[iou_type], prefix=iou_type)
                update_wandb_summary(wandb_run, summary_payload[iou_type], prefix=iou_type)

        for table_name, table in build_ap_wandb_tables(per_image_df, per_class_df).items():
            wandb_run.log({table_name: table})

        log_wandb_output_artifact(
            wandb_run,
            run_dir=run_dir,
            artifact_name=f"{run_dir.name}-outputs",
            include_paths=(
                run_json_path,
                summary_path,
                predictions_path,
                per_class_path,
                details_path,
                summary_csv_path,
                *visualization_paths,
            ),
        )

        return {
            "provider": normalized_provider,
            "model_name": model_name,
            "run_dir": str(run_dir),
            "summary": summary_payload,
            "per_class_df": per_class_df,
            "per_image_df": per_image_df,
        }
    except Exception:
        update_wandb_summary(wandb_run, {"status": "failed"})
        raise
    finally:
        wandb_run.finish()


def eval_one_image_ap(
    *,
    dataset: CocoDataset,
    model_name: str,
    wandb_project: str,
    output_root: Union[Path, str],
    image_name: Optional[str] = None,
    image_id: Optional[int] = None,
    classes_mode: str,
    run_name: Optional[str] = None,
    conf_threshold: Optional[float] = None,
    image_level_recall_threshold: Optional[float] = None,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    provider: str = "openrouter",
    requested_iou_types: Sequence[str] = VALID_IOU_TYPES,
    predictions_json: Optional[Union[Path, str]] = None,
    client: Optional[OpenAI] = None,
    sam3_runtime: Optional[Sam3Runtime] = None,
    yoloe_runtime: Optional[YoloeRuntime] = None,
    sam3_checkpoint: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    return run_ap_evaluation(
        dataset=dataset,
        model_name=model_name,
        wandb_project=wandb_project,
        output_root=output_root,
        provider=provider,
        requested_iou_types=requested_iou_types,
        command_mode="ap-eval-one",
        classes_mode=classes_mode,
        run_name=run_name,
        conf_threshold=conf_threshold,
        image_level_recall_threshold=image_level_recall_threshold,
        reasoning_effort=reasoning_effort,
        predictions_json=predictions_json,
        image_name=image_name,
        image_id=image_id,
        client=client,
        sam3_runtime=sam3_runtime,
        yoloe_runtime=yoloe_runtime,
        sam3_checkpoint=sam3_checkpoint,
    )


def eval_all_images_ap(
    *,
    dataset: CocoDataset,
    model_name: str,
    wandb_project: str,
    output_root: Union[Path, str],
    classes_mode: str,
    run_name: Optional[str] = None,
    max_images: Optional[int] = None,
    conf_threshold: Optional[float] = None,
    image_level_recall_threshold: Optional[float] = None,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    provider: str = "openrouter",
    requested_iou_types: Sequence[str] = VALID_IOU_TYPES,
    predictions_json: Optional[Union[Path, str]] = None,
    client: Optional[OpenAI] = None,
    sam3_runtime: Optional[Sam3Runtime] = None,
    yoloe_runtime: Optional[YoloeRuntime] = None,
    sam3_checkpoint: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    return run_ap_evaluation(
        dataset=dataset,
        model_name=model_name,
        wandb_project=wandb_project,
        output_root=output_root,
        provider=provider,
        requested_iou_types=requested_iou_types,
        command_mode="ap-eval-all",
        classes_mode=classes_mode,
        run_name=run_name,
        max_images=max_images,
        conf_threshold=conf_threshold,
        image_level_recall_threshold=image_level_recall_threshold,
        reasoning_effort=reasoning_effort,
        predictions_json=predictions_json,
        client=client,
        sam3_runtime=sam3_runtime,
        yoloe_runtime=yoloe_runtime,
        sam3_checkpoint=sam3_checkpoint,
    )
