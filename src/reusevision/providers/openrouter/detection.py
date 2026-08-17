"""OpenRouter bounding-box and instance-segmentation provider."""

from __future__ import annotations

import json
import time
from typing import Any, Literal, Mapping, Optional, Sequence

from reusevision.domain import (
    DetectionPrediction,
    DetectionResult,
    ImageInput,
    InferenceIssue,
    InferenceMetadata,
    ProviderResponseError,
    SegmentationMask,
)
from reusevision.providers._images import load_rgb_image, normalize_candidate_labels

from .client import (
    DEFAULT_REASONING_EFFORT,
    create_openrouter_client,
    create_structured_completion,
    extract_json_text,
    infer_model_config,
    normalize_reasoning_effort,
    token_usage_from_response,
)


DetectionPromptProfile = Literal["detection", "counting"]


def build_detection_response_format(
    classes: Sequence[str],
    *,
    include_segmentation: bool,
    profile: DetectionPromptProfile = "detection",
) -> dict[str, Any]:
    class_list = list(classes)
    properties: dict[str, Any] = {
        "label": {
            "type": "string",
            "enum": class_list,
            "description": "Exact class name from the allowed class list.",
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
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
    required = ["label", "confidence", "box_2d"]
    if include_segmentation:
        properties["segmentation"] = {
            "type": "object",
            "properties": {
                "polygons": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0, "maximum": 1000},
                        "minItems": 6,
                    },
                }
            },
            "required": ["polygons"],
            "additionalProperties": False,
        }
        required.append("segmentation")

    schema_name = "object_detections" if profile == "counting" else "coco_ap_detections"
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "detections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": properties,
                            "required": required,
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["detections"],
                "additionalProperties": False,
            },
        },
    }


def build_detection_prompt(
    classes: Sequence[str],
    *,
    include_segmentation: bool,
    profile: DetectionPromptProfile = "detection",
) -> str:
    class_list = ", ".join(classes)
    if profile == "counting":
        return (
            "You are assisting in counting building construction products. Carefully examine this image and detect all visible object instances, including small, "
            "distant, or partially visible ones.\n\n"
            "Requirements:\n"
            "- Use only the valid object classes listed below.\n"
            "- Bounding boxes must be as tight as possible.\n"
            "- Bounding boxes must be normalized to 0-1000.\n"
            "- If no objects are visible, return an empty detections list.\n\n"
            f"Valid object classes: {class_list}\n"
        )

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
    return prompt + f"\nValid object classes: {class_list}\n"


def parse_detection_response(response_text: str) -> dict[str, Any]:
    try:
        data = json.loads(extract_json_text(response_text))
    except json.JSONDecodeError as exc:
        raise ProviderResponseError("OpenRouter did not return valid JSON.") from exc
    if not isinstance(data, dict):
        raise ProviderResponseError(
            f"Expected a JSON object response, got {type(data).__name__}."
        )
    if not isinstance(data.get("detections"), list):
        raise ProviderResponseError("Structured output is missing a 'detections' list.")
    return data


def _box_to_absolute_xyxy(
    box: Mapping[str, Any], image_size_wh: tuple[int, int]
) -> tuple[float, float, float, float]:
    width, height = image_size_wh
    xmin = max(0.0, min(float(width), float(box["xmin"]) / 1000.0 * width))
    ymin = max(0.0, min(float(height), float(box["ymin"]) / 1000.0 * height))
    xmax = max(0.0, min(float(width), float(box["xmax"]) / 1000.0 * width))
    ymax = max(0.0, min(float(height), float(box["ymax"]) / 1000.0 * height))
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("Bounding box must have positive area.")
    return xmin, ymin, xmax, ymax


def _normalize_polygon_list(raw_polygons: Any) -> list[list[float]]:
    if not isinstance(raw_polygons, list):
        raise ValueError("Segmentation polygons must be a list.")
    if raw_polygons and all(isinstance(value, (int, float)) for value in raw_polygons):
        polygons = [raw_polygons]
    elif raw_polygons and all(
        isinstance(point, list)
        and len(point) == 2
        and all(isinstance(value, (int, float)) for value in point)
        for point in raw_polygons
    ):
        # Compatibility: Qwen emits one [x, y] pair per polygon list item.
        polygons = [[value for point in raw_polygons for value in point]]
    else:
        polygons = raw_polygons
    normalized: list[list[float]] = []
    for polygon in polygons:
        if not isinstance(polygon, list):
            raise ValueError("Each polygon must be a list of coordinates.")
        if len(polygon) < 6 or len(polygon) % 2:
            raise ValueError(
                "Each polygon must contain an even number of coordinates and at least 3 points."
            )
        normalized.append([float(value) for value in polygon])
    if not normalized:
        raise ValueError("At least one segmentation polygon is required.")
    return normalized


def _polygons_to_mask(
    raw_polygons: Any, image_size_wh: tuple[int, int]
) -> SegmentationMask:
    try:
        import pycocotools.mask as mask_utils
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Python dependency: pycocotools. Install the detection dependencies."
        ) from exc

    width, height = image_size_wh
    absolute_polygons: list[list[float]] = []
    for polygon in _normalize_polygon_list(raw_polygons):
        absolute_polygons.append(
            [
                max(0.0, min(float(width if index % 2 == 0 else height), value / 1000.0 * (width if index % 2 == 0 else height)))
                for index, value in enumerate(polygon)
            ]
        )
    rles = mask_utils.frPyObjects(absolute_polygons, height, width)
    rle = mask_utils.merge(rles) if isinstance(rles, list) else rles
    if float(mask_utils.area(rle)) <= 0.0:
        raise ValueError("Segmentation area must be positive.")
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return SegmentationMask(size_hw=(height, width), counts=counts)


def normalize_detections(
    response_json: Mapping[str, Any],
    *,
    image_size_wh: tuple[int, int],
    candidate_labels: Sequence[str],
    include_masks: bool,
) -> tuple[tuple[DetectionPrediction, ...], tuple[InferenceIssue, ...]]:
    allowed_labels = set(candidate_labels)
    predictions: list[DetectionPrediction] = []
    issues: list[InferenceIssue] = []
    for index, native in enumerate(response_json.get("detections", [])):
        label: Optional[str] = None
        try:
            if not isinstance(native, Mapping):
                raise ValueError("Each detection must be a JSON object.")
            label = str(native["label"])
            if label not in allowed_labels:
                raise ValueError(f"Detection label is not in the allowed class set: {label}")
            confidence = float(native["confidence"])
            bbox = _box_to_absolute_xyxy(native["box_2d"], image_size_wh)
            mask = None
            if include_masks:
                try:
                    segmentation = native.get("segmentation")
                    if not isinstance(segmentation, Mapping):
                        raise ValueError(
                            "Segmentation is missing a 'polygons' object."
                        )
                    mask = _polygons_to_mask(
                        segmentation.get("polygons"), image_size_wh
                    )
                except Exception as exc:
                    issues.append(
                        InferenceIssue(
                            code="invalid_openrouter_mask",
                            message=str(exc),
                            label=label,
                            index=index,
                        )
                    )
            predictions.append(
                DetectionPrediction(
                    label=label,
                    confidence=confidence,
                    bbox_xyxy=bbox,
                    mask=mask,
                    metadata={"native_index": index},
                )
            )
        except Exception as exc:
            issues.append(
                InferenceIssue(
                    code="invalid_openrouter_detection",
                    message=str(exc),
                    label=label,
                    index=index,
                )
            )
    return tuple(predictions), tuple(issues)


class OpenRouterDetectionProvider:
    """OpenRouter adapter implementing the canonical detection capability."""

    def __init__(
        self,
        model_name: str,
        *,
        client: Any = None,
        api_key: Optional[str] = None,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        prompt_profile: DetectionPromptProfile = "detection",
    ) -> None:
        if prompt_profile not in {"detection", "counting"}:
            raise ValueError("prompt_profile must be 'detection' or 'counting'.")
        self.model_config = infer_model_config(model_name)
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        self.prompt_profile = prompt_profile
        self._client = client
        self._api_key = api_key

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = create_openrouter_client(api_key=self._api_key)
        return self._client

    def predict_instances(
        self,
        image: ImageInput,
        candidate_labels: Sequence[str],
        *,
        include_masks: bool = False,
    ) -> DetectionResult:
        labels = normalize_candidate_labels(candidate_labels, require_nonempty=False)
        pil_image = load_rgb_image(image)
        if not labels:
            return DetectionResult(
                predictions=(),
                metadata=InferenceMetadata(
                    provider="openrouter",
                    model=self.model_config.openrouter_model,
                    input_size_wh=pil_image.size,
                    extra={"reasoning_effort": self.reasoning_effort},
                ),
                raw_response={"response_text": '{"detections": []}', "response_json": {"detections": []}},
            )

        profile: DetectionPromptProfile = (
            "detection" if include_masks else self.prompt_profile
        )
        started = time.perf_counter()
        response, content = create_structured_completion(
            client=self.client,
            model_config=self.model_config,
            image=pil_image,
            prompt=build_detection_prompt(
                labels,
                include_segmentation=include_masks,
                profile=profile,
            ),
            response_format=build_detection_response_format(
                labels,
                include_segmentation=include_masks,
                profile=profile,
            ),
            reasoning_effort=self.reasoning_effort,
        )
        elapsed = time.perf_counter() - started
        response_json = parse_detection_response(content)
        predictions, issues = normalize_detections(
            response_json,
            image_size_wh=pil_image.size,
            candidate_labels=labels,
            include_masks=include_masks,
        )
        return DetectionResult(
            predictions=predictions,
            metadata=InferenceMetadata(
                provider="openrouter",
                model=self.model_config.openrouter_model,
                input_size_wh=pil_image.size,
                elapsed_seconds=elapsed,
                token_usage=token_usage_from_response(response),
                extra={
                    "model_family": self.model_config.family,
                    "reasoning_effort": self.reasoning_effort,
                    "prompt_profile": profile,
                },
            ),
            issues=issues,
            raw_response={"response_text": content, "response_json": response_json},
        )
