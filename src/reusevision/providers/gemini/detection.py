"""Native Gemini bounding-box and instance-mask provider."""

from __future__ import annotations

import base64
import io
import json
import time
from typing import Any, Mapping, Optional, Sequence

from PIL import Image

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
    build_gemini_generation_config,
    create_gemini_client,
    normalize_gemini_model_name,
    resolve_gemini_reasoning_effort,
    token_usage_from_response,
)


DEFAULT_GEMINI_LONG_EDGE = 1000


def resize_preserving_aspect(image: Image.Image, long_edge: Optional[int]) -> Image.Image:
    if long_edge is None:
        return image
    width, height = image.size
    scale = float(long_edge) / float(max(width, height))
    if scale >= 1.0:
        return image
    return image.resize(
        (int(round(width * scale)), int(round(height * scale))),
        Image.Resampling.LANCZOS,
    )


def build_gemini_detection_prompt(
    classes: Sequence[str], *, include_segmentation: bool
) -> str:
    # Keep the original native-Gemini prompt verbatim. It intentionally asks
    # for masks even for bbox-only calls; changing it belongs in a later,
    # independently benchmarked behavior change.
    class_list = ", ".join(classes)
    return """
        Give the segmentation masks for following object classes only: {}.
        Output a JSON list of segmentation masks where each entry contains the 2D
        bounding box in the key "box_2d", the segmentation mask in key "mask", confidence between 0 and 1 and
        the original class label in the key "label". Only use the exactly the original labels. 
        """.format(class_list)


def normalize_gemini_box(box: Any) -> dict[str, float]:
    if isinstance(box, Mapping):
        return {
            "xmin": float(box["xmin"]),
            "ymin": float(box["ymin"]),
            "xmax": float(box["xmax"]),
            "ymax": float(box["ymax"]),
        }
    if isinstance(box, Sequence) and not isinstance(box, (str, bytes, bytearray)):
        values = list(box)
        if len(values) != 4:
            raise ValueError("Gemini box_2d list must contain exactly 4 values.")
        ymin, xmin, ymax, xmax = [float(value) for value in values]
        return {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax}
    raise ValueError("Gemini box_2d must be an object or a 4-item list.")


def parse_gemini_detection_response(response_text: str) -> dict[str, Any]:
    stripped = response_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ProviderResponseError("Gemini did not return valid JSON.") from exc
    if isinstance(parsed, list):
        parsed = {"detections": parsed}
    if not isinstance(parsed, dict):
        raise ProviderResponseError(
            f"Expected a JSON object response, got {type(parsed).__name__}."
        )
    detections = parsed.get("detections")
    if not isinstance(detections, list):
        raise ProviderResponseError("Gemini response is missing a 'detections' list.")
    normalized: list[dict[str, Any]] = []
    for detection in detections:
        if not isinstance(detection, Mapping):
            raise ProviderResponseError("Each Gemini detection must be an object.")
        normalized.append(dict(detection))
    return {**parsed, "detections": normalized}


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


def _decode_box_local_mask(
    mask_payload: str,
    *,
    bbox_xyxy: tuple[float, float, float, float],
    image_size_wh: tuple[int, int],
) -> SegmentationMask:
    try:
        import numpy as np
        import pycocotools.mask as mask_utils
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing numpy/pycocotools detection dependencies."
        ) from exc

    normalized = mask_payload.strip()
    if normalized.startswith("data:"):
        normalized = normalized.split(",", 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(normalized))) as image:
        mask_image = image.convert("L")

    width, height = image_size_wh
    xmin, ymin, xmax, ymax = bbox_xyxy
    x0 = max(0, min(width, int(np.floor(xmin))))
    y0 = max(0, min(height, int(np.floor(ymin))))
    x1 = max(x0 + 1, min(width, int(np.ceil(xmax))))
    y1 = max(y0 + 1, min(height, int(np.ceil(ymax))))
    mask_image = mask_image.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
    local_mask = np.asarray(mask_image, dtype=np.uint8) > 127
    if not np.any(local_mask):
        raise ValueError("Mask thresholded to empty.")
    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[y0:y1, x0:x1][local_mask] = 1
    encoded = mask_utils.encode(np.asfortranarray(full_mask))
    counts = encoded["counts"]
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
            label = str(native["label"])
            if label not in allowed_labels:
                raise ValueError(f"Detection label is not in the allowed class set: {label}")
            raw_confidence = native.get("confidence")
            confidence = 1.0 if raw_confidence is None else float(raw_confidence)
            normalized_box = normalize_gemini_box(native["box_2d"])
            bbox = _box_to_absolute_xyxy(normalized_box, image_size_wh)
            mask = None
            if include_masks:
                raw_mask = str(native.get("mask", "")).strip()
                if not raw_mask:
                    issues.append(
                        InferenceIssue(
                            code="invalid_gemini_mask",
                            message="Segmentation mask is missing.",
                            label=label,
                            index=index,
                        )
                    )
                else:
                    try:
                        mask = _decode_box_local_mask(
                            raw_mask,
                            bbox_xyxy=bbox,
                            image_size_wh=image_size_wh,
                        )
                    except Exception as exc:
                        issues.append(
                            InferenceIssue(
                                code="invalid_gemini_mask",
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
                    code="invalid_gemini_detection",
                    message=str(exc),
                    label=label,
                    index=index,
                )
            )
    return tuple(predictions), tuple(issues)


class GeminiDetectionProvider:
    def __init__(
        self,
        model_name: str,
        *,
        client: Any = None,
        api_key: Optional[str] = None,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        long_edge: Optional[int] = DEFAULT_GEMINI_LONG_EDGE,
    ) -> None:
        self.model_name = normalize_gemini_model_name(model_name)
        self.reasoning_effort = reasoning_effort
        self.long_edge = long_edge
        self._client = client
        self._api_key = api_key

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = create_gemini_client(api_key=self._api_key)
        return self._client

    def predict_instances(
        self,
        image: ImageInput,
        candidate_labels: Sequence[str],
        *,
        include_masks: bool = False,
    ) -> DetectionResult:
        labels = normalize_candidate_labels(candidate_labels, require_nonempty=False)
        original_image = load_rgb_image(image)
        effective_effort = resolve_gemini_reasoning_effort(
            self.model_name, self.reasoning_effort
        )
        if not labels:
            return DetectionResult(
                predictions=(),
                metadata=InferenceMetadata(
                    provider="gemini",
                    model=self.model_name,
                    input_size_wh=original_image.size,
                    extra={"reasoning_effort": effective_effort},
                ),
                raw_response={"response_text": "[]", "response_json": {"detections": []}},
            )

        input_image = resize_preserving_aspect(original_image, self.long_edge)
        started = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[
                build_gemini_detection_prompt(
                    labels, include_segmentation=include_masks
                ),
                input_image,
            ],
            config=build_gemini_generation_config(
                model_name=self.model_name,
                reasoning_effort=self.reasoning_effort,
            ),
        )
        elapsed = time.perf_counter() - started
        content = (getattr(response, "text", None) or "").strip()
        if not content:
            raise ProviderResponseError(
                "Native Gemini response did not contain text output."
            )
        response_json = parse_gemini_detection_response(content)
        predictions, issues = normalize_detections(
            response_json,
            image_size_wh=original_image.size,
            candidate_labels=labels,
            include_masks=include_masks,
        )
        return DetectionResult(
            predictions=predictions,
            metadata=InferenceMetadata(
                provider="gemini",
                model=self.model_name,
                input_size_wh=input_image.size,
                elapsed_seconds=elapsed,
                token_usage=token_usage_from_response(response),
                extra={
                    "reasoning_effort": effective_effort,
                    "original_image_size_wh": original_image.size,
                },
            ),
            issues=issues,
            raw_response={"response_text": content, "response_json": response_json},
        )
