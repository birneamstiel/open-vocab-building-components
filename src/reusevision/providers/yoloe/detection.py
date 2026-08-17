"""YOLOE canonical detection adapter."""

from __future__ import annotations

import time
from typing import Any, Mapping, Optional, Sequence

from reusevision.domain import (
    DetectionPrediction,
    DetectionResult,
    ImageInput,
    InferenceIssue,
    InferenceMetadata,
    SegmentationMask,
)
from reusevision.providers._images import load_rgb_image, normalize_candidate_labels

from .runtime import (
    YoloeRuntime,
    load_yoloe_runtime,
    resolve_yoloe_model_name,
    run_yoloe_inference,
)


def _polygon_to_mask(
    polygon: Sequence[float], *, image_size_wh: tuple[int, int]
) -> SegmentationMask:
    try:
        import pycocotools.mask as mask_utils
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Python dependency: pycocotools. Install the detection dependencies."
        ) from exc
    width, height = image_size_wh
    if len(polygon) < 6 or len(polygon) % 2:
        raise ValueError("YOLOE mask polygon must contain at least three points.")
    rles = mask_utils.frPyObjects([[float(value) for value in polygon]], height, width)
    rle = mask_utils.merge(rles) if isinstance(rles, list) else rles
    if float(mask_utils.area(rle)) <= 0.0:
        raise ValueError("YOLOE segmentation area must be positive.")
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return SegmentationMask(size_hw=(height, width), counts=counts)


def normalize_yoloe_response(
    serialized_response: Mapping[str, Any],
    *,
    candidate_labels: Sequence[str],
    include_masks: bool,
) -> tuple[tuple[DetectionPrediction, ...], tuple[InferenceIssue, ...]]:
    height = int(serialized_response["orig_img_h"])
    width = int(serialized_response["orig_img_w"])
    allowed_labels = set(candidate_labels)
    labels = list(serialized_response.get("pred_labels", []))
    scores = list(serialized_response.get("pred_scores", []))
    boxes = list(serialized_response.get("pred_boxes", []))
    masks = list(serialized_response.get("pred_masks", []))
    predictions: list[DetectionPrediction] = []
    issues: list[InferenceIssue] = []
    for index in range(max(len(labels), len(scores), len(boxes))):
        if index >= len(labels) or index >= len(scores) or index >= len(boxes):
            label = str(labels[index]) if index < len(labels) else None
            issues.append(
                InferenceIssue(
                    code="invalid_yoloe_detection",
                    message=(
                        "YOLOE prediction arrays have inconsistent parallel lengths "
                        f"(labels={len(labels)}, scores={len(scores)}, boxes={len(boxes)})."
                    ),
                    label=label,
                    index=index,
                )
            )
            continue
        raw_label, raw_score, raw_bbox = labels[index], scores[index], boxes[index]
        label = str(raw_label)
        try:
            if label not in allowed_labels:
                raise ValueError(f"Detection label is not in the allowed class set: {label}")
            if not isinstance(raw_bbox, Sequence) or len(raw_bbox) != 4:
                raise ValueError("YOLOE bbox must contain normalized [x, y, width, height].")
            x, y, box_width, box_height = [float(value) for value in raw_bbox]
            xmin = max(0.0, min(float(width), x * width))
            ymin = max(0.0, min(float(height), y * height))
            xmax = max(xmin, min(float(width), (x + box_width) * width))
            ymax = max(ymin, min(float(height), (y + box_height) * height))
            mask = None
            if include_masks:
                try:
                    if index >= len(masks) or masks[index] is None:
                        raise ValueError("YOLOE segmentation mask is missing.")
                    mask = _polygon_to_mask(
                        masks[index], image_size_wh=(width, height)
                    )
                except Exception as exc:
                    issues.append(
                        InferenceIssue(
                            code="invalid_yoloe_mask",
                            message=str(exc),
                            label=label,
                            index=index,
                        )
                    )
            predictions.append(
                DetectionPrediction(
                    label=label,
                    confidence=float(raw_score),
                    bbox_xyxy=(xmin, ymin, xmax, ymax),
                    mask=mask,
                    metadata={"native_index": index},
                )
            )
        except Exception as exc:
            issues.append(
                InferenceIssue(
                    code="invalid_yoloe_detection",
                    message=str(exc),
                    label=label,
                    index=index,
                )
            )
    return tuple(predictions), tuple(issues)


class YoloeDetectionProvider:
    def __init__(
        self,
        model_name: Optional[str] = None,
        *,
        runtime: Optional[YoloeRuntime] = None,
        confidence_threshold: float = 0.1,
    ) -> None:
        self.model_name = resolve_yoloe_model_name(model_name)
        self.confidence_threshold = float(confidence_threshold)
        self._runtime = runtime

    @property
    def runtime(self) -> YoloeRuntime:
        if self._runtime is None:
            self._runtime = load_yoloe_runtime(
                model_name=self.model_name,
                threshold=self.confidence_threshold,
            )
        return self._runtime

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
                    provider="yoloe",
                    model=self.model_name,
                    input_size_wh=pil_image.size,
                    extra={"confidence_threshold": self.confidence_threshold},
                ),
                raw_response={
                    "orig_img_h": pil_image.height,
                    "orig_img_w": pil_image.width,
                    "pred_boxes": [],
                    "pred_scores": [],
                    "pred_labels": [],
                    "pred_masks": [],
                    "class_names": [],
                },
            )
        started = time.perf_counter()
        serialized = run_yoloe_inference(
            pil_image,
            labels,
            self.runtime,
            threshold=self.confidence_threshold,
        )
        elapsed = time.perf_counter() - started
        predictions, issues = normalize_yoloe_response(
            serialized,
            candidate_labels=labels,
            include_masks=include_masks,
        )
        return DetectionResult(
            predictions=predictions,
            metadata=InferenceMetadata(
                provider="yoloe",
                model=self.runtime.checkpoint_name,
                input_size_wh=pil_image.size,
                elapsed_seconds=elapsed,
                extra={"confidence_threshold": self.confidence_threshold},
            ),
            issues=issues,
            raw_response=serialized,
        )
