"""SAM3 canonical detection adapter."""

from __future__ import annotations

import time
from pathlib import Path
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

from .runtime import Sam3Runtime, load_sam3_runtime, run_sam3_multiclass_inference


def normalize_sam3_response(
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
                    code="invalid_sam3_detection",
                    message=(
                        "SAM3 prediction arrays have inconsistent parallel lengths "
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
                raise ValueError("SAM3 bbox must contain normalized [x, y, width, height].")
            x, y, box_width, box_height = [float(value) for value in raw_bbox]
            xmin = max(0.0, min(float(width), x * width))
            ymin = max(0.0, min(float(height), y * height))
            xmax = max(xmin, min(float(width), (x + box_width) * width))
            ymax = max(ymin, min(float(height), (y + box_height) * height))
            mask = None
            if include_masks:
                try:
                    if index >= len(masks) or masks[index] is None:
                        raise ValueError("SAM3 segmentation mask is missing.")
                    mask_counts = masks[index]
                    if isinstance(mask_counts, bytes):
                        mask_counts = mask_counts.decode("utf-8")
                    mask = SegmentationMask(
                        size_hw=(height, width),
                        counts=mask_counts,
                    )
                except Exception as exc:
                    issues.append(
                        InferenceIssue(
                            code="invalid_sam3_mask",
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
                    code="invalid_sam3_detection",
                    message=str(exc),
                    label=label,
                    index=index,
                )
            )
    return tuple(predictions), tuple(issues)


class Sam3DetectionProvider:
    def __init__(
        self,
        *,
        runtime: Optional[Sam3Runtime] = None,
        checkpoint_path: Optional[str | Path] = None,
        confidence_threshold: float = 0.3,
        device: Optional[str] = None,
    ) -> None:
        self._runtime = runtime
        self.checkpoint_path = checkpoint_path
        self.confidence_threshold = float(confidence_threshold)
        self.device = device

    @property
    def runtime(self) -> Sam3Runtime:
        if self._runtime is None:
            self._runtime = load_sam3_runtime(
                checkpoint_path=self.checkpoint_path,
                threshold=self.confidence_threshold,
                device=self.device,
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
        model_name = (
            str(self.checkpoint_path)
            if self.checkpoint_path is not None
            else "sam3"
        )
        if not labels:
            return DetectionResult(
                predictions=(),
                metadata=InferenceMetadata(
                    provider="sam3",
                    model=model_name,
                    input_size_wh=pil_image.size,
                    extra={"confidence_threshold": self.confidence_threshold},
                ),
                raw_response={
                    "orig_img_h": pil_image.height,
                    "orig_img_w": pil_image.width,
                    "pred_boxes": [],
                    "pred_masks": [],
                    "pred_scores": [],
                    "pred_labels": [],
                },
            )

        started = time.perf_counter()
        serialized = run_sam3_multiclass_inference(
            pil_image,
            labels,
            self.runtime,
            threshold=self.confidence_threshold,
        )
        elapsed = time.perf_counter() - started
        predictions, issues = normalize_sam3_response(
            serialized,
            candidate_labels=labels,
            include_masks=include_masks,
        )
        runtime_checkpoint = self.runtime.checkpoint_path
        return DetectionResult(
            predictions=predictions,
            metadata=InferenceMetadata(
                provider="sam3",
                model=runtime_checkpoint or model_name,
                input_size_wh=pil_image.size,
                elapsed_seconds=elapsed,
                extra={
                    "confidence_threshold": self.confidence_threshold,
                    "device": str(self.runtime.device),
                },
            ),
            issues=issues,
            raw_response=serialized,
        )
