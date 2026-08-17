"""Provider-independent quantity-estimation orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import pandas as pd
from PIL import Image

from reusevision.datasets import CocoDataset, normalize_classes_mode
from reusevision.domain import (
    CountResult,
    DetectionPrediction,
    DetectionResult,
    DirectCountProvider,
    DetectionProvider,
)

from .metrics import (
    COUNT_METRIC_COLUMNS,
    build_per_class_abs_error,
    compute_dataset_aggregate_summary,
    evaluate_counts,
    pred_counts_from_detections,
)


VALID_COUNTING_MODES = ("detect_then_count", "direct_count")
DEFAULT_COUNTING_MODE = "detect_then_count"

DirectCountCallable = Callable[[Image.Image, Sequence[str]], CountResult]
DetectionCallable = Callable[..., DetectionResult]
CountingCapability = (
    DirectCountProvider | DetectionProvider | DirectCountCallable | DetectionCallable
)


def normalize_counting_mode(counting_mode: Optional[str] = None) -> str:
    if counting_mode is None:
        return DEFAULT_COUNTING_MODE
    normalized = counting_mode.strip().lower()
    aliases = {
        "detect": "detect_then_count",
        "detection": "detect_then_count",
        "boxes": "detect_then_count",
        "direct": "direct_count",
        "count": "direct_count",
        "counts": "direct_count",
    }
    resolved = aliases.get(normalized, normalized)
    if resolved in VALID_COUNTING_MODES:
        return resolved
    raise ValueError(
        f"Unsupported counting mode '{counting_mode}'. "
        f"Choose from: {', '.join(VALID_COUNTING_MODES)}."
    )


@dataclass(frozen=True)
class CountingImageResult:
    """All task-layer information produced for one selected COCO record."""

    image_record: Mapping[str, Any]
    image_path: Optional[Path]
    status: str
    counting_mode: str
    classes_for_prompt: tuple[str, ...] = ()
    classes_for_evaluation: tuple[str, ...] = ()
    gt_counts: Mapping[str, int] = field(default_factory=dict)
    predicted_counts: Mapping[str, int] = field(default_factory=dict)
    summary: Mapping[str, Any] = field(default_factory=dict)
    class_metrics: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=COUNT_METRIC_COLUMNS),
        repr=False,
        compare=False,
    )
    detection_predictions: tuple[DetectionPrediction, ...] = ()
    inference_result: Optional[CountResult | DetectionResult] = field(
        default=None,
        repr=False,
        compare=False,
    )
    error: Optional[str] = None

    @property
    def image_id(self) -> int:
        return int(self.image_record["id"])

    @property
    def file_name(self) -> Optional[str]:
        value = self.image_record.get("file_name")
        return str(value) if value is not None else None

    @property
    def supports_spatial_output(self) -> bool:
        return self.counting_mode == "detect_then_count"

    # Compatibility aliases for consumers of the previous mapping results.
    @property
    def gt(self) -> Mapping[str, int]:
        return self.gt_counts

    @property
    def pred(self) -> Mapping[str, int]:
        return self.predicted_counts

    @property
    def df(self) -> pd.DataFrame:
        return self.class_metrics

    def summary_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "image_id": self.image_id,
            "file_name": self.file_name,
            "counting_mode": self.counting_mode,
            "status": self.status,
        }
        if self.status == "ok":
            row.update(self.summary)
        elif self.error is not None:
            row["error"] = self.error
        return row

    def detail(self) -> dict[str, Any]:
        """Return a reporter-friendly, provider-neutral detail payload."""

        return {
            **self.summary_row(),
            "img_path": str(self.image_path) if self.image_path is not None else None,
            "classes_for_prompt": list(self.classes_for_prompt),
            "classes_for_evaluation": list(self.classes_for_evaluation),
            "gt": dict(self.gt_counts),
            "pred": dict(self.predicted_counts),
            "supports_spatial_output": self.supports_spatial_output,
            "inference_metadata": (
                self.inference_result.metadata
                if self.inference_result is not None
                else None
            ),
            "inference_issues": (
                self.inference_result.issues
                if self.inference_result is not None
                else ()
            ),
            "raw_response": (
                self.inference_result.raw_response
                if self.inference_result is not None
                else None
            ),
        }


@dataclass(frozen=True)
class CountingEvaluationResult:
    """Task result consumed by local and remote reporters."""

    image_results: tuple[CountingImageResult, ...]
    summary_df: pd.DataFrame = field(repr=False, compare=False)
    per_class_df: pd.DataFrame = field(repr=False, compare=False)
    aggregate_summary: Mapping[str, Any]
    classes_mode: str
    counting_mode: str

    @property
    def results(self) -> tuple[CountingImageResult, ...]:
        return self.image_results


def _run_direct_count(
    capability: CountingCapability,
    image: Image.Image,
    candidate_labels: Sequence[str],
) -> CountResult:
    method = getattr(capability, "predict_counts", None)
    result = (
        method(image, candidate_labels)
        if callable(method)
        else capability(image, candidate_labels)  # type: ignore[operator]
    )
    if not isinstance(result, CountResult):
        raise TypeError(
            "Direct-count capability must return reusevision.domain.CountResult, "
            f"got {type(result).__name__}."
        )
    return result


def _run_detection(
    capability: CountingCapability,
    image: Image.Image,
    candidate_labels: Sequence[str],
) -> DetectionResult:
    method = getattr(capability, "predict_instances", None)
    result = (
        method(image, candidate_labels, include_masks=False)
        if callable(method)
        else capability(  # type: ignore[operator]
            image,
            candidate_labels,
            include_masks=False,
        )
    )
    if not isinstance(result, DetectionResult):
        raise TypeError(
            "Detection capability must return reusevision.domain.DetectionResult, "
            f"got {type(result).__name__}."
        )
    return result


def evaluate_counting_records(
    *,
    dataset: CocoDataset,
    records: Sequence[Mapping[str, Any]],
    capability: CountingCapability,
    classes_mode: str,
    counting_mode: str = DEFAULT_COUNTING_MODE,
    conf_threshold: Optional[float] = None,
    continue_on_error: bool = True,
) -> CountingEvaluationResult:
    """Evaluate one explicit record selection through a single shared loop.

    The caller selects one or many records before invoking this function. This
    keeps ``eval-one`` and ``eval-all`` as CLI selection concerns rather than
    separate evaluation implementations.
    """

    selected_records = tuple(records)
    normalized_classes_mode = normalize_classes_mode(classes_mode)
    normalized_counting_mode = normalize_counting_mode(counting_mode)
    evaluated_classes = (
        dataset.classes_present_in_images(
            [int(image_record["id"]) for image_record in selected_records]
        )
        if normalized_classes_mode == "evaluated_images"
        else None
    )

    image_results: list[CountingImageResult] = []
    successful_tables: list[pd.DataFrame] = []

    for image_record in selected_records:
        image_id = int(image_record["id"])
        classes_for_prompt, classes_for_evaluation = dataset.select_classes_for_image(
            image_id,
            normalized_classes_mode,
            evaluated_classes=evaluated_classes,
        )
        gt_counts = dataset.gt_counts_for_image(image_id)

        try:
            pil_image, image_path = dataset.load_pil_image(image_record)
        except FileNotFoundError as exc:
            if not continue_on_error:
                raise
            image_results.append(
                CountingImageResult(
                    image_record=image_record,
                    image_path=None,
                    status="missing_file",
                    counting_mode=normalized_counting_mode,
                    classes_for_prompt=tuple(classes_for_prompt),
                    classes_for_evaluation=tuple(classes_for_evaluation),
                    gt_counts=gt_counts,
                    error=str(exc),
                )
            )
            continue

        try:
            inference_result: Optional[CountResult | DetectionResult] = None
            detection_predictions: tuple[DetectionPrediction, ...] = ()
            if not classes_for_prompt:
                predicted_counts: dict[str, int] = {}
            elif normalized_counting_mode == "direct_count":
                count_result = _run_direct_count(
                    capability,
                    pil_image,
                    classes_for_prompt,
                )
                inference_result = count_result
                predicted_counts = dict(count_result.prediction.counts)
            else:
                detection_result = _run_detection(
                    capability,
                    pil_image,
                    classes_for_prompt,
                )
                inference_result = detection_result
                detection_predictions = tuple(detection_result.predictions)
                predicted_counts = pred_counts_from_detections(
                    detection_predictions,
                    conf_threshold=conf_threshold,
                )

            class_metrics, summary = evaluate_counts(
                gt_counts,
                predicted_counts,
                classes=classes_for_evaluation,
            )
            summary = {
                **summary,
                "counting_mode": normalized_counting_mode,
                "supports_spatial_output": (
                    normalized_counting_mode == "detect_then_count"
                ),
            }
            successful_tables.append(class_metrics)
            image_results.append(
                CountingImageResult(
                    image_record=image_record,
                    image_path=image_path,
                    status="ok",
                    counting_mode=normalized_counting_mode,
                    classes_for_prompt=tuple(classes_for_prompt),
                    classes_for_evaluation=tuple(classes_for_evaluation),
                    gt_counts=gt_counts,
                    predicted_counts=predicted_counts,
                    summary=summary,
                    class_metrics=class_metrics,
                    detection_predictions=detection_predictions,
                    inference_result=inference_result,
                )
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            image_results.append(
                CountingImageResult(
                    image_record=image_record,
                    image_path=image_path,
                    status="error",
                    counting_mode=normalized_counting_mode,
                    classes_for_prompt=tuple(classes_for_prompt),
                    classes_for_evaluation=tuple(classes_for_evaluation),
                    gt_counts=gt_counts,
                    error=repr(exc),
                )
            )

    summary_df = pd.DataFrame([result.summary_row() for result in image_results])
    per_class_df = build_per_class_abs_error(successful_tables)
    return CountingEvaluationResult(
        image_results=tuple(image_results),
        summary_df=summary_df,
        per_class_df=per_class_df,
        aggregate_summary=compute_dataset_aggregate_summary(summary_df),
        classes_mode=normalized_classes_mode,
        counting_mode=normalized_counting_mode,
    )


# Short composition-layer name.
evaluate = evaluate_counting_records
evaluate_records = evaluate_counting_records
evaluate_counting = evaluate_counting_records
