"""Provider-independent zero-shot classification orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import pandas as pd
from PIL import Image

from reusevision.datasets import (
    ClassificationClassCatalog,
    ClassificationDataset,
    ClassificationImageRecord,
)
from reusevision.domain import (
    ClassificationPrediction,
    ClassificationProvider,
    ClassificationResult,
)

from .metrics import (
    build_per_class_df,
    build_summary_df,
    compute_aggregate_summary,
)


ClassificationCallable = Callable[..., ClassificationResult]
ClassificationCapability = ClassificationProvider | ClassificationCallable


@dataclass(frozen=True)
class EvaluatedClassificationPrediction:
    """A provider prediction mapped into the dataset's canonical label space."""

    rank: int
    candidate_label: str
    label: str
    display_label: str
    score: float
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "candidate_label": self.candidate_label,
            "label": self.label,
            "display_label": self.display_label,
            "score": self.score,
        }


@dataclass(frozen=True)
class ClassificationImageResult:
    record: ClassificationImageRecord
    status: str
    top_k: int
    predictions: tuple[EvaluatedClassificationPrediction, ...] = ()
    topk_predictions: tuple[EvaluatedClassificationPrediction, ...] = ()
    pred_top1: Optional[str] = None
    pred_top1_display: Optional[str] = None
    pred_top1_score: Optional[float] = None
    correct_top1: Optional[bool] = None
    correct_topk: Optional[bool] = None
    gt_rank: Optional[int] = None
    gt_score: Optional[float] = None
    inference_result: Optional[ClassificationResult] = field(
        default=None,
        repr=False,
        compare=False,
    )
    error: Optional[str] = None

    @property
    def image_name(self) -> str:
        return self.record.image_name

    @property
    def image_path(self) -> Path:
        return self.record.image_path

    def to_mapping(self) -> dict[str, Any]:
        """Return the stable per-image payload consumed by metrics/reporters."""

        return {
            "image_name": self.record.image_name,
            "image_path": str(self.record.image_path),
            "image_path_raw": self.record.image_path_raw,
            "gt_class": self.record.gt_class,
            "gt_class_de": self.record.gt_class_de,
            "status": self.status,
            "error": self.error,
            "pred_top1": self.pred_top1,
            "pred_top1_display": self.pred_top1_display,
            "pred_top1_score": self.pred_top1_score,
            "correct_top1": self.correct_top1,
            "correct_topk": self.correct_topk,
            "gt_rank": self.gt_rank,
            "gt_score": self.gt_score,
            "topk_predictions": [
                prediction.to_mapping() for prediction in self.topk_predictions
            ],
            "predictions": [prediction.to_mapping() for prediction in self.predictions],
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
class ClassificationEvaluationResult:
    image_results: tuple[ClassificationImageResult, ...]
    summary_df: pd.DataFrame = field(repr=False, compare=False)
    per_class_df: pd.DataFrame = field(repr=False, compare=False)
    aggregate_summary: Mapping[str, Any]
    top_k: int

    @property
    def results(self) -> tuple[ClassificationImageResult, ...]:
        return self.image_results


def normalize_predictions(
    predictions: Sequence[ClassificationPrediction],
    catalog: ClassificationClassCatalog,
) -> tuple[EvaluatedClassificationPrediction, ...]:
    """Sort provider rankings and map candidate labels to canonical labels."""

    ordered = sorted(
        enumerate(predictions),
        key=lambda indexed: (indexed[1].rank, indexed[0]),
    )
    return tuple(
        EvaluatedClassificationPrediction(
            rank=int(prediction.rank),
            candidate_label=str(prediction.label),
            label=catalog.canonical_for_candidate(str(prediction.label)),
            display_label=catalog.display_for_canonical(
                catalog.canonical_for_candidate(str(prediction.label))
            ),
            score=float(prediction.score),
            metadata=prediction.metadata,
        )
        for _, prediction in ordered
    )


def _classify(
    capability: ClassificationCapability,
    image: Image.Image,
    candidate_labels: Sequence[str],
    *,
    top_k: int,
) -> ClassificationResult:
    method = getattr(capability, "classify", None)
    result = (
        method(image, candidate_labels, top_k=top_k)
        if callable(method)
        else capability(  # type: ignore[operator]
            image,
            candidate_labels,
            top_k=top_k,
        )
    )
    if not isinstance(result, ClassificationResult):
        raise TypeError(
            "Classification capability must return "
            "reusevision.domain.ClassificationResult, "
            f"got {type(result).__name__}."
        )
    return result


def _evaluate_record(
    *,
    record: ClassificationImageRecord,
    catalog: ClassificationClassCatalog,
    capability: ClassificationCapability,
    top_k: int,
) -> ClassificationImageResult:
    if not record.image_path.exists():
        return ClassificationImageResult(
            record=record,
            status="missing_file",
            top_k=top_k,
            error=f"Image file does not exist: {record.image_path}",
        )

    with Image.open(record.image_path) as source_image:
        image = source_image.convert("RGB")
    inference_result = _classify(
        capability,
        image,
        catalog.candidate_labels,
        top_k=top_k,
    )
    predictions = normalize_predictions(inference_result.predictions, catalog)
    effective_top_k = (
        min(max(1, top_k), len(predictions)) if predictions else max(1, top_k)
    )
    topk_predictions = predictions[:effective_top_k]
    top_prediction = predictions[0] if predictions else None
    gt_prediction = next(
        (
            prediction
            for prediction in predictions
            if prediction.label == record.gt_class
        ),
        None,
    )

    return ClassificationImageResult(
        record=record,
        status="ok",
        top_k=top_k,
        predictions=predictions,
        topk_predictions=topk_predictions,
        pred_top1=top_prediction.label if top_prediction else None,
        pred_top1_display=(top_prediction.display_label if top_prediction else None),
        pred_top1_score=top_prediction.score if top_prediction else None,
        correct_top1=bool(top_prediction and top_prediction.label == record.gt_class),
        correct_topk=any(
            prediction.label == record.gt_class for prediction in topk_predictions
        ),
        gt_rank=gt_prediction.rank if gt_prediction else None,
        gt_score=gt_prediction.score if gt_prediction else None,
        inference_result=inference_result,
    )


def evaluate_classification_records(
    *,
    dataset: ClassificationDataset,
    records: Sequence[ClassificationImageRecord],
    capability: ClassificationCapability,
    top_k: int,
    continue_on_error: bool = True,
) -> ClassificationEvaluationResult:
    """Evaluate an explicit one-or-many record selection with one loop."""

    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    image_results: list[ClassificationImageResult] = []
    for record in tuple(records):
        try:
            result = _evaluate_record(
                record=record,
                catalog=dataset.catalog,
                capability=capability,
                top_k=top_k,
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            result = ClassificationImageResult(
                record=record,
                status="error",
                top_k=top_k,
                error=str(exc),
            )
        image_results.append(result)

    summary_df = build_summary_df(list(image_results))
    per_class_df = build_per_class_df(summary_df, dataset.catalog)
    aggregate_summary = compute_aggregate_summary(
        summary_df,
        top_k=top_k,
        catalog=dataset.catalog,
    )
    return ClassificationEvaluationResult(
        image_results=tuple(image_results),
        summary_df=summary_df,
        per_class_df=per_class_df,
        aggregate_summary=aggregate_summary,
        top_k=top_k,
    )


# Short composition-layer name.
evaluate = evaluate_classification_records
evaluate_records = evaluate_classification_records
evaluate_classification = evaluate_classification_records
