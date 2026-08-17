"""One provider-neutral evaluator for selected COCO image records."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import pandas as pd
from PIL import Image

from reusevision.datasets import CocoDataset, normalize_classes_mode
from reusevision.domain import DetectionPrediction, DetectionProvider, DetectionResult

from .coco import (
    build_coco_ground_truth,
    coco_prediction_to_detection,
    detection_predictions_to_coco,
    normalize_iou_types,
)
from .metrics import (
    ILR_PER_IMAGE_COLUMNS,
    build_image_level_recall_details,
    category_name_to_id_map,
    compute_detection_metrics,
    resolve_image_level_recall_threshold,
)
from .prediction_io import load_predictions_json, validate_prediction_payload


DetectionCallable = Callable[..., DetectionResult]
DetectionCapability = Union[DetectionProvider, DetectionCallable]


def _issue_to_mapping(issue: Any, *, image_id: int) -> dict[str, Any]:
    if isinstance(issue, Mapping):
        normalized = dict(issue)
        normalized.setdefault("image_id", int(image_id))
        return normalized
    normalized: dict[str, Any] = {
        "image_id": int(image_id),
        "code": str(getattr(issue, "code", "inference_issue")),
        "message": str(getattr(issue, "message", issue)),
    }
    label = getattr(issue, "label", None)
    if label is not None:
        normalized["label"] = str(label)
    index = getattr(issue, "index", None)
    if index is not None:
        normalized["prediction_index"] = int(index)
    metadata = getattr(issue, "metadata", None)
    if metadata:
        normalized["metadata"] = dict(metadata)
    return normalized


@dataclass(frozen=True)
class DetectionImageResult:
    """Provider-neutral output for one selected dataset image."""

    image_record: Mapping[str, Any]
    image_path: Optional[Path]
    status: str
    prediction_source: str
    classes_for_prompt: tuple[str, ...] = ()
    predictions: tuple[DetectionPrediction, ...] = ()
    coco_predictions: tuple[Mapping[str, Any], ...] = ()
    issues: tuple[Mapping[str, Any], ...] = ()
    image_level_recall: Mapping[str, Any] = field(default_factory=dict)
    inference_result: Optional[DetectionResult] = field(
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
    def num_segmentation_predictions(self) -> int:
        return sum(
            prediction.get("segmentation") is not None
            for prediction in self.coco_predictions
        )

    def summary_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "image_id": self.image_id,
            "file_name": self.file_name,
            "status": self.status,
            "num_predictions": len(self.coco_predictions),
            "num_segm_predictions": self.num_segmentation_predictions,
            "num_issues": len(self.issues),
            "prediction_source": self.prediction_source,
            # Visualization is composed after evaluation. Keeping these keys
            # preserves the established per-image artifact schema.
            "viz_path": None,
            "viz_error": None,
        }
        row.update(
            {key: self.image_level_recall.get(key) for key in ILR_PER_IMAGE_COLUMNS}
        )
        if self.error is not None:
            row["error"] = self.error
        return row

    def detail(self) -> dict[str, Any]:
        metadata = (
            self.inference_result.metadata
            if self.inference_result is not None
            else None
        )
        raw_response = (
            self.inference_result.raw_response
            if self.inference_result is not None
            else None
        )
        if isinstance(raw_response, Mapping) and (
            "response_text" in raw_response or "response_json" in raw_response
        ):
            response_text = raw_response.get("response_text")
            response_json = raw_response.get("response_json")
        else:
            response_json = raw_response
            try:
                response_text = (
                    json.dumps(raw_response, ensure_ascii=False)
                    if raw_response is not None
                    else None
                )
            except TypeError:
                response_text = repr(raw_response)
        return {
            **self.summary_row(),
            "img_path": str(self.image_path) if self.image_path is not None else None,
            "classes_for_prompt": list(self.classes_for_prompt),
            "issues": [dict(issue) for issue in self.issues],
            "inference_metadata": metadata,
            "raw_response": raw_response,
            "response_text": response_text,
            "response_json": response_json,
            "input_wh": getattr(metadata, "input_size_wh", None),
            "gt_class_ids": self.image_level_recall.get("gt_class_ids", []),
            "pred_class_ids_ilr": self.image_level_recall.get(
                "pred_class_ids_ilr",
                [],
            ),
            "recovered_class_ids": self.image_level_recall.get(
                "recovered_class_ids",
                [],
            ),
            "gt_class_names": self.image_level_recall.get("gt_class_names", []),
            "pred_class_names_ilr": self.image_level_recall.get(
                "pred_class_names_ilr",
                [],
            ),
            "recovered_class_names": self.image_level_recall.get(
                "recovered_class_names",
                [],
            ),
        }


@dataclass(frozen=True)
class DetectionEvaluationResult:
    """Complete detection task result consumed by reporters and the CLI."""

    image_results: tuple[DetectionImageResult, ...]
    summary: Mapping[str, Any]
    per_image_df: pd.DataFrame = field(repr=False, compare=False)
    per_class_df: pd.DataFrame = field(repr=False, compare=False)
    coco_predictions: tuple[Mapping[str, Any], ...]
    requested_iou_types: tuple[str, ...]
    classes_mode: str
    image_level_recall_threshold: float
    input_issues: tuple[Mapping[str, Any], ...] = ()

    @property
    def predictions(self) -> tuple[Mapping[str, Any], ...]:
        """Compatibility alias for artifact/reporting consumers."""

        return self.coco_predictions

    @property
    def summary_payload(self) -> Mapping[str, Any]:
        return self.summary

    @property
    def results(self) -> tuple[DetectionImageResult, ...]:
        return self.image_results

    def details(self) -> list[dict[str, Any]]:
        return [image_result.detail() for image_result in self.image_results]


def _run_detection(
    capability: DetectionCapability,
    image: Image.Image,
    candidate_labels: Sequence[str],
    *,
    include_masks: bool,
) -> DetectionResult:
    method = getattr(capability, "predict_instances", None)
    result = (
        method(image, candidate_labels, include_masks=include_masks)
        if callable(method)
        else capability(  # type: ignore[operator]
            image,
            candidate_labels,
            include_masks=include_masks,
        )
    )
    if not isinstance(result, DetectionResult):
        raise TypeError(
            "Detection capability must return reusevision.domain.DetectionResult, "
            f"got {type(result).__name__}."
        )
    return result


def _resolve_capability(
    capability: Optional[DetectionCapability],
    provider: Optional[DetectionCapability],
) -> Optional[DetectionCapability]:
    if capability is not None and provider is not None and capability is not provider:
        raise ValueError("Pass either capability or provider, not both.")
    return capability if capability is not None else provider


def _record_size_wh(
    image_record: Mapping[str, Any],
    *,
    fallback: Optional[tuple[int, int]] = None,
) -> tuple[int, int]:
    width = image_record.get("width")
    height = image_record.get("height")
    if width is None or height is None:
        if fallback is None:
            raise ValueError("Image record is missing width or height.")
        return fallback
    resolved = int(width), int(height)
    if resolved[0] <= 0 or resolved[1] <= 0:
        raise ValueError("Image record dimensions must be positive.")
    return resolved


def _resolve_offline_input(
    *,
    dataset: CocoDataset,
    selected_image_ids: Sequence[int],
    predictions_json: Optional[Path | str],
    prediction_payload: Any,
) -> tuple[Optional[list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
    if predictions_json is not None and prediction_payload is not None:
        raise ValueError(
            "Pass either predictions_json or prediction_payload, not both."
        )
    if predictions_json is not None:
        return load_predictions_json(
            predictions_json,
            dataset=dataset,
            selected_image_ids=selected_image_ids,
        )
    if prediction_payload is not None:
        return validate_prediction_payload(
            payload=prediction_payload,
            dataset=dataset,
            selected_image_ids=selected_image_ids,
        )
    return None, {}


def evaluate_detection_records(
    *,
    dataset: CocoDataset,
    records: Sequence[Mapping[str, Any]],
    capability: Optional[DetectionCapability] = None,
    provider: Optional[DetectionCapability] = None,
    requested_iou_types: str | Sequence[str] = "both",
    classes_mode: str = "present_only",
    predictions_json: Optional[Path | str] = None,
    prediction_payload: Any = None,
    conf_threshold: Optional[float] = None,
    image_level_recall_threshold: Optional[float] = None,
    continue_on_error: Optional[bool] = None,
) -> DetectionEvaluationResult:
    """Evaluate one explicit selection for bbox, segmentation, or both.

    ``eval-one`` and ``eval-all`` select ``records`` in the CLI and then call
    this same loop. Live evaluation consumes an instantiated capability;
    offline predictions are validated directly as an input source and never
    represented as a synthetic provider.
    """

    selected_records = tuple(records)
    selected_image_ids = [int(record["id"]) for record in selected_records]
    normalized_iou_types = normalize_iou_types(requested_iou_types)
    normalized_classes_mode = normalize_classes_mode(classes_mode)
    ilr_threshold = resolve_image_level_recall_threshold(
        image_level_recall_threshold=image_level_recall_threshold,
        conf_threshold=conf_threshold,
    )
    resolved_capability = _resolve_capability(capability, provider)
    offline_predictions, issues_by_image = _resolve_offline_input(
        dataset=dataset,
        selected_image_ids=selected_image_ids,
        predictions_json=predictions_json,
        prediction_payload=prediction_payload,
    )
    if offline_predictions is None and resolved_capability is None:
        raise ValueError(
            "A detection capability is required when no offline predictions "
            "are supplied."
        )
    if continue_on_error is None:
        continue_on_error = len(selected_records) != 1

    include_masks = "segm" in normalized_iou_types
    evaluated_classes = (
        dataset.classes_present_in_images(selected_image_ids)
        if normalized_classes_mode == "evaluated_images"
        else None
    )
    predictions_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    if offline_predictions is not None:
        for prediction in offline_predictions:
            predictions_by_image[int(prediction["image_id"])].append(prediction)

    category_name_to_id = category_name_to_id_map(dataset)
    all_coco_predictions: list[dict[str, Any]] = []
    image_results: list[DetectionImageResult] = []

    for image_record in selected_records:
        image_id = int(image_record["id"])
        classes_for_prompt, _ = dataset.select_classes_for_image(
            image_id,
            normalized_classes_mode,
            evaluated_classes=evaluated_classes,
        )

        if offline_predictions is not None:
            current_coco = list(predictions_by_image.get(image_id, ()))
            current_predictions = []
            current_issues = list(issues_by_image.get(image_id, ()))
            for prediction_index, prediction in enumerate(current_coco):
                try:
                    current_predictions.append(
                        coco_prediction_to_detection(
                            prediction,
                            category_id_to_name=dataset.cat_id_to_name,
                        )
                    )
                except Exception as exc:
                    current_issues.append(
                        {
                            "image_id": image_id,
                            "prediction_index": prediction_index,
                            "code": "invalid_canonical_prediction",
                            "message": str(exc),
                        }
                    )
            try:
                image_path = dataset.resolve_image_path(image_record)
            except FileNotFoundError:
                image_path = None
            ilr_details = build_image_level_recall_details(
                dataset=dataset,
                image_id=image_id,
                predictions=current_coco,
                score_threshold=ilr_threshold,
            )
            image_result = DetectionImageResult(
                image_record=image_record,
                image_path=image_path,
                status="ok",
                prediction_source="file",
                classes_for_prompt=tuple(classes_for_prompt),
                predictions=tuple(current_predictions),
                coco_predictions=tuple(current_coco),
                issues=tuple(current_issues),
                image_level_recall=ilr_details,
            )
            image_results.append(image_result)
            all_coco_predictions.extend(current_coco)
            continue

        try:
            pil_image, image_path = dataset.load_pil_image(image_record)
        except FileNotFoundError as exc:
            error_issue = {
                "image_id": image_id,
                "code": "missing_file",
                "message": str(exc),
            }
            ilr_details = build_image_level_recall_details(
                dataset=dataset,
                image_id=image_id,
                predictions=(),
                score_threshold=ilr_threshold,
            )
            image_results.append(
                DetectionImageResult(
                    image_record=image_record,
                    image_path=None,
                    status="missing_file",
                    prediction_source="live",
                    classes_for_prompt=tuple(classes_for_prompt),
                    issues=(error_issue,),
                    image_level_recall=ilr_details,
                    error=str(exc),
                )
            )
            continue

        try:
            inference_result = None
            current_predictions: tuple[DetectionPrediction, ...] = ()
            current_coco: list[dict[str, Any]] = []
            current_issues: list[dict[str, Any]] = []
            if classes_for_prompt:
                assert resolved_capability is not None
                inference_result = _run_detection(
                    resolved_capability,
                    pil_image,
                    classes_for_prompt,
                    include_masks=include_masks,
                )
                current_predictions = tuple(inference_result.predictions)
                current_issues.extend(
                    _issue_to_mapping(issue, image_id=image_id)
                    for issue in inference_result.issues
                )
                current_coco, conversion_issues = detection_predictions_to_coco(
                    current_predictions,
                    image_id=image_id,
                    image_size_wh=_record_size_wh(
                        image_record,
                        fallback=pil_image.size,
                    ),
                    category_name_to_id=category_name_to_id,
                    include_segmentation=include_masks,
                )
                current_issues.extend(conversion_issues)

            ilr_details = build_image_level_recall_details(
                dataset=dataset,
                image_id=image_id,
                predictions=current_coco,
                score_threshold=ilr_threshold,
            )
            image_results.append(
                DetectionImageResult(
                    image_record=image_record,
                    image_path=image_path,
                    status="ok",
                    prediction_source="live",
                    classes_for_prompt=tuple(classes_for_prompt),
                    predictions=current_predictions,
                    coco_predictions=tuple(current_coco),
                    issues=tuple(current_issues),
                    image_level_recall=ilr_details,
                    inference_result=inference_result,
                )
            )
            all_coco_predictions.extend(current_coco)
        except Exception as exc:
            if not continue_on_error:
                raise
            error_issue = {
                "image_id": image_id,
                "code": "inference_error",
                "message": str(exc),
            }
            ilr_details = build_image_level_recall_details(
                dataset=dataset,
                image_id=image_id,
                predictions=(),
                score_threshold=ilr_threshold,
            )
            image_results.append(
                DetectionImageResult(
                    image_record=image_record,
                    image_path=image_path,
                    status="error",
                    prediction_source="live",
                    classes_for_prompt=tuple(classes_for_prompt),
                    issues=(error_issue,),
                    image_level_recall=ilr_details,
                    error=repr(exc),
                )
            )

    per_image_df = pd.DataFrame(
        [image_result.summary_row() for image_result in image_results]
    )
    if not per_image_df.empty:
        per_image_df = per_image_df.sort_values("image_id")

    coco_gt = build_coco_ground_truth(dataset.coco)
    summary, per_class_df = compute_detection_metrics(
        coco_gt=coco_gt,
        dataset=dataset,
        image_ids=selected_image_ids,
        all_predictions=all_coco_predictions,
        requested_iou_types=normalized_iou_types,
        per_image_rows=[result.summary_row() for result in image_results],
        image_level_recall_threshold=ilr_threshold,
    )
    selected_image_id_set = set(selected_image_ids)
    input_issues = tuple(
        issue
        for issue_image_id, issues in issues_by_image.items()
        if issue_image_id not in selected_image_id_set
        for issue in issues
    )
    return DetectionEvaluationResult(
        image_results=tuple(image_results),
        summary=summary,
        per_image_df=per_image_df,
        per_class_df=per_class_df,
        coco_predictions=tuple(all_coco_predictions),
        requested_iou_types=normalized_iou_types,
        classes_mode=normalized_classes_mode,
        image_level_recall_threshold=ilr_threshold,
        input_issues=input_issues,
    )


# Short composition-layer name.
evaluate = evaluate_detection_records


__all__ = [
    "DetectionCapability",
    "DetectionEvaluationResult",
    "DetectionImageResult",
    "evaluate",
    "evaluate_detection_records",
]
