"""Detection metrics: COCO AP/AR, image-level recall, and ZHCR."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from pycocotools.coco import COCO

from reusevision.datasets import CocoDataset

from .coco import (
    VALID_IOU_TYPES,
    normalize_iou_types,
    prepare_predictions_for_iou_type,
    run_coco_eval,
)


ILR_PER_IMAGE_COLUMNS = (
    "num_gt_classes",
    "num_pred_classes_ilr",
    "num_recovered_gt_classes",
    "image_level_recall",
    "image_level_recall_threshold",
)
PER_CLASS_COLUMNS = (
    "category_id",
    "category_name",
    "num_gt_instances",
    "bbox_AP50",
    "bbox_AP",
    "segm_AP50",
    "segm_AP",
)


def dataset_name_from_coco(dataset: CocoDataset) -> str:
    info = dataset.coco.get("info")
    if isinstance(info, Mapping):
        for key in ("dataset_name", "name", "description"):
            value = info.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return dataset.coco_json_path.stem


def category_name_to_id_map(dataset: CocoDataset) -> dict[str, int]:
    return {
        str(category_name): int(category_id)
        for category_id, category_name in dataset.cat_id_to_name.items()
    }


def selected_category_ids(
    dataset: CocoDataset,
    image_ids: Sequence[int],
) -> list[int]:
    selected_image_ids = {int(image_id) for image_id in image_ids}
    return sorted(
        {
            int(annotation["category_id"])
            for annotation in dataset.coco.get("annotations", [])
            if int(annotation["image_id"]) in selected_image_ids
        }
    )


def gt_instance_counts_for_categories(
    dataset: CocoDataset,
    image_ids: Sequence[int],
) -> dict[int, int]:
    selected_image_ids = {int(image_id) for image_id in image_ids}
    counts: dict[int, int] = defaultdict(int)
    for annotation in dataset.coco.get("annotations", []):
        if int(annotation["image_id"]) in selected_image_ids:
            counts[int(annotation["category_id"])] += 1
    return dict(counts)


def validate_probability_threshold(value: float, *, name: str) -> float:
    normalized = float(value)
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be finite and within [0.0, 1.0].")
    return normalized


def resolve_image_level_recall_threshold(
    *,
    image_level_recall_threshold: Optional[float],
    conf_threshold: Optional[float],
) -> float:
    """Apply the established ILR threshold precedence and default."""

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


def ground_truth_class_ids_for_image(
    dataset: CocoDataset,
    image_id: int,
) -> list[int]:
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
) -> list[int]:
    threshold = validate_probability_threshold(
        score_threshold,
        name="score_threshold",
    )
    category_ids = {
        int(prediction["category_id"])
        for prediction in predictions
        if float(prediction["score"]) >= threshold
    }
    return sorted(category_ids)


def build_image_level_recall_details(
    *,
    dataset: CocoDataset,
    image_id: int,
    predictions: Sequence[Mapping[str, Any]],
    score_threshold: float,
) -> dict[str, Any]:
    gt_class_ids = ground_truth_class_ids_for_image(dataset, image_id)
    pred_class_ids = predicted_class_ids_for_image(
        predictions,
        score_threshold=score_threshold,
    )
    recovered_class_ids = sorted(set(gt_class_ids).intersection(pred_class_ids))
    num_gt_classes = len(gt_class_ids)
    image_level_recall = (
        len(recovered_class_ids) / num_gt_classes if num_gt_classes > 0 else None
    )

    def category_names(category_ids: Sequence[int]) -> list[str]:
        return [
            dataset.cat_id_to_name.get(int(category_id), str(category_id))
            for category_id in category_ids
        ]

    return {
        "num_gt_classes": num_gt_classes,
        "num_pred_classes_ilr": len(pred_class_ids),
        "num_recovered_gt_classes": len(recovered_class_ids),
        "image_level_recall": image_level_recall,
        "image_level_recall_threshold": float(score_threshold),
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
) -> dict[str, Any]:
    evaluated_rows = [
        row for row in per_image_rows if row.get("image_level_recall") is not None
    ]
    num_images = len(per_image_rows)
    num_images_with_gt_classes = len(evaluated_rows)
    if num_images_with_gt_classes == 0:
        return {
            "threshold": float(score_threshold),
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
        "threshold": float(score_threshold),
        "mean": mean_value("image_level_recall"),
        "num_images": num_images,
        "num_images_with_gt_classes": num_images_with_gt_classes,
        "mean_num_gt_classes": mean_value("num_gt_classes"),
        "mean_num_pred_classes": mean_value("num_pred_classes_ilr"),
        "mean_num_recovered_gt_classes": mean_value("num_recovered_gt_classes"),
        "fully_recalled_images": fully_recalled_images,
        "fully_recalled_image_rate": (
            fully_recalled_images / num_images_with_gt_classes
        ),
    }


def build_per_class_metrics(
    *,
    coco_gt: COCO,
    dataset: CocoDataset,
    image_ids: Sequence[int],
    category_ids: Sequence[int],
    all_predictions: Sequence[Mapping[str, Any]],
    requested_iou_types: str | Sequence[str],
) -> pd.DataFrame:
    """Compute per-class AP/AP50 with stable legacy column names."""

    normalized_iou_types = normalize_iou_types(requested_iou_types)
    gt_counts = gt_instance_counts_for_categories(dataset, image_ids)
    prepared = {
        iou_type: prepare_predictions_for_iou_type(
            all_predictions,
            iou_type=iou_type,
        )
        for iou_type in normalized_iou_types
    }
    rows: list[dict[str, Any]] = []

    for category_id in category_ids:
        row: dict[str, Any] = {
            "category_id": int(category_id),
            "category_name": dataset.cat_id_to_name.get(
                int(category_id),
                str(category_id),
            ),
            "num_gt_instances": int(gt_counts.get(int(category_id), 0)),
            "bbox_AP50": None,
            "bbox_AP": None,
            "segm_AP50": None,
            "segm_AP": None,
        }
        if row["num_gt_instances"] > 0:
            for iou_type in normalized_iou_types:
                eval_result = run_coco_eval(
                    coco_gt=coco_gt,
                    predictions=prepared[iou_type],
                    iou_type=iou_type,
                    image_ids=image_ids,
                    cat_ids=[int(category_id)],
                )
                metrics = eval_result["metrics"]
                row[f"{iou_type}_AP50"] = metrics["AP50"]
                row[f"{iou_type}_AP"] = metrics["AP"]
        rows.append(row)

    dataframe = pd.DataFrame(rows, columns=PER_CLASS_COLUMNS)
    if not dataframe.empty:
        dataframe = dataframe.sort_values(["category_name", "category_id"])
    return dataframe


def build_zero_hit_class_rate_metrics(
    per_class_df: pd.DataFrame,
    *,
    iou_type: str,
) -> dict[str, Optional[float] | int]:
    """Compute the AP50 zero-hit class rate (ZHCR)."""

    if iou_type not in VALID_IOU_TYPES:
        raise ValueError(f"Unsupported IoU type: {iou_type}")
    ap50_column = f"{iou_type}_AP50"
    if ap50_column not in per_class_df.columns:
        raise ValueError(
            f"Per-class metrics are missing the required column: {ap50_column}"
        )

    num_gt_instances = pd.to_numeric(
        per_class_df["num_gt_instances"],
        errors="coerce",
    ).fillna(0)
    evaluated_rows = per_class_df.loc[num_gt_instances > 0]
    total_classes = int(len(evaluated_rows))
    if total_classes == 0:
        return {
            "zero_hit_class_rate_50": None,
            "zero_hit_classes_50": 0,
            "hit_classes_50": 0,
            "evaluated_classes_50": 0,
        }

    ap50_values = pd.to_numeric(
        evaluated_rows[ap50_column],
        errors="coerce",
    ).fillna(0.0)
    zero_hit_classes = int(np.isclose(ap50_values, 0.0).sum())
    hit_classes = total_classes - zero_hit_classes
    return {
        "zero_hit_class_rate_50": zero_hit_classes / total_classes,
        "zero_hit_classes_50": zero_hit_classes,
        "hit_classes_50": hit_classes,
        "evaluated_classes_50": total_classes,
    }


def compute_detection_metrics(
    *,
    coco_gt: COCO,
    dataset: CocoDataset,
    image_ids: Sequence[int],
    all_predictions: Sequence[Mapping[str, Any]],
    requested_iou_types: str | Sequence[str],
    per_image_rows: Sequence[Mapping[str, Any]],
    image_level_recall_threshold: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Assemble the complete stable detection metric payload."""

    normalized_iou_types = normalize_iou_types(requested_iou_types)
    category_ids = selected_category_ids(dataset, image_ids)
    summary: dict[str, Any] = {
        "dataset_name": dataset_name_from_coco(dataset),
        "num_images": len(image_ids),
        "num_categories": len(category_ids),
        "iou_type": list(normalized_iou_types),
        "image_level_recall": build_image_level_recall_summary(
            per_image_rows,
            score_threshold=image_level_recall_threshold,
        ),
    }

    for iou_type in VALID_IOU_TYPES:
        if iou_type in normalized_iou_types:
            summary[iou_type] = run_coco_eval(
                coco_gt=coco_gt,
                predictions=prepare_predictions_for_iou_type(
                    all_predictions,
                    iou_type=iou_type,
                ),
                iou_type=iou_type,
                image_ids=image_ids,
            )["metrics"]
        else:
            summary[iou_type] = None

    per_class_df = build_per_class_metrics(
        coco_gt=coco_gt,
        dataset=dataset,
        image_ids=image_ids,
        category_ids=category_ids,
        all_predictions=all_predictions,
        requested_iou_types=normalized_iou_types,
    )
    for iou_type in normalized_iou_types:
        summary[iou_type].update(
            build_zero_hit_class_rate_metrics(
                per_class_df,
                iou_type=iou_type,
            )
        )
    return summary, per_class_df


__all__ = [
    "ILR_PER_IMAGE_COLUMNS",
    "PER_CLASS_COLUMNS",
    "build_image_level_recall_details",
    "build_image_level_recall_summary",
    "build_per_class_metrics",
    "build_zero_hit_class_rate_metrics",
    "category_name_to_id_map",
    "compute_detection_metrics",
    "dataset_name_from_coco",
    "ground_truth_class_ids_for_image",
    "gt_instance_counts_for_categories",
    "predicted_class_ids_for_image",
    "resolve_image_level_recall_threshold",
    "selected_category_ids",
    "validate_probability_threshold",
]
