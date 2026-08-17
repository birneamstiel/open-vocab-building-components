"""Pure metrics for quantity-estimation evaluation."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable, Mapping, Optional, Sequence

import pandas as pd

from reusevision.domain import DetectionPrediction


COUNT_METRIC_COLUMNS = [
    "class",
    "gt",
    "pred",
    "signed_error",
    "abs_error",
    "squared_error",
    "relative_error",
    "squared_relative_error",
]

COUNT_AGGREGATE_KEYS = (
    "images_total",
    "images_ok",
    "images_error",
    "images_missing_file",
    "exact_match_rate",
    "mean_mae",
    "median_mae",
    "mean_rmse",
    "median_rmse",
    "mean_nae",
    "median_nae",
    "mean_sre",
    "median_sre",
    "sum_total_gt_objects",
    "sum_total_pred_objects",
)


def pred_counts_from_detections(
    detections: Iterable[DetectionPrediction],
    conf_threshold: Optional[float] = None,
) -> dict[str, int]:
    """Derive class counts from canonical instance predictions."""

    pred_counts: Counter[str] = Counter()
    for detection in detections:
        if conf_threshold is not None and float(detection.confidence) < conf_threshold:
            continue
        pred_counts[str(detection.label)] += 1
    return dict(pred_counts)


def pred_counts_from_detection_json(
    detections: Iterable[Mapping[str, Any]],
    conf_threshold: Optional[float] = None,
) -> dict[str, int]:
    """Compatibility adapter for legacy normalized detection dictionaries."""

    pred_counts: Counter[str] = Counter()
    for detection in detections:
        label = detection.get("label")
        confidence = float(detection.get("confidence", 1.0))
        if label is None:
            continue
        if conf_threshold is not None and confidence < conf_threshold:
            continue
        pred_counts[str(label)] += 1
    return dict(pred_counts)


def evaluate_counts(
    gt_counts: Mapping[str, int],
    pred_counts: Mapping[str, int],
    classes: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute the established per-class MAE/RMSE/NAE/SRE inputs and summary.

    Relative errors intentionally exclude classes whose ground-truth count is
    zero. SRE follows the existing implementation: the square root of the mean
    of ``squared_error / ground_truth`` for non-zero ground-truth classes.
    """

    eval_classes = (
        list(classes)
        if classes is not None
        else sorted(set(gt_counts) | set(pred_counts))
    )

    rows: list[dict[str, Any]] = []
    abs_errors: list[int] = []
    squared_errors: list[int] = []
    relative_errors: list[float] = []
    squared_relative_errors: list[float] = []

    for class_name in eval_classes:
        gt_value = int(gt_counts.get(class_name, 0))
        pred_value = int(pred_counts.get(class_name, 0))
        signed_error = pred_value - gt_value
        abs_error = abs(signed_error)
        squared_error = signed_error**2
        relative_error: Optional[float] = None
        squared_relative_error: Optional[float] = None
        if gt_value > 0:
            relative_error = abs_error / gt_value
            squared_relative_error = squared_error / gt_value

        abs_errors.append(abs_error)
        squared_errors.append(squared_error)
        if relative_error is not None:
            relative_errors.append(relative_error)
        if squared_relative_error is not None:
            squared_relative_errors.append(squared_relative_error)
        rows.append(
            {
                "class": class_name,
                "gt": gt_value,
                "pred": pred_value,
                "signed_error": signed_error,
                "abs_error": abs_error,
                "squared_error": squared_error,
                "relative_error": relative_error,
                "squared_relative_error": squared_relative_error,
            }
        )

    dataframe = pd.DataFrame(rows, columns=COUNT_METRIC_COLUMNS)
    if not dataframe.empty:
        dataframe = dataframe.sort_values(
            ["abs_error", "class"],
            ascending=[False, True],
        )

    num_classes_eval = len(eval_classes)
    num_relative_metric_classes = len(relative_errors)
    summary = {
        "num_classes_eval": num_classes_eval,
        "num_relative_metric_classes": num_relative_metric_classes,
        # These totals intentionally retain the old all-mapping behavior even
        # when ``classes`` selects a narrower metric class set.
        "total_gt_objects": int(sum(gt_counts.values())),
        "total_pred_objects": int(sum(pred_counts.values())),
        "mae": float(sum(abs_errors) / max(1, num_classes_eval)),
        "rmse": float(math.sqrt(sum(squared_errors) / max(1, num_classes_eval))),
        "nae": (
            float(sum(relative_errors) / num_relative_metric_classes)
            if num_relative_metric_classes
            else 0.0
        ),
        "sre": (
            float(math.sqrt(sum(squared_relative_errors) / num_relative_metric_classes))
            if num_relative_metric_classes
            else 0.0
        ),
        "exact_match_all_classes": all(
            int(gt_counts.get(class_name, 0)) == int(pred_counts.get(class_name, 0))
            for class_name in eval_classes
        ),
    }
    return dataframe, summary


def build_per_class_abs_error(
    per_image_tables: Iterable[pd.DataFrame],
) -> pd.DataFrame:
    """Accumulate absolute count errors across successful image evaluations."""

    totals: Counter[str] = Counter()
    for dataframe in per_image_tables:
        for class_name, abs_error in dataframe.loc[
            :, ["class", "abs_error"]
        ].itertuples(index=False, name=None):
            totals[str(class_name)] += int(abs_error)

    dataframe = pd.DataFrame(
        [
            {"class": class_name, "total_abs_error": total_abs_error}
            for class_name, total_abs_error in totals.items()
        ],
        columns=["class", "total_abs_error"],
    )
    if not dataframe.empty:
        dataframe = dataframe.sort_values("total_abs_error", ascending=False)
    return dataframe


def compute_dataset_aggregate_summary(
    summary_df: pd.DataFrame,
) -> dict[str, Any]:
    """Aggregate per-image counting metrics with the existing reducers."""

    if summary_df.empty or "status" not in summary_df.columns:
        return {
            "images_total": 0,
            "images_ok": 0,
            "images_error": 0,
            "images_missing_file": 0,
            "exact_match_rate": 0.0,
            "mean_mae": 0.0,
            "median_mae": 0.0,
            "mean_rmse": 0.0,
            "median_rmse": 0.0,
            "mean_nae": 0.0,
            "median_nae": 0.0,
            "mean_sre": 0.0,
            "median_sre": 0.0,
            "sum_total_gt_objects": 0,
            "sum_total_pred_objects": 0,
        }

    status_counts = summary_df["status"].fillna("unknown").value_counts().to_dict()
    ok_df = summary_df.loc[summary_df["status"] == "ok"].copy()

    def float_metric(column: str, reducer: str) -> float:
        if column not in ok_df.columns or ok_df.empty:
            return 0.0
        series = pd.to_numeric(ok_df[column], errors="coerce").dropna()
        if series.empty:
            return 0.0
        if reducer == "mean":
            return float(series.mean())
        if reducer == "median":
            return float(series.median())
        if reducer == "sum":
            return float(series.sum())
        raise ValueError(f"Unsupported reducer: {reducer}")

    exact_match_rate = 0.0
    if "exact_match_all_classes" in ok_df.columns and not ok_df.empty:
        exact_match_rate = float(
            pd.to_numeric(
                ok_df["exact_match_all_classes"],
                errors="coerce",
            )
            .fillna(0)
            .mean()
        )

    return {
        "images_total": int(len(summary_df)),
        "images_ok": int(status_counts.get("ok", 0)),
        "images_error": int(status_counts.get("error", 0)),
        "images_missing_file": int(status_counts.get("missing_file", 0)),
        "exact_match_rate": exact_match_rate,
        "mean_mae": float_metric("mae", "mean"),
        "median_mae": float_metric("mae", "median"),
        "mean_rmse": float_metric("rmse", "mean"),
        "median_rmse": float_metric("rmse", "median"),
        "mean_nae": float_metric("nae", "mean"),
        "median_nae": float_metric("nae", "median"),
        "mean_sre": float_metric("sre", "mean"),
        "median_sre": float_metric("sre", "median"),
        "sum_total_gt_objects": int(round(float_metric("total_gt_objects", "sum"))),
        "sum_total_pred_objects": int(round(float_metric("total_pred_objects", "sum"))),
    }
