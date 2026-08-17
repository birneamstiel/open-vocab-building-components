"""Pure metric and table construction for image classification."""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Protocol

import pandas as pd


class ClassificationCatalogView(Protocol):
    @property
    def num_classes(self) -> int: ...

    def display_for_canonical(self, canonical_label: str) -> str: ...


SUMMARY_COLUMNS = [
    "image_name",
    "image_path",
    "gt_class",
    "gt_class_de",
    "pred_top1",
    "pred_top1_display",
    "pred_top1_score",
    "correct_top1",
    "correct_topk",
    "gt_rank",
    "gt_score",
    "status",
    "error",
    "topk_predictions_json",
]

PER_CLASS_COLUMNS = [
    "gt_class",
    "gt_class_display",
    "support",
    "top1_accuracy",
    "topk_accuracy",
    "mean_top1_confidence",
    "mean_gt_rank",
    "most_common_wrong_prediction",
    "most_common_wrong_prediction_display",
]


def result_to_summary_row(result: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Flatten a mapping or classification image-result object for a table."""

    if not isinstance(result, Mapping):
        to_mapping = getattr(result, "to_mapping", None)
        if not callable(to_mapping):
            raise TypeError(
                "Classification result must be a mapping or expose to_mapping()."
            )
        result = to_mapping()

    return {
        "image_name": result.get("image_name"),
        "image_path": result.get("image_path"),
        "gt_class": result.get("gt_class"),
        "gt_class_de": result.get("gt_class_de"),
        "pred_top1": result.get("pred_top1"),
        "pred_top1_display": result.get("pred_top1_display"),
        "pred_top1_score": result.get("pred_top1_score"),
        "correct_top1": result.get("correct_top1"),
        "correct_topk": result.get("correct_topk"),
        "gt_rank": result.get("gt_rank"),
        "gt_score": result.get("gt_score"),
        "status": result.get("status"),
        "error": result.get("error"),
        "topk_predictions_json": json.dumps(
            result.get("topk_predictions", []),
            ensure_ascii=False,
        ),
    }


def build_summary_df(results: list[Mapping[str, Any] | Any]) -> pd.DataFrame:
    dataframe = pd.DataFrame(
        [result_to_summary_row(result) for result in results],
        columns=SUMMARY_COLUMNS,
    )
    if not dataframe.empty:
        dataframe = dataframe.sort_values(
            ["status", "image_name"],
            ascending=[True, True],
        )
    return dataframe


def most_common_value(series: pd.Series) -> Optional[str]:
    cleaned = series.dropna().astype(str)
    if cleaned.empty:
        return None
    return str(cleaned.value_counts().index[0])


def _resolve_catalog(
    dataset: Any = None,
    *,
    catalog: Optional[ClassificationCatalogView] = None,
) -> ClassificationCatalogView:
    resolved = catalog
    if resolved is None and dataset is not None:
        resolved = getattr(dataset, "catalog", dataset)
    if resolved is None:
        raise TypeError("A classification dataset or class catalog is required.")
    return resolved


def build_per_class_df(
    summary_df: pd.DataFrame,
    dataset: Any = None,
    *,
    catalog: Optional[ClassificationCatalogView] = None,
) -> pd.DataFrame:
    """Compute support and accuracy summaries for evaluated GT classes."""

    resolved_catalog = _resolve_catalog(dataset, catalog=catalog)
    ok_df = summary_df.loc[summary_df["status"] == "ok"].copy()
    if ok_df.empty:
        return pd.DataFrame(columns=PER_CLASS_COLUMNS)

    rows: list[dict[str, Any]] = []
    for gt_class, group in ok_df.groupby("gt_class", sort=True):
        wrong_predictions = group.loc[
            group["correct_top1"] == False,  # noqa: E712 - pandas vector comparison
            "pred_top1",
        ]
        most_common_wrong = most_common_value(wrong_predictions)
        rows.append(
            {
                "gt_class": gt_class,
                "gt_class_display": resolved_catalog.display_for_canonical(
                    str(gt_class)
                ),
                "support": int(len(group)),
                "top1_accuracy": float(group["correct_top1"].astype(float).mean()),
                "topk_accuracy": float(group["correct_topk"].astype(float).mean()),
                "mean_top1_confidence": (
                    float(group["pred_top1_score"].dropna().astype(float).mean())
                    if not group["pred_top1_score"].dropna().empty
                    else 0.0
                ),
                "mean_gt_rank": (
                    float(group["gt_rank"].dropna().astype(float).mean())
                    if not group["gt_rank"].dropna().empty
                    else 0.0
                ),
                "most_common_wrong_prediction": most_common_wrong,
                "most_common_wrong_prediction_display": (
                    resolved_catalog.display_for_canonical(most_common_wrong)
                    if most_common_wrong
                    else None
                ),
            }
        )

    dataframe = pd.DataFrame(rows, columns=PER_CLASS_COLUMNS)
    if not dataframe.empty:
        dataframe = dataframe.sort_values(
            ["support", "gt_class"],
            ascending=[False, True],
        )
    return dataframe


def compute_aggregate_summary(
    summary_df: pd.DataFrame,
    *,
    top_k: int,
    dataset: Any = None,
    catalog: Optional[ClassificationCatalogView] = None,
) -> dict[str, Any]:
    """Compute the established top-1/top-k aggregate summary."""

    resolved_catalog = _resolve_catalog(dataset, catalog=catalog)
    if summary_df.empty or "status" not in summary_df.columns:
        return {
            "images_total": 0,
            "images_ok": 0,
            "images_error": 0,
            "images_missing_file": 0,
            "classes_total": resolved_catalog.num_classes,
            "classes_evaluated": 0,
            "top_k": top_k,
            "top1_accuracy": 0.0,
            "topk_accuracy": 0.0,
            "mean_top1_confidence": 0.0,
            "mean_gt_rank": 0.0,
        }

    status_counts = summary_df["status"].fillna("unknown").value_counts().to_dict()
    ok_df = summary_df.loc[summary_df["status"] == "ok"].copy()

    return {
        "images_total": int(len(summary_df)),
        "images_ok": int(status_counts.get("ok", 0)),
        "images_error": int(status_counts.get("error", 0)),
        "images_missing_file": int(status_counts.get("missing_file", 0)),
        "classes_total": int(resolved_catalog.num_classes),
        "classes_evaluated": (
            int(ok_df["gt_class"].nunique()) if not ok_df.empty else 0
        ),
        "top_k": int(top_k),
        "top1_accuracy": (
            float(ok_df["correct_top1"].astype(float).mean())
            if not ok_df.empty
            else 0.0
        ),
        "topk_accuracy": (
            float(ok_df["correct_topk"].astype(float).mean())
            if not ok_df.empty
            else 0.0
        ),
        "mean_top1_confidence": (
            float(ok_df["pred_top1_score"].dropna().astype(float).mean())
            if not ok_df.empty and not ok_df["pred_top1_score"].dropna().empty
            else 0.0
        ),
        "mean_gt_rank": (
            float(ok_df["gt_rank"].dropna().astype(float).mean())
            if not ok_df.empty and not ok_df["gt_rank"].dropna().empty
            else 0.0
        ),
    }
