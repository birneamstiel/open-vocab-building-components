"""Zero-shot classification evaluator and metrics."""

from .evaluator import (
    ClassificationEvaluationResult,
    ClassificationImageResult,
    EvaluatedClassificationPrediction,
    evaluate,
    evaluate_classification,
    evaluate_classification_records,
    evaluate_records,
    normalize_predictions,
)
from .metrics import (
    build_per_class_df,
    build_summary_df,
    compute_aggregate_summary,
    most_common_value,
    result_to_summary_row,
)

__all__ = [
    "ClassificationEvaluationResult",
    "ClassificationImageResult",
    "EvaluatedClassificationPrediction",
    "build_per_class_df",
    "build_summary_df",
    "compute_aggregate_summary",
    "evaluate",
    "evaluate_classification",
    "evaluate_classification_records",
    "evaluate_records",
    "most_common_value",
    "normalize_predictions",
    "result_to_summary_row",
]
