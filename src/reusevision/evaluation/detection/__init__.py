"""Provider-neutral bbox and instance-segmentation evaluation."""

from .coco import (
    COCO_STAT_INDEX,
    VALID_IOU_TYPE_ARGS,
    VALID_IOU_TYPES,
    build_coco_ground_truth,
    coco_prediction_to_detection,
    detection_prediction_to_coco,
    detection_predictions_to_coco,
    normalize_iou_types,
    prepare_predictions_for_iou_type,
    run_coco_eval,
    sanitize_coco_bbox,
    segmentation_to_coco_rle,
)
from .evaluator import (
    DetectionEvaluationResult,
    DetectionImageResult,
    evaluate,
    evaluate_detection_records,
)
from .metrics import (
    ILR_PER_IMAGE_COLUMNS,
    build_image_level_recall_details,
    build_image_level_recall_summary,
    build_per_class_metrics,
    build_zero_hit_class_rate_metrics,
    compute_detection_metrics,
    resolve_image_level_recall_threshold,
    selected_category_ids,
)
from .prediction_io import (
    load_prediction_payload,
    load_predictions_json,
    validate_prediction_payload,
)
from .visualization import (
    decode_prediction_mask,
    render_and_save_detection_visualization,
    render_detection_visualization,
)

__all__ = [
    "COCO_STAT_INDEX",
    "ILR_PER_IMAGE_COLUMNS",
    "VALID_IOU_TYPE_ARGS",
    "VALID_IOU_TYPES",
    "DetectionEvaluationResult",
    "DetectionImageResult",
    "build_coco_ground_truth",
    "build_image_level_recall_details",
    "build_image_level_recall_summary",
    "build_per_class_metrics",
    "build_zero_hit_class_rate_metrics",
    "coco_prediction_to_detection",
    "compute_detection_metrics",
    "decode_prediction_mask",
    "detection_prediction_to_coco",
    "detection_predictions_to_coco",
    "evaluate",
    "evaluate_detection_records",
    "load_prediction_payload",
    "load_predictions_json",
    "normalize_iou_types",
    "prepare_predictions_for_iou_type",
    "render_and_save_detection_visualization",
    "render_detection_visualization",
    "resolve_image_level_recall_threshold",
    "run_coco_eval",
    "selected_category_ids",
    "sanitize_coco_bbox",
    "segmentation_to_coco_rle",
    "validate_prediction_payload",
]
