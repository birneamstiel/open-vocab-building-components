from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from PIL import Image

from reusevision.cli import classification as classification_cli
from reusevision.cli import common
from reusevision.cli import counting as counting_cli
from reusevision.cli import detection as detection_cli
from reusevision.domain import (
    ClassificationPrediction,
    ClassificationResult,
    CountPrediction,
    CountResult,
    DetectionPrediction,
    DetectionResult,
    InferenceMetadata,
    SegmentationMask,
)
from reusevision.evaluation.detection import segmentation_to_coco_rle


@dataclass
class RecordingReporter:
    log_calls: list[tuple[dict[str, Any], str | None, int | None]] = field(
        default_factory=list
    )
    summary_calls: list[tuple[dict[str, Any], str | None]] = field(
        default_factory=list
    )
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    finish_calls: int = 0

    def log(
        self,
        values: Mapping[str, Any],
        *,
        prefix: str | None = None,
        step: int | None = None,
    ) -> None:
        self.log_calls.append((dict(values), prefix, step))

    def summary(
        self,
        values: Mapping[str, Any],
        *,
        prefix: str | None = None,
    ) -> None:
        self.summary_calls.append((dict(values), prefix))

    def log_dataframe(self, key: str, dataframe: pd.DataFrame) -> None:
        self.tables[key] = dataframe.copy()

    def log_artifact(self, **kwargs: Any) -> None:
        self.artifacts.append(dict(kwargs))

    def finish(self) -> None:
        self.finish_calls += 1

    @staticmethod
    def _flatten_key(prefix: str | None, key: str) -> str:
        return f"{prefix}/{key}" if prefix else key

    @property
    def logged_keys(self) -> set[str]:
        return {
            self._flatten_key(prefix, key)
            for values, prefix, _ in self.log_calls
            for key in values
        }

    @property
    def summary_keys(self) -> set[str]:
        return {
            self._flatten_key(prefix, key)
            for values, prefix in self.summary_calls
            for key in values
        }


@pytest.fixture
def recording_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> RecordingReporter:
    reporter = RecordingReporter()
    monkeypatch.setattr(common, "create_reporter", lambda **_kwargs: reporter)
    return reporter


def _metadata(task: str, image: Image.Image) -> InferenceMetadata:
    extra: dict[str, Any] = {"reasoning_effort": "low"}
    if task == "classification":
        extra["requested_prediction_count"] = 2
    return InferenceMetadata(
        provider="openrouter",
        model=f"stub-{task}",
        input_size_wh=image.size,
        extra=extra,
    )


class DetectionCapability:
    def predict_instances(
        self,
        image: Image.Image,
        candidate_labels: Sequence[str],
        *,
        include_masks: bool = False,
    ) -> DetectionResult:
        assert candidate_labels == ["window"]
        rle = segmentation_to_coco_rle(
            [[3, 2, 11, 2, 11, 10, 3, 10]],
            image_height=image.height,
            image_width=image.width,
        )
        mask = (
            SegmentationMask(
                size_hw=(image.height, image.width),
                counts=rle["counts"],
            )
            if include_masks
            else None
        )
        response_json = {
            "detections": [
                {
                    "label": "window",
                    "confidence": 0.95,
                    "box_2d": {
                        "xmin": 150,
                        "ymin": 150,
                        "xmax": 550,
                        "ymax": 850,
                    },
                }
            ]
        }
        return DetectionResult(
            predictions=(
                DetectionPrediction(
                    label="window",
                    confidence=0.95,
                    bbox_xyxy=(3.0, 2.0, 11.0, 10.0),
                    mask=mask,
                ),
            ),
            metadata=_metadata("detection", image),
            raw_response={
                "response_text": json.dumps(response_json),
                "response_json": response_json,
            },
        )


@dataclass
class CountCapability:
    responses: list[dict[str, int]]

    def predict_counts(
        self,
        image: Image.Image,
        candidate_labels: Sequence[str],
    ) -> CountResult:
        counts = self.responses.pop(0)
        response_json = {"counts": counts}
        return CountResult(
            prediction=CountPrediction(counts=counts),
            metadata=_metadata("counting", image),
            raw_response={
                "response_text": json.dumps(response_json),
                "response_json": response_json,
            },
        )


@dataclass
class ClassificationCapability:
    responses: list[tuple[ClassificationPrediction, ...]]

    def classify(
        self,
        image: Image.Image,
        candidate_labels: Sequence[str],
        *,
        top_k: int,
    ) -> ClassificationResult:
        predictions = self.responses.pop(0)
        response_json = {
            "predictions": [
                {"label": prediction.label, "score": prediction.score}
                for prediction in predictions
            ]
        }
        return ClassificationResult(
            predictions=predictions,
            metadata=_metadata("classification", image),
            raw_response={
                "response_text": json.dumps(response_json),
                "response_json": response_json,
            },
        )


def _only_run_dir(output_root: Path) -> Path:
    run_dirs = list(output_root.iterdir())
    assert len(run_dirs) == 1
    return run_dirs[0]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _assert_mapping_contains(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    assert {key: actual.get(key) for key in expected} == dict(expected)


def test_detection_cli_preserves_wandb_and_local_output_contracts(
    evaluation_files,
    recording_reporter: RecordingReporter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        detection_cli,
        "create_detection_provider",
        lambda *_args, **_kwargs: DetectionCapability(),
    )
    output_root = tmp_path / "detection-runs"

    return_code = detection_cli.main(
        [
            "--wandb-project",
            "pytest-detection",
            "eval-one",
            "--provider",
            "openrouter",
            "--coco-json",
            str(evaluation_files.coco_json),
            "--model",
            "openai/gpt-4o",
            "--output-root",
            str(output_root),
            "--classes-mode",
            "present_only",
            "--iou-type",
            "both",
            "--image-name",
            f"images/{evaluation_files.first_image_name}",
        ]
    )

    assert return_code == 0
    assert {
        "image_level_recall/threshold",
        "image_level_recall/mean",
        "image_level_recall/fully_recalled_image_rate",
        "bbox/AP",
        "bbox/AP50",
        "bbox/zero_hit_class_rate_50",
        "segm/AP",
        "segm/AP50",
        "segm/zero_hit_class_rate_50",
    } <= recording_reporter.logged_keys
    assert {
        "status",
        "dataset_name",
        "num_images",
        "num_categories",
        "image_level_recall/mean",
        "bbox/AP50",
        "segm/AP50",
    } <= recording_reporter.summary_keys
    assert set(recording_reporter.tables) == {
        "tables/per_image_ap_summary",
        "tables/per_class_ap",
    }
    assert list(
        recording_reporter.tables["tables/per_image_ap_summary"].columns
    ) == [
        "image_id",
        "file_name",
        "status",
        "num_predictions",
        "num_segm_predictions",
        "num_issues",
        "prediction_source",
        "viz_path",
        "viz_error",
        "num_gt_classes",
        "num_pred_classes_ilr",
        "num_recovered_gt_classes",
        "image_level_recall",
        "image_level_recall_threshold",
    ]
    assert list(recording_reporter.tables["tables/per_class_ap"].columns) == [
        "category_id",
        "category_name",
        "num_gt_instances",
        "bbox_AP50",
        "bbox_AP",
        "segm_AP50",
        "segm_AP",
    ]
    assert recording_reporter.finish_calls == 1

    run_dir = _only_run_dir(output_root)
    run_payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    _assert_mapping_contains(
        run_payload,
        {
            "mode": "ap-eval-one",
            "provider": "openrouter",
            "model_name": "openai/gpt-4o",
            "wandb_project": "pytest-detection",
            "prediction_source": "live",
            "dataset_name": "pytest building components",
            "num_images": 1,
            "num_categories": 1,
            "iou_type": ["bbox", "segm"],
            "classes_mode": "present_only",
            "image_ids": [1],
            "category_ids": [1],
            "reasoning_effort_requested": "low",
            "reasoning_effort_used": "low",
        },
    )
    assert {"image_level_recall", "bbox", "segm"} <= run_payload.keys()

    details = _read_jsonl(run_dir / "per_image_details.jsonl")
    assert len(details) == 1
    assert {
        "image_id",
        "file_name",
        "status",
        "num_predictions",
        "num_segm_predictions",
        "num_issues",
        "prediction_source",
        "img_path",
        "classes_for_prompt",
        "response_text",
        "response_json",
        "input_wh",
        "image_level_recall",
        "gt_class_ids",
        "pred_class_ids_ilr",
        "recovered_class_ids",
        "gt_class_names",
        "pred_class_names_ilr",
        "recovered_class_names",
        "viz_path",
        "viz_error",
        "issues",
    } <= details[0].keys()
    _assert_mapping_contains(
        details[0],
        {
            "image_id": 1,
            "file_name": f"images/{evaluation_files.first_image_name}",
            "status": "ok",
            "num_predictions": 1,
            "num_segm_predictions": 1,
            "prediction_source": "live",
            "classes_for_prompt": ["window"],
            "input_wh": [20, 12],
        },
    )


def test_counting_eval_one_preserves_single_metrics_table_and_detail_contract(
    evaluation_files,
    recording_reporter: RecordingReporter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        counting_cli,
        "create_count_provider",
        lambda *_args, **_kwargs: CountCapability([{"window": 1}]),
    )
    output_root = tmp_path / "counting-single-runs"

    return_code = counting_cli.main(
        [
            "--wandb-project",
            "pytest-counting",
            "eval-one",
            "--provider",
            "openrouter",
            "--coco-json",
            str(evaluation_files.coco_json),
            "--model",
            "openai/gpt-4o",
            "--output-root",
            str(output_root),
            "--classes-mode",
            "present_only",
            "--counting-mode",
            "direct_count",
            "--image-name",
            f"images/{evaluation_files.first_image_name}",
        ]
    )

    assert return_code == 0
    expected_single_keys = {
        "single/num_classes_eval",
        "single/total_gt_objects",
        "single/total_pred_objects",
        "single/mae",
        "single/rmse",
        "single/nae",
        "single/sre",
        "single/exact_match_all_classes",
        "single/counting_mode",
        "single/supports_spatial_output",
    }
    assert expected_single_keys <= recording_reporter.logged_keys
    assert expected_single_keys <= recording_reporter.summary_keys
    assert {
        "status",
        "reasoning_effort_used",
        "counting_mode",
        "supports_spatial_output",
    } <= recording_reporter.summary_keys
    assert {
        "image_overview_window_png_mae",
        "image_overview_window_png_rmse",
        "image_overview_window_png_nae",
        "image_overview_window_png_sre",
    } <= recording_reporter.summary_keys
    assert set(recording_reporter.tables) == {"tables/single_image_counts"}
    assert list(recording_reporter.tables["tables/single_image_counts"].columns) == [
        "class",
        "gt",
        "pred",
        "signed_error",
        "abs_error",
        "squared_error",
        "relative_error",
        "squared_relative_error",
    ]

    run_dir = _only_run_dir(output_root)
    run_payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    _assert_mapping_contains(
        run_payload,
        {
            "mode": "single_image",
            "provider": "openrouter",
            "model_name": "openai/gpt-4o",
            "wandb_project": "pytest-counting",
            "counting_mode": "direct_count",
            "classes_mode": "present_only",
            "image_id": 1,
            "file_name": f"images/{evaluation_files.first_image_name}",
            "reasoning_effort_used": "low",
            "supports_spatial_output": False,
        },
    )
    detail = _read_jsonl(run_dir / "per_image_details.jsonl")[0]
    assert {
        "image",
        "img_path",
        "gt",
        "pred",
        "summary",
        "response_text",
        "response_json",
        "model_name",
        "provider",
        "counting_mode",
        "input_wh",
        "classes_mode",
        "classes_for_prompt",
        "reasoning_effort_used",
        "supports_spatial_output",
        "run_dir",
    } <= detail.keys()
    _assert_mapping_contains(
        detail,
        {
            "gt": {"window": 1},
            "pred": {"window": 1},
            "model_name": "openai/gpt-4o",
            "provider": "openrouter",
            "counting_mode": "direct_count",
            "input_wh": [20, 12],
            "classes_mode": "present_only",
            "classes_for_prompt": ["window"],
            "reasoning_effort_used": "low",
            "supports_spatial_output": False,
        },
    )


def test_counting_eval_all_preserves_dataset_progress_and_table_contracts(
    evaluation_files,
    recording_reporter: RecordingReporter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        counting_cli,
        "create_count_provider",
        lambda *_args, **_kwargs: CountCapability(
            [{"window": 1}, {"facade panel": 1}]
        ),
    )
    output_root = tmp_path / "counting-dataset-runs"

    return_code = counting_cli.main(
        [
            "--wandb-project",
            "pytest-counting",
            "eval-all",
            "--provider",
            "openrouter",
            "--coco-json",
            str(evaluation_files.coco_json),
            "--model",
            "openai/gpt-4o",
            "--output-root",
            str(output_root),
            "--classes-mode",
            "present_only",
            "--counting-mode",
            "direct_count",
            "--max-images",
            "2",
        ]
    )

    assert return_code == 0
    expected_dataset_keys = {
        "dataset/images_total",
        "dataset/images_ok",
        "dataset/images_error",
        "dataset/images_missing_file",
        "dataset/exact_match_rate",
        "dataset/mean_mae",
        "dataset/mean_rmse",
        "dataset/mean_nae",
        "dataset/mean_sre",
        "dataset/sum_total_gt_objects",
        "dataset/sum_total_pred_objects",
    }
    assert expected_dataset_keys <= recording_reporter.logged_keys
    assert expected_dataset_keys <= recording_reporter.summary_keys
    assert {
        "status",
        "reasoning_effort_used",
        "counting_mode",
        "supports_spatial_output",
    } <= recording_reporter.summary_keys
    assert {
        "per_image/image_id",
        "per_image/images_processed",
        "per_image/mae",
        "per_image/rmse",
        "per_image/nae",
        "per_image/sre",
        "per_image/exact_match_all_classes",
    } <= recording_reporter.logged_keys
    per_image_steps = {
        step for _, prefix, step in recording_reporter.log_calls if prefix == "per_image"
    }
    assert per_image_steps == {1, 2}
    assert set(recording_reporter.tables) == {
        "tables/per_image_summary",
        "tables/per_class_abs_error",
        "tables/per_image_examples",
    }
    assert list(recording_reporter.tables["tables/per_image_summary"].columns) == [
        "image_id",
        "file_name",
        "counting_mode",
        "status",
        "num_classes_eval",
        "num_relative_metric_classes",
        "total_gt_objects",
        "total_pred_objects",
        "mae",
        "rmse",
        "nae",
        "sre",
        "exact_match_all_classes",
        "supports_spatial_output",
    ]
    assert list(recording_reporter.tables["tables/per_class_abs_error"].columns) == [
        "class",
        "total_abs_error",
    ]
    assert list(recording_reporter.tables["tables/per_image_examples"].columns) == [
        "image_id",
        "file_name",
        "run_name",
        "model_name",
        "provider",
        "counting_mode",
        "raw_image",
        "prediction_viz",
        "mae",
        "rmse",
        "nae",
        "sre",
        "exact_match_all_classes",
        "total_gt_objects",
        "total_pred_objects",
        "gt_counts_json",
        "pred_counts_json",
    ]

    run_dir = _only_run_dir(output_root)
    run_payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    _assert_mapping_contains(
        run_payload,
        {
            "mode": "dataset",
            "provider": "openrouter",
            "counting_mode": "direct_count",
            "max_images": 2,
            "num_images_in_coco": 2,
            "reasoning_effort_requested": "low",
            "reasoning_effort_used": "low",
            "supports_spatial_output": False,
        },
    )
    details = _read_jsonl(run_dir / "per_image_details.jsonl")
    assert len(details) == 2
    assert {
        "image_id",
        "file_name",
        "img_path",
        "status",
        "classes_for_prompt",
        "gt",
        "pred",
        "summary",
        "response_text",
        "response_json",
        "model_name",
        "provider",
        "counting_mode",
        "input_wh",
        "reasoning_effort_used",
        "supports_spatial_output",
        "viz_path",
        "viz_error",
    } <= details[0].keys()
    _assert_mapping_contains(
        details[0],
        {
            "image_id": 1,
            "status": "ok",
            "gt": {"window": 1},
            "pred": {"window": 1},
            "model_name": "openai/gpt-4o",
            "provider": "openrouter",
            "counting_mode": "direct_count",
            "input_wh": [20, 12],
            "reasoning_effort_used": "low",
            "supports_spatial_output": False,
        },
    )


def test_classification_cli_preserves_wandb_and_local_output_contracts(
    evaluation_files,
    recording_reporter: RecordingReporter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    capability = ClassificationCapability(
        responses=[
            (
                ClassificationPrediction("window", 0.9, 1),
                ClassificationPrediction("facade panel", 0.1, 2),
            ),
            (
                ClassificationPrediction("facade panel", 0.8, 1),
                ClassificationPrediction("window", 0.2, 2),
            ),
        ]
    )
    monkeypatch.setattr(
        classification_cli,
        "create_classification_provider",
        lambda *_args, **_kwargs: capability,
    )
    output_root = tmp_path / "classification-runs"

    return_code = classification_cli.main(
        [
            "--wandb-project",
            "pytest-classification",
            "eval-all",
            "--provider",
            "openrouter",
            "--classes-json",
            str(evaluation_files.classes_json),
            "--images-json",
            str(evaluation_files.images_json),
            "--model",
            "openai/gpt-4o",
            "--output-root",
            str(output_root),
            "--top-k",
            "2",
            "--max-images",
            "2",
        ]
    )

    assert return_code == 0
    assert {"per_image/correct_top1", "per_image/correct_topk"} <= (
        recording_reporter.logged_keys
    )
    per_image_steps = {
        step for _, prefix, step in recording_reporter.log_calls if prefix == "per_image"
    }
    assert per_image_steps == {1, 2}
    expected_dataset_keys = {
        "dataset/images_total",
        "dataset/images_ok",
        "dataset/images_error",
        "dataset/images_missing_file",
        "dataset/classes_total",
        "dataset/classes_evaluated",
        "dataset/top_k",
        "dataset/top1_accuracy",
        "dataset/topk_accuracy",
        "dataset/mean_top1_confidence",
        "dataset/mean_gt_rank",
    }
    assert expected_dataset_keys <= recording_reporter.logged_keys
    assert expected_dataset_keys <= recording_reporter.summary_keys
    assert set(recording_reporter.tables) == {
        "per_image_summary",
        "per_class_summary",
    }
    assert list(recording_reporter.tables["per_image_summary"].columns) == [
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
    assert list(recording_reporter.tables["per_class_summary"].columns) == [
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

    run_dir = _only_run_dir(output_root)
    config_payload = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )
    _assert_mapping_contains(
        config_payload,
        {
            "command_mode": "eval-all",
            "provider": "openrouter",
            "model_name": "openai/gpt-4o",
            "num_images_in_manifest": 2,
            "num_classes_in_catalog": 3,
            "label_key": "name_en",
            "display_key": "name",
            "top_k": 2,
            "reasoning_effort": "low",
            "requested_prediction_count": 2,
            "max_images": 2,
        },
    )
    details = _read_jsonl(run_dir / "per_image_predictions.jsonl")
    assert len(details) == 2
    assert {
        "image_name",
        "image_path",
        "image_path_raw",
        "gt_class",
        "gt_class_de",
        "provider",
        "model_name",
        "status",
        "error",
        "pred_top1",
        "pred_top1_display",
        "pred_top1_score",
        "correct_top1",
        "correct_topk",
        "gt_rank",
        "gt_score",
        "topk_predictions",
        "predictions",
        "requested_prediction_count",
        "provider_response_json",
    } <= details[0].keys()
    _assert_mapping_contains(
        details[0],
        {
            "provider": "openrouter",
            "model_name": "openai/gpt-4o",
            "status": "ok",
            "correct_top1": True,
            "correct_topk": True,
            "requested_prediction_count": 2,
            "provider_response_json": {
                "predictions": [
                    {"label": "window", "score": 0.9},
                    {"label": "facade panel", "score": 0.1},
                ]
            },
        },
    )
