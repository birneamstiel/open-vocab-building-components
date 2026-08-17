from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest
from PIL import Image

from reusevision.datasets import ClassificationDataset, CocoDataset
from reusevision.domain import (
    ClassificationPrediction,
    ClassificationResult,
    CountPrediction,
    CountResult,
    DetectionPrediction,
    DetectionResult,
    InferenceMetadata,
)
from reusevision.evaluation.classification import evaluate_classification_records
from reusevision.evaluation.counting import evaluate_counting_records
from reusevision.evaluation.detection import evaluate_detection_records


def metadata(task: str, image: Image.Image) -> InferenceMetadata:
    return InferenceMetadata(
        provider="stub",
        model=f"stub-{task}",
        input_size_wh=image.size,
    )


@dataclass
class StubDetectionProvider:
    predictions: tuple[DetectionPrediction, ...]
    calls: list[tuple[tuple[str, ...], bool]] = field(default_factory=list)

    def predict_instances(
        self,
        image: Image.Image,
        candidate_labels: Sequence[str],
        *,
        include_masks: bool = False,
    ) -> DetectionResult:
        self.calls.append((tuple(candidate_labels), include_masks))
        return DetectionResult(
            predictions=self.predictions,
            metadata=metadata("detection", image),
        )


@dataclass
class StubCountProvider:
    queued_counts: list[dict[str, int]]
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def predict_counts(
        self,
        image: Image.Image,
        candidate_labels: Sequence[str],
    ) -> CountResult:
        self.calls.append(tuple(candidate_labels))
        return CountResult(
            prediction=CountPrediction(counts=self.queued_counts.pop(0)),
            metadata=metadata("counting", image),
        )


@dataclass
class StubClassificationProvider:
    queued_predictions: list[tuple[ClassificationPrediction, ...]]
    calls: list[tuple[tuple[str, ...], int]] = field(default_factory=list)

    def classify(
        self,
        image: Image.Image,
        candidate_labels: Sequence[str],
        *,
        top_k: int,
    ) -> ClassificationResult:
        self.calls.append((tuple(candidate_labels), top_k))
        return ClassificationResult(
            predictions=self.queued_predictions.pop(0),
            metadata=metadata("classification", image),
        )


def test_detection_evaluator_uses_canonical_provider_and_computes_metrics(
    evaluation_files,
) -> None:
    dataset = CocoDataset.from_path(evaluation_files.coco_json)
    capability = StubDetectionProvider(
        predictions=(
            DetectionPrediction(
                label="window",
                confidence=0.95,
                bbox_xyxy=(3.0, 2.0, 11.0, 10.0),
            ),
        )
    )

    result = evaluate_detection_records(
        dataset=dataset,
        records=[dataset.get_image_record(image_id=1)],
        capability=capability,
        requested_iou_types="bbox",
        classes_mode="present_only",
    )

    assert capability.calls == [(('window',), False)]
    assert result.requested_iou_types == ("bbox",)
    assert result.classes_mode == "present_only"
    assert result.image_results[0].status == "ok"
    assert result.coco_predictions[0]["bbox"] == [3.0, 2.0, 8.0, 8.0]
    assert result.summary["bbox"]["AP50"] == pytest.approx(1.0)
    assert result.summary["segm"] is None
    assert result.summary["image_level_recall"]["mean"] == pytest.approx(1.0)


def test_documented_minimal_coco_annotation_is_normalized_and_evaluates(
    tmp_path,
) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    Image.new("RGB", (192, 108), "white").save(images_dir / "example.jpg")
    coco_json = tmp_path / "annotations.json"
    coco_json.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "images/example.jpg",
                        "width": 192,
                        "height": 108,
                    }
                ],
                "categories": [{"id": 1, "name": "window"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [10, 20, 100, 80],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    dataset = CocoDataset.from_path(coco_json)
    annotation = dataset.coco["annotations"][0]
    capability = StubDetectionProvider(
        predictions=(
            DetectionPrediction("window", 0.95, (10.0, 20.0, 110.0, 100.0)),
        )
    )

    result = evaluate_detection_records(
        dataset=dataset,
        records=dataset.iter_images(),
        capability=capability,
        requested_iou_types="bbox",
        classes_mode="present_only",
    )

    assert annotation["bbox"] == [10.0, 20.0, 100.0, 80.0]
    assert annotation["area"] == pytest.approx(8000.0)
    assert annotation["iscrowd"] == 0
    assert result.summary["bbox"]["AP50"] == pytest.approx(1.0)


def test_detection_evaluator_offline_input_bypasses_provider_and_reports_bad_rows(
    evaluation_files,
) -> None:
    dataset = CocoDataset.from_path(evaluation_files.coco_json)
    payload = [
        {
            "image_id": 1,
            "category_id": 1,
            "score": 0.9,
            "bbox": [3, 2, 8, 8],
        },
        {
            "image_id": 1,
            "category_id": 999,
            "score": 0.8,
            "bbox": [0, 0, 1, 1],
        },
        {
            "image_id": 2,
            "category_id": 2,
            "score": 0.9,
            "bbox": [8, 1, 10, 10],
        },
    ]

    result = evaluate_detection_records(
        dataset=dataset,
        records=[dataset.get_image_record(image_id=1)],
        prediction_payload=payload,
        requested_iou_types="bbox",
        classes_mode="all",
    )

    image_result = result.image_results[0]
    assert image_result.prediction_source == "file"
    assert len(result.coco_predictions) == 1
    assert [issue["code"] for issue in image_result.issues] == ["invalid_prediction"]
    assert all(prediction["image_id"] == 1 for prediction in result.coco_predictions)


def test_counting_evaluator_supports_direct_count(evaluation_files) -> None:
    dataset = CocoDataset.from_path(evaluation_files.coco_json)
    capability = StubCountProvider(queued_counts=[{"window": 1}])

    result = evaluate_counting_records(
        dataset=dataset,
        records=[dataset.get_image_record(image_id=1)],
        capability=capability,
        classes_mode="present_only",
        counting_mode="direct_count",
        continue_on_error=False,
    )

    assert capability.calls == [("window",)]
    assert result.counting_mode == "direct_count"
    assert result.image_results[0].predicted_counts == {"window": 1}
    assert result.image_results[0].supports_spatial_output is False
    assert result.aggregate_summary["exact_match_rate"] == pytest.approx(1.0)
    assert result.aggregate_summary["mean_mae"] == pytest.approx(0.0)


def test_counting_evaluator_derives_counts_with_confidence_threshold(
    evaluation_files,
) -> None:
    dataset = CocoDataset.from_path(evaluation_files.coco_json)
    capability = StubDetectionProvider(
        predictions=(
            DetectionPrediction("window", 0.9, (3.0, 2.0, 11.0, 10.0)),
            DetectionPrediction("window", 0.4, (12.0, 2.0, 18.0, 10.0)),
        )
    )

    result = evaluate_counting_records(
        dataset=dataset,
        records=[dataset.get_image_record(image_id=1)],
        capability=capability,
        classes_mode="present_only",
        counting_mode="detect_then_count",
        conf_threshold=0.5,
        continue_on_error=False,
    )

    assert capability.calls == [(('window',), False)]
    assert result.image_results[0].predicted_counts == {"window": 1}
    assert len(result.image_results[0].detection_predictions) == 2
    assert result.image_results[0].supports_spatial_output is True


def test_classification_evaluator_maps_rankings_and_aggregates(
    evaluation_files,
) -> None:
    dataset = ClassificationDataset.from_paths(
        classes_json_path=evaluation_files.classes_json,
        images_json_path=evaluation_files.images_json,
        label_key="name_en",
        display_key="name",
    )
    capability = StubClassificationProvider(
        queued_predictions=[
            (
                ClassificationPrediction("facade panel", 0.2, rank=2),
                ClassificationPrediction("window", 0.9, rank=1),
            ),
            (
                ClassificationPrediction("window", 0.8, rank=1),
                ClassificationPrediction("facade panel", 0.7, rank=2),
            ),
        ]
    )

    result = evaluate_classification_records(
        dataset=dataset,
        records=dataset.iter_images(),
        capability=capability,
        top_k=2,
        continue_on_error=False,
    )

    assert capability.calls == [
        (("window", "facade panel", "roof tile"), 2),
        (("window", "facade panel", "roof tile"), 2),
    ]
    assert result.image_results[0].pred_top1 == "window"
    assert result.image_results[0].pred_top1_display == "Fenster"
    assert result.aggregate_summary["top1_accuracy"] == pytest.approx(0.5)
    assert result.aggregate_summary["topk_accuracy"] == pytest.approx(1.0)
    assert set(result.per_class_df["gt_class"]) == {"window", "facade panel"}
