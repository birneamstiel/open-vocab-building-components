from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from reusevision.domain import (
    ClassificationPrediction,
    ClassificationResult,
    CountPrediction,
    CountResult,
    DetectionPrediction,
    InferenceIssue,
    InferenceMetadata,
    SegmentationMask,
)


def metadata(*, image_size_wh: tuple[int, int] = (20, 10)) -> InferenceMetadata:
    return InferenceMetadata(
        provider="stub",
        model="stub-model",
        input_size_wh=image_size_wh,
    )


def test_segmentation_mask_serializes_each_supported_rle_representation() -> None:
    compressed = SegmentationMask(size_hw=(2, 3), counts=b"encoded")
    uncompressed = SegmentationMask(size_hw=(2, 3), counts=(0, 2, 4))

    assert compressed.as_coco_rle() == {
        "size": [2, 3],
        "counts": "encoded",
    }
    assert compressed.as_coco_rle(decode_bytes=False)["counts"] == b"encoded"
    assert uncompressed.as_coco_rle() == {
        "size": [2, 3],
        "counts": [0, 2, 4],
    }


@pytest.mark.parametrize("size_hw", [(0, 2), (2, 0), (-1, 2), (2, -1)])
def test_segmentation_mask_requires_positive_dimensions(
    size_hw: tuple[int, int],
) -> None:
    with pytest.raises(ValueError, match="dimensions must be positive"):
        SegmentationMask(size_hw=size_hw, counts="encoded")


@pytest.mark.parametrize("counts", ["", b"", ()])
def test_segmentation_mask_rejects_empty_rle_counts(counts: object) -> None:
    with pytest.raises(ValueError, match="counts must not be empty"):
        SegmentationMask(size_hw=(2, 3), counts=counts)  # type: ignore[arg-type]


@pytest.mark.parametrize("counts", [123, [0, 2, 4], (0, -1, 7), (False, 6)])
def test_segmentation_mask_rejects_values_outside_the_rle_contract(
    counts: object,
) -> None:
    with pytest.raises(ValueError, match="RLE counts"):
        SegmentationMask(size_hw=(2, 3), counts=counts)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"provider": " ", "model": "m", "input_size_wh": (1, 1)}, "provider"),
        ({"provider": "p", "model": " ", "input_size_wh": (1, 1)}, "model"),
        ({"provider": "p", "model": "m", "input_size_wh": (0, 1)}, "dimensions"),
        (
            {
                "provider": "p",
                "model": "m",
                "input_size_wh": (1, 1),
                "elapsed_seconds": -0.01,
            },
            "elapsed_seconds",
        ),
    ],
)
def test_inference_metadata_rejects_invalid_identity_size_and_timing(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        InferenceMetadata(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("confidence", [-0.01, 1.01, float("nan"), float("inf")])
def test_detection_prediction_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        DetectionPrediction(
            label="window",
            confidence=confidence,
            bbox_xyxy=(0.0, 0.0, 1.0, 1.0),
        )


@pytest.mark.parametrize(
    "bbox",
    [
        (-1.0, 0.0, 2.0, 2.0),
        (0.0, -1.0, 2.0, 2.0),
        (1.0, 0.0, 1.0, 2.0),
        (0.0, 2.0, 1.0, 1.0),
        (0.0, 0.0, float("nan"), 1.0),
    ],
)
def test_detection_prediction_rejects_invalid_absolute_xyxy_boxes(
    bbox: tuple[float, float, float, float],
) -> None:
    with pytest.raises(ValueError, match="bbox_xyxy"):
        DetectionPrediction(label="window", confidence=0.5, bbox_xyxy=bbox)


@pytest.mark.parametrize(
    "counts",
    [
        {"window": -1},
        {"window": 1.5},
        {"window": True},
        {" ": 1},
    ],
)
def test_count_prediction_rejects_invalid_counts(counts: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        CountPrediction(counts=counts)  # type: ignore[arg-type]


def test_count_result_exposes_normalized_counts_without_copying_them() -> None:
    prediction = CountPrediction(counts={"window": 2})
    result = CountResult(prediction=prediction, metadata=metadata())

    assert result.counts is prediction.counts


@pytest.mark.parametrize(
    ("score", "rank"),
    [(-0.01, 1), (1.01, 1), (float("nan"), 1), (0.5, 0), (0.5, True)],
)
def test_classification_prediction_rejects_invalid_scores_and_ranks(
    score: float, rank: int
) -> None:
    with pytest.raises(ValueError):
        ClassificationPrediction(label="window", score=score, rank=rank)


@pytest.mark.parametrize(
    ("predictions", "message"),
    [
        (
            (
                ClassificationPrediction("window", 0.9, 1),
                ClassificationPrediction("door", 0.8, 1),
            ),
            "rank",
        ),
        (
            (
                ClassificationPrediction("window", 0.9, 1),
                ClassificationPrediction("door", 0.8, 3),
            ),
            "contiguous",
        ),
        (
            (
                ClassificationPrediction("window", 0.9, 1),
                ClassificationPrediction("window", 0.8, 2),
            ),
            "label",
        ),
        (
            (
                ClassificationPrediction("window", 0.4, 1),
                ClassificationPrediction("door", 0.8, 2),
            ),
            "score",
        ),
    ],
    ids=("duplicate-rank", "gapped-rank", "duplicate-label", "score-order"),
)
def test_classification_result_rejects_invalid_rankings(
    predictions: tuple[ClassificationPrediction, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ClassificationResult(predictions=predictions, metadata=metadata())


def test_classification_result_accepts_empty_and_well_ordered_rankings() -> None:
    empty = ClassificationResult(predictions=(), metadata=metadata())
    ordered = ClassificationResult(
        predictions=(
            ClassificationPrediction("window", 0.9, 1),
            ClassificationPrediction("door", 0.8, 2),
            ClassificationPrediction("roof", 0.8, 3),
        ),
        metadata=metadata(),
    )

    assert empty.predictions == ()
    assert [prediction.rank for prediction in ordered.predictions] == [1, 2, 3]


def test_inference_issue_requires_a_code_and_message_and_exposes_context() -> None:
    with pytest.raises(ValueError, match="issue code"):
        InferenceIssue(code="", message="bad response")
    with pytest.raises(ValueError, match="issue message"):
        InferenceIssue(code="bad_response", message=" ")

    issue = InferenceIssue(
        code="bad_response",
        message="bad response",
        metadata={"native_key": "value"},
    )
    assert issue.context == {"native_key": "value"}


def test_domain_values_are_frozen() -> None:
    prediction = DetectionPrediction(
        label="window",
        confidence=0.5,
        bbox_xyxy=(0.0, 0.0, 1.0, 1.0),
    )

    with pytest.raises(FrozenInstanceError):
        prediction.label = "door"  # type: ignore[misc]
