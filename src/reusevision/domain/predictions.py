"""Provider-neutral inference values shared by providers and evaluators.

Detection boxes always use absolute ``(xmin, ymin, xmax, ymax)`` pixel
coordinates in the original image coordinate system. Segmentation masks are
full-original-image COCO RLEs with ``size_hw == (image_height, image_width)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple, Union


JsonScalar = Union[str, int, float, bool, None]
RleCounts = Union[str, bytes, Tuple[int, ...]]
BoundingBoxXYXY = Tuple[float, float, float, float]
ImageSizeWH = Tuple[int, int]
ImageSizeHW = Tuple[int, int]


def _validate_non_empty(value: str, *, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty.")


def _validate_score(value: float, *, field_name: str) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{field_name} must be finite and within [0, 1].")


@dataclass(frozen=True)
class SegmentationMask:
    """A full-image binary mask encoded as COCO run-length encoding."""

    size_hw: ImageSizeHW
    counts: RleCounts

    def __post_init__(self) -> None:
        height, width = self.size_hw
        if height <= 0 or width <= 0:
            raise ValueError("Segmentation mask dimensions must be positive.")
        if not isinstance(self.counts, (str, bytes, tuple)):
            raise ValueError("RLE counts must be compressed text/bytes or an integer tuple.")
        if not self.counts:
            raise ValueError("RLE counts must not be empty.")
        if isinstance(self.counts, tuple) and any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in self.counts
        ):
            raise ValueError("RLE counts must contain only non-negative integers.")

    def as_coco_rle(self, *, decode_bytes: bool = True) -> dict[str, Any]:
        """Return a JSON-compatible COCO RLE mapping when possible."""

        counts: Any = self.counts
        if decode_bytes and isinstance(counts, bytes):
            counts = counts.decode("utf-8")
        elif isinstance(counts, tuple):
            counts = list(counts)
        return {
            "size": [int(self.size_hw[0]), int(self.size_hw[1])],
            "counts": counts,
        }


@dataclass(frozen=True)
class InferenceMetadata:
    """Backend information that does not participate in task metrics."""

    provider: str
    model: str
    input_size_wh: ImageSizeWH
    elapsed_seconds: Optional[float] = None
    token_usage: Mapping[str, int | float] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty(self.provider, field_name="provider")
        _validate_non_empty(self.model, field_name="model")
        width, height = self.input_size_wh
        if width <= 0 or height <= 0:
            raise ValueError("Inference input dimensions must be positive.")
        if self.elapsed_seconds is not None and (
            not math.isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0.0
        ):
            raise ValueError("elapsed_seconds must be finite and non-negative.")


@dataclass(frozen=True)
class InferenceIssue:
    """A recoverable problem affecting one native prediction."""

    code: str
    message: str
    label: Optional[str] = None
    index: Optional[int] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty(self.code, field_name="issue code")
        _validate_non_empty(self.message, field_name="issue message")

    @property
    def context(self) -> Mapping[str, Any]:
        """Compatibility alias for callers that name issue details ``context``."""

        return self.metadata


@dataclass(frozen=True)
class DetectionPrediction:
    label: str
    confidence: float
    bbox_xyxy: BoundingBoxXYXY
    mask: Optional[SegmentationMask] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty(self.label, field_name="detection label")
        _validate_score(float(self.confidence), field_name="detection confidence")
        if len(self.bbox_xyxy) != 4:
            raise ValueError("bbox_xyxy must contain exactly four values.")
        xmin, ymin, xmax, ymax = (float(value) for value in self.bbox_xyxy)
        if not all(math.isfinite(value) for value in (xmin, ymin, xmax, ymax)):
            raise ValueError("bbox_xyxy values must be finite.")
        if xmin < 0.0 or ymin < 0.0:
            raise ValueError("bbox_xyxy minimum coordinates must be non-negative.")
        if xmax <= xmin or ymax <= ymin:
            raise ValueError("bbox_xyxy must have positive area.")


@dataclass(frozen=True)
class DetectionResult:
    predictions: Tuple[DetectionPrediction, ...]
    metadata: InferenceMetadata
    issues: Tuple[InferenceIssue, ...] = ()
    raw_response: Any = None


@dataclass(frozen=True)
class CountPrediction:
    counts: Mapping[str, int]
    confidence: Optional[float] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.confidence is not None:
            _validate_score(float(self.confidence), field_name="count confidence")
        for label, count in self.counts.items():
            _validate_non_empty(str(label), field_name="count label")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"Count for '{label}' must be a non-negative integer.")


@dataclass(frozen=True)
class CountResult:
    prediction: CountPrediction
    metadata: InferenceMetadata
    issues: Tuple[InferenceIssue, ...] = ()
    raw_response: Any = None

    @property
    def counts(self) -> Mapping[str, int]:
        """Convenient read-only access to the normalized class counts."""

        return self.prediction.counts


@dataclass(frozen=True)
class ClassificationPrediction:
    label: str
    score: float
    rank: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty(self.label, field_name="classification label")
        _validate_score(float(self.score), field_name="classification score")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("Classification rank must be an integer >= 1.")


@dataclass(frozen=True)
class ClassificationResult:
    predictions: Tuple[ClassificationPrediction, ...]
    metadata: InferenceMetadata
    issues: Tuple[InferenceIssue, ...] = ()
    raw_response: Any = None

    def __post_init__(self) -> None:
        labels = [prediction.label for prediction in self.predictions]
        if len(labels) != len(set(labels)):
            raise ValueError("Classification result labels must be unique.")
        ranks = [prediction.rank for prediction in self.predictions]
        if len(ranks) != len(set(ranks)):
            raise ValueError("Classification result ranks must be unique.")
        if sorted(ranks) != list(range(1, len(ranks) + 1)):
            raise ValueError(
                "Classification result ranks must be contiguous starting at 1."
            )
        ranked = sorted(self.predictions, key=lambda prediction: prediction.rank)
        if any(
            following.score > current.score + 1e-9
            for current, following in zip(ranked, ranked[1:])
        ):
            raise ValueError(
                "Classification result scores must be non-increasing by rank."
            )
