"""Small structural interfaces implemented by inference providers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol, Sequence, Union, runtime_checkable

from PIL import Image

from .predictions import ClassificationResult, CountResult, DetectionResult


ImageInput = Union[Image.Image, str, Path]


class Capability(str, Enum):
    DETECTION_BOXES = "detection_boxes"
    DETECTION_MASKS = "detection_masks"
    DIRECT_COUNT = "direct_count"
    CLASSIFICATION = "classification"


@dataclass(frozen=True)
class ProviderCapabilities:
    detection_boxes: bool = False
    detection_masks: bool = False
    direct_count: bool = False
    classification: bool = False

    @property
    def detect_then_count(self) -> bool:
        return self.detection_boxes

    def supports(self, capability: Capability | str) -> bool:
        resolved = capability if isinstance(capability, Capability) else Capability(capability)
        return {
            Capability.DETECTION_BOXES: self.detection_boxes,
            Capability.DETECTION_MASKS: self.detection_masks,
            Capability.DIRECT_COUNT: self.direct_count,
            Capability.CLASSIFICATION: self.classification,
        }[resolved]


@runtime_checkable
class DetectionProvider(Protocol):
    def predict_instances(
        self,
        image: ImageInput,
        candidate_labels: Sequence[str],
        *,
        include_masks: bool = False,
    ) -> DetectionResult:
        """Return canonical instance predictions for one image."""


@runtime_checkable
class DirectCountProvider(Protocol):
    def predict_counts(
        self,
        image: ImageInput,
        candidate_labels: Sequence[str],
    ) -> CountResult:
        """Return direct, non-spatial class counts for one image."""


@runtime_checkable
class ClassificationProvider(Protocol):
    def classify(
        self,
        image: ImageInput,
        candidate_labels: Sequence[str],
        *,
        top_k: int,
    ) -> ClassificationResult:
        """Return ranked class predictions for one image."""
