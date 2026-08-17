"""Dataset loaders used by the task evaluators."""

from .classification import (
    ClassificationClassCatalog,
    ClassificationDataset,
    ClassificationImageRecord,
)
from .coco import CocoDataset, VALID_CLASSES_MODES, normalize_classes_mode

__all__ = [
    "ClassificationClassCatalog",
    "ClassificationDataset",
    "ClassificationImageRecord",
    "CocoDataset",
    "VALID_CLASSES_MODES",
    "normalize_classes_mode",
]
