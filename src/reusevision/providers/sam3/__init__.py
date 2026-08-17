"""SAM3 detection capability."""

from .detection import Sam3DetectionProvider
from .runtime import Sam3Runtime, load_sam3_runtime, run_sam3_multiclass_inference

__all__ = [
    "Sam3DetectionProvider",
    "Sam3Runtime",
    "load_sam3_runtime",
    "run_sam3_multiclass_inference",
]
