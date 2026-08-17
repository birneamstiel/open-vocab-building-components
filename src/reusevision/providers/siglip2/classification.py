"""SigLIP2 zero-shot classification adapter."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Mapping, Optional, Sequence

from reusevision.domain import (
    ClassificationPrediction,
    ClassificationResult,
    ImageInput,
    InferenceIssue,
    InferenceMetadata,
)
from reusevision.providers._images import load_rgb_image, normalize_candidate_labels

from .runtime import (
    DEFAULT_SIGLIP2_CACHE_DIR,
    DEFAULT_SIGLIP2_MODEL,
    Siglip2Runtime,
    load_siglip2_runtime,
)


class Siglip2ClassificationProvider:
    def __init__(
        self,
        model_name: str = DEFAULT_SIGLIP2_MODEL,
        *,
        cache_dir: str | Path = DEFAULT_SIGLIP2_CACHE_DIR,
        runtime: Optional[Siglip2Runtime] = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._runtime = runtime

    @property
    def runtime(self) -> Siglip2Runtime:
        if self._runtime is None:
            self._runtime = load_siglip2_runtime(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
            )
        return self._runtime

    def classify(
        self,
        image: ImageInput,
        candidate_labels: Sequence[str],
        *,
        top_k: int,
    ) -> ClassificationResult:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        labels = normalize_candidate_labels(candidate_labels)
        pil_image = load_rgb_image(image)
        started = time.perf_counter()
        raw_predictions = self.runtime.pipeline(
            pil_image,
            candidate_labels=labels,
        )
        elapsed = time.perf_counter() - started
        allowed = set(labels)
        predictions: list[ClassificationPrediction] = []
        issues: list[InferenceIssue] = []
        seen: set[str] = set()
        for native_index, item in enumerate(raw_predictions):
            label: Optional[str] = None
            try:
                if not isinstance(item, Mapping):
                    raise ValueError("Each SigLIP2 prediction must be an object.")
                label = str(item.get("label", "")).strip()
                score = float(item["score"])
                if label not in allowed:
                    raise ValueError(
                        f"Prediction label is not in the allowed candidate set: {label}"
                    )
                if label in seen:
                    raise ValueError(f"Duplicate classification label: {label}")
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError(
                        f"Prediction score must be within [0, 1] for label: {label}"
                    )
                predictions.append(
                    ClassificationPrediction(
                        label=label,
                        score=score,
                        rank=len(predictions) + 1,
                        metadata={"native_index": native_index},
                    )
                )
                seen.add(label)
            except Exception as exc:
                issues.append(
                    InferenceIssue(
                        code="invalid_siglip2_prediction",
                        message=str(exc),
                        label=label,
                        index=native_index,
                    )
                )
        return ClassificationResult(
            predictions=tuple(predictions),
            metadata=InferenceMetadata(
                provider="siglip2",
                model=self.runtime.model_name,
                input_size_wh=pil_image.size,
                elapsed_seconds=elapsed,
                extra={
                    "cache_dir": str(self.runtime.cache_dir),
                    "candidate_count": len(labels),
                    "requested_prediction_count": min(top_k, len(labels)),
                },
            ),
            issues=tuple(issues),
            raw_response={
                "model_name": self.runtime.model_name,
                "cache_dir": str(self.runtime.cache_dir),
                "candidate_labels": labels,
                "predictions": list(raw_predictions),
            },
        )
