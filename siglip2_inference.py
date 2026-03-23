from __future__ import annotations

import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Sequence

import requests
from PIL import Image

DEFAULT_SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"
DEFAULT_SIGLIP2_CACHE_DIR = ".hf_cache"


@dataclass
class Siglip2Runtime:
    pipeline: Any
    model_name: str
    cache_dir: Path


def apply_huggingface_token_aliases() -> None:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", hf_token)


def configure_siglip2_cache_dir(
    cache_dir: str | Path = DEFAULT_SIGLIP2_CACHE_DIR,
) -> Path:
    cache_path = Path(cache_dir).expanduser().resolve()
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_path))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_path))
    return cache_path


def load_siglip2_runtime(
    model_name: str = DEFAULT_SIGLIP2_MODEL,
    cache_dir: str | Path = DEFAULT_SIGLIP2_CACHE_DIR,
) -> Siglip2Runtime:
    apply_huggingface_token_aliases()
    cache_path = configure_siglip2_cache_dir(cache_dir)

    try:
        from transformers import pipeline
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Python dependency: transformers. Install project dependencies first."
        ) from exc

    try:
        inference_pipeline = pipeline(
            model=model_name,
            task="zero-shot-image-classification",
        )
    except OSError as exc:
        raise RuntimeError(
            "Failed to load the SigLIP2 model. If it is not cached locally yet, "
            "run this script with internet access so Hugging Face can download it.\n"
            f"Cache directory: {cache_path}\n"
            f"Original error: {exc}"
        ) from exc

    return Siglip2Runtime(
        pipeline=inference_pipeline,
        model_name=model_name,
        cache_dir=cache_path,
    )


def load_image(image_source: str | Path) -> Image.Image:
    image_source_str = str(image_source)
    if image_source_str.startswith(("http://", "https://")):
        response = requests.get(image_source_str, timeout=20)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    return Image.open(image_source_str).convert("RGB")


def _normalize_candidate_labels(candidate_labels: Sequence[str]) -> list[str]:
    normalized_labels: list[str] = []
    seen = set()
    for raw_label in candidate_labels:
        label = str(raw_label).strip()
        if not label:
            raise ValueError("Candidate labels must not be empty.")
        if label in seen:
            raise ValueError(f"Duplicate candidate label: {label}")
        seen.add(label)
        normalized_labels.append(label)
    if not normalized_labels:
        raise ValueError("At least one candidate label is required.")
    return normalized_labels


def run_siglip2_inference(
    runtime: Siglip2Runtime,
    image: Image.Image,
    candidate_labels: Sequence[str],
) -> dict[str, Any]:
    normalized_labels = _normalize_candidate_labels(candidate_labels)
    raw_predictions = runtime.pipeline(image, candidate_labels=normalized_labels)

    predictions = []
    for item in raw_predictions:
        label = str(item["label"])
        score = float(item["score"])
        predictions.append(
            {
                "label": label,
                "score": score,
            }
        )

    return {
        "model_name": runtime.model_name,
        "cache_dir": str(runtime.cache_dir),
        "candidate_labels": normalized_labels,
        "predictions": predictions,
        "top_prediction": predictions[0] if predictions else None,
    }
