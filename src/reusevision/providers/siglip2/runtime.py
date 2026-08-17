"""Lazy Hugging Face SigLIP2 runtime."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    os.environ["HF_HOME"] = str(cache_path)
    os.environ["TRANSFORMERS_CACHE"] = str(cache_path)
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
            "Missing Python dependency: transformers. Install the SigLIP2 "
            "provider dependencies."
        ) from exc
    try:
        inference_pipeline = pipeline(
            model=model_name,
            task="zero-shot-image-classification",
            model_kwargs={"cache_dir": str(cache_path)},
        )
    except OSError as exc:
        raise RuntimeError(
            "Failed to load the SigLIP2 model. If it is not cached locally yet, "
            "run with internet access so Hugging Face can download it.\n"
            f"Cache directory: {cache_path}\n"
            f"Original error: {exc}"
        ) from exc
    return Siglip2Runtime(
        pipeline=inference_pipeline,
        model_name=model_name,
        cache_dir=cache_path,
    )
