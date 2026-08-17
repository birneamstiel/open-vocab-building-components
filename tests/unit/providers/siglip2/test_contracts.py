from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PIL import Image

from reusevision.providers.siglip2.classification import Siglip2ClassificationProvider
from reusevision.providers.siglip2.runtime import (
    DEFAULT_SIGLIP2_MODEL,
    Siglip2Runtime,
    apply_huggingface_token_aliases,
    configure_siglip2_cache_dir,
    load_siglip2_runtime,
)


class RecordingPipeline:
    def __init__(self, predictions: list[Any]) -> None:
        self.predictions = predictions
        self.calls: list[dict[str, Any]] = []

    def __call__(self, image: Image.Image, **kwargs: Any) -> list[Any]:
        self.calls.append({"image": image, **kwargs})
        return self.predictions


def test_default_model_is_an_explicit_hugging_face_identifier() -> None:
    assert DEFAULT_SIGLIP2_MODEL == "google/siglip2-so400m-patch14-384"


def test_stubbed_pipeline_normalizes_valid_predictions_and_isolates_bad_items() -> None:
    pipeline = RecordingPipeline(
        [
            {"label": "window", "score": 0.9},
            "not-a-mapping",
            {"label": "unknown", "score": 0.8},
            {"label": "window", "score": 0.7},
            {"label": "door", "score": float("nan")},
            {"label": "door", "score": 0.6},
        ]
    )
    runtime = Siglip2Runtime(
        pipeline=pipeline,
        model_name="local/siglip2-test",
        cache_dir=Path("/cache/siglip2"),
    )
    provider = Siglip2ClassificationProvider(
        "configured/model", runtime=runtime, cache_dir="ignored"
    )

    result = provider.classify(Image.new("L", (12, 8)), ["window", "door"], top_k=2)

    assert len(pipeline.calls) == 1
    assert pipeline.calls[0]["image"].mode == "RGB"
    assert pipeline.calls[0]["image"].size == (12, 8)
    assert pipeline.calls[0]["candidate_labels"] == ["window", "door"]
    assert [prediction.label for prediction in result.predictions] == [
        "window",
        "door",
    ]
    assert [prediction.score for prediction in result.predictions] == [0.9, 0.6]
    assert [prediction.rank for prediction in result.predictions] == [1, 2]
    assert [prediction.metadata for prediction in result.predictions] == [
        {"native_index": 0},
        {"native_index": 5},
    ]
    assert [issue.index for issue in result.issues] == [1, 2, 3, 4]
    assert all(issue.code == "invalid_siglip2_prediction" for issue in result.issues)
    assert result.metadata.provider == "siglip2"
    assert result.metadata.model == "local/siglip2-test"
    assert result.metadata.input_size_wh == (12, 8)
    assert result.metadata.extra == {
        "cache_dir": "/cache/siglip2",
        "candidate_count": 2,
        "requested_prediction_count": 2,
    }
    assert result.raw_response["model_name"] == "local/siglip2-test"
    assert result.raw_response["candidate_labels"] == ["window", "door"]


def test_missing_score_is_a_recoverable_issue_not_a_run_failure() -> None:
    pipeline = RecordingPipeline([{"label": "window"}, {"label": "door", "score": 0.6}])
    runtime = Siglip2Runtime(
        pipeline=pipeline,
        model_name="test/model",
        cache_dir=Path("cache"),
    )

    result = Siglip2ClassificationProvider(runtime=runtime).classify(
        Image.new("RGB", (4, 3)), ["window", "door"], top_k=2
    )

    assert [prediction.label for prediction in result.predictions] == ["door"]
    assert result.predictions[0].rank == 1
    assert [(issue.code, issue.label, issue.index) for issue in result.issues] == [
        ("invalid_siglip2_prediction", "window", 0)
    ]


def test_top_k_and_candidate_validation_happen_before_runtime_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_loader(**kwargs: Any) -> Siglip2Runtime:
        calls.append(kwargs)
        raise AssertionError("runtime should not load for invalid input")

    monkeypatch.setattr(
        "reusevision.providers.siglip2.classification.load_siglip2_runtime",
        fake_loader,
    )
    provider = Siglip2ClassificationProvider(cache_dir="cache")

    with pytest.raises(ValueError, match="top_k"):
        provider.classify(Image.new("RGB", (4, 3)), ["window"], top_k=0)
    with pytest.raises(ValueError, match="At least one candidate"):
        provider.classify(Image.new("RGB", (4, 3)), [], top_k=1)

    assert calls == []


def test_runtime_loading_is_lazy_and_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = Siglip2Runtime(
        pipeline=RecordingPipeline([]),
        model_name="loaded/model",
        cache_dir=Path("loaded-cache"),
    )
    calls: list[dict[str, Any]] = []

    def fake_loader(**kwargs: Any) -> Siglip2Runtime:
        calls.append(kwargs)
        return runtime

    monkeypatch.setattr(
        "reusevision.providers.siglip2.classification.load_siglip2_runtime",
        fake_loader,
    )
    provider = Siglip2ClassificationProvider(
        "configured/model", cache_dir="configured-cache"
    )

    assert calls == []
    assert provider.runtime is runtime
    assert provider.runtime is runtime
    assert calls == [
        {"model_name": "configured/model", "cache_dir": "configured-cache"}
    ]


def test_hugging_face_environment_alias_and_cache_setup_are_dependency_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("TRANSFORMERS_CACHE", raising=False)

    apply_huggingface_token_aliases()
    cache_path = configure_siglip2_cache_dir(tmp_path / "cache")

    assert cache_path == (tmp_path / "cache").resolve()
    assert cache_path.is_dir()
    assert __import__("os").environ["HUGGINGFACE_HUB_TOKEN"] == "test-token"
    assert __import__("os").environ["HF_HOME"] == str(cache_path)
    assert __import__("os").environ["TRANSFORMERS_CACHE"] == str(cache_path)


def test_runtime_loader_uses_a_native_shaped_transformers_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    pipeline_sentinel = object()
    transformers_stub = ModuleType("transformers")

    def pipeline_factory(**kwargs: Any) -> object:
        calls.append(kwargs)
        return pipeline_sentinel

    transformers_stub.pipeline = pipeline_factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers_stub)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("TRANSFORMERS_CACHE", raising=False)

    runtime = load_siglip2_runtime("test/model", tmp_path / "hf-cache")

    assert calls == [
        {
            "model": "test/model",
            "task": "zero-shot-image-classification",
            "model_kwargs": {"cache_dir": str((tmp_path / "hf-cache").resolve())},
        }
    ]
    assert runtime.pipeline is pipeline_sentinel
    assert runtime.model_name == "test/model"
    assert runtime.cache_dir == (tmp_path / "hf-cache").resolve()
