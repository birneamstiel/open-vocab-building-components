from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from reusevision.providers.siglip2.runtime import (
    configure_siglip2_cache_dir,
    load_siglip2_runtime,
)


def test_configured_cache_dir_overrides_preexisting_hugging_face_locations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "old-hf"))
    monkeypatch.setenv("TRANSFORMERS_CACHE", str(tmp_path / "old-transformers"))
    requested = tmp_path / "requested-cache"

    resolved = configure_siglip2_cache_dir(requested)

    assert resolved == requested.resolve()
    assert resolved.is_dir()
    assert os.environ["HF_HOME"] == str(resolved)
    assert os.environ["TRANSFORMERS_CACHE"] == str(resolved)


def test_runtime_passes_cache_dir_to_all_pipeline_model_loads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, object]] = []
    transformers = ModuleType("transformers")

    def fake_pipeline(**kwargs):
        calls.append(kwargs)
        return object()

    transformers.pipeline = fake_pipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    requested = tmp_path / "requested-cache"

    runtime = load_siglip2_runtime("example/siglip2", requested)

    resolved = requested.resolve()
    assert calls == [
        {
            "model": "example/siglip2",
            "task": "zero-shot-image-classification",
            "model_kwargs": {"cache_dir": str(resolved)},
        }
    ]
    assert runtime.cache_dir == resolved
