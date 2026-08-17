from __future__ import annotations

from pathlib import Path

import pytest

from reusevision.cli import common
from reusevision.config import load_env_file, require_env_var


def test_explicit_env_scope_rejects_ambient_provider_credential(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "ambient-key")
    env_file = tmp_path / "selected.env"
    env_file.write_text("UNRELATED=value\n", encoding="utf-8")
    loaded = load_env_file(env_file)
    assert loaded is not None

    with pytest.raises(RuntimeError, match="must be defined in the provided .env file"):
        common.resolve_provider_api_key("openrouter", env_scope=loaded)


def test_explicit_env_scope_passes_file_credential_and_supports_gemini_alias(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "ambient-key")
    env_file = tmp_path / "selected.env"
    env_file.write_text(
        "OPENROUTER_API_KEY=file-key\nGOOGLE_API_KEY=google-file-key\n",
        encoding="utf-8",
    )
    loaded = load_env_file(env_file)
    assert loaded is not None

    assert common.resolve_provider_api_key("openrouter", env_scope=loaded) == "file-key"
    assert (
        common.resolve_provider_api_key("gemini", env_scope=loaded)
        == "google-file-key"
    )


def test_no_explicit_scope_retains_ambient_environment_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "ambient-key")

    assert common.resolve_provider_api_key("openrouter", env_scope=None) is None
    assert require_env_var("OPENROUTER_API_KEY") == "ambient-key"


def test_explicit_env_scope_rejects_ambient_wandb_credential(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("WANDB_API_KEY", "ambient-key")
    env_file = tmp_path / "selected.env"
    env_file.write_text("OPENROUTER_API_KEY=file-key\n", encoding="utf-8")
    loaded = load_env_file(env_file)
    assert loaded is not None

    with pytest.raises(RuntimeError, match="WANDB_API_KEY must be defined"):
        common.create_reporter(
            project="example",
            run_dir=tmp_path,
            config={},
            job_type="evaluation",
            tags=(),
            env_scope=loaded,
        )


def test_only_a_selected_env_path_creates_an_explicit_credential_scope(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "selected.env"
    env_file.write_text("EXAMPLE=value\n", encoding="utf-8")
    loaded = load_env_file(env_file)
    assert loaded is not None

    assert common.explicit_env_scope(None, loaded) is None
    assert common.explicit_env_scope(env_file, loaded) is loaded
