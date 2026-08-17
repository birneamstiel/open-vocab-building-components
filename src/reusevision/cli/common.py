"""Small helpers shared by task command-line interfaces."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

from reusevision.config import (
    EnvLoadResult,
    load_env_file,
    require_any_env_var,
    require_env_var,
)
from reusevision.reporting import WandbReporter


def add_environment_and_reporting_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file containing provider and W&B credentials.",
    )
    parser.add_argument(
        "--wandb-project",
        default=None,
        help="Optional Weights & Biases project. Omit for local-only reporting.",
    )


def load_cli_environment(path: Path | None) -> EnvLoadResult | None:
    loaded = load_env_file(path)
    if loaded is not None:
        print(f"Loaded environment variables from {loaded.path}")
    return loaded


def explicit_env_scope(
    path: Path | None,
    loaded: EnvLoadResult | None,
) -> EnvLoadResult | None:
    """Return a credential scope only when the user explicitly selected a file."""

    return loaded if path is not None else None


def resolve_provider_api_key(
    provider: str,
    *,
    env_scope: EnvLoadResult | None,
) -> str | None:
    """Resolve credentials that an explicitly selected env file must supply.

    With no explicit scope, providers retain their normal lazy ambient-environment
    lookup. Local providers do not require an API credential.
    """

    if env_scope is None:
        return None
    if provider == "openrouter":
        return require_env_var("OPENROUTER_API_KEY", env_scope)
    if provider == "gemini":
        return require_any_env_var(
            ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            env_scope,
        )[1]
    return None


def create_reporter(
    *,
    project: str | None,
    run_dir: Path,
    config: Mapping[str, Any],
    job_type: str,
    tags: Sequence[str],
    env_scope: EnvLoadResult | None = None,
) -> WandbReporter:
    if project is None or not project.strip():
        return WandbReporter.disabled()
    if env_scope is not None:
        require_env_var("WANDB_API_KEY", env_scope)
    return WandbReporter.start(
        project=project.strip(),
        run_dir=run_dir,
        config=config,
        job_type=job_type,
        tags=tags,
        required=True,
    )


def validate_probability(value: float | None, *, option: str) -> float | None:
    if value is None:
        return None
    resolved = float(value)
    if not 0.0 <= resolved <= 1.0:
        raise ValueError(f"{option} must be within [0.0, 1.0].")
    return resolved


def validate_positive(value: int | None, *, option: str) -> int | None:
    if value is not None and value < 1:
        raise ValueError(f"{option} must be >= 1.")
    return value
