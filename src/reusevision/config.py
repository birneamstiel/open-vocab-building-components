"""Shared configuration and environment-file handling.

Credential requirements remain owned by the provider or reporter that consumes
them.  This module only loads an explicitly selected environment file and offers
small validation helpers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


VALID_REASONING_EFFORTS = ("xhigh", "high", "medium", "low", "minimal", "none")
DEFAULT_REASONING_EFFORT = "low"


@dataclass(frozen=True)
class EnvLoadResult:
    path: Path
    loaded_keys: frozenset[str]


def load_env_file(path: str | Path | None = None) -> EnvLoadResult | None:
    """Load a simple dotenv file into ``os.environ``.

    An explicit missing path is an error.  With no path, ``.env`` in the current
    directory is used when present and otherwise no environment is loaded.
    Existing variables are intentionally overwritten to preserve the previous
    CLI behaviour.
    """

    candidate = Path(path).expanduser() if path is not None else Path.cwd() / ".env"
    if path is not None and not candidate.exists():
        raise FileNotFoundError(f"Environment file does not exist: {candidate}")
    if not candidate.exists():
        return None

    loaded: set[str] = set()
    with candidate.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :]
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            if key:
                os.environ[key] = value
                loaded.add(key)
    return EnvLoadResult(candidate.resolve(), frozenset(loaded))


def require_env_var(name: str, env_load: EnvLoadResult | None = None) -> str:
    value = os.environ.get(name, "").strip()
    if value and (env_load is None or name in env_load.loaded_keys):
        return value
    if env_load is not None:
        raise RuntimeError(f"{name} must be defined in the provided .env file: {env_load.path}")
    raise RuntimeError(f"{name} is not set.")


def require_any_env_var(
    names: Iterable[str],
    env_load: EnvLoadResult | None = None,
) -> tuple[str, str]:
    candidates = tuple(names)
    for name in candidates:
        value = os.environ.get(name, "").strip()
        if value and (env_load is None or name in env_load.loaded_keys):
            return name, value
    joined = " or ".join(candidates)
    if env_load is not None:
        raise RuntimeError(f"{joined} must be defined in the provided .env file: {env_load.path}")
    raise RuntimeError(f"{joined} is not set.")


def normalize_reasoning_effort(value: str | None) -> str:
    normalized = (value or DEFAULT_REASONING_EFFORT).strip().lower()
    if normalized not in VALID_REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning effort '{value}'. Choose from: "
            f"{', '.join(VALID_REASONING_EFFORTS)}."
        )
    return normalized

