"""Native Google Gemini client and model-specific thinking configuration."""

from __future__ import annotations

import os
from typing import Any, Optional

from reusevision.domain import ProviderConfigurationError


DEFAULT_REASONING_EFFORT = "low"
VALID_REASONING_EFFORTS = ("xhigh", "high", "medium", "low", "minimal", "none")
DEFAULT_GEMINI_TEMPERATURE = 0.0


def normalize_reasoning_effort(reasoning_effort: Optional[str] = None) -> str:
    if reasoning_effort is None:
        return DEFAULT_REASONING_EFFORT
    normalized = reasoning_effort.strip().lower()
    if normalized not in VALID_REASONING_EFFORTS:
        raise ValueError(
            "Unsupported reasoning effort "
            f"'{reasoning_effort}'. Choose from: {', '.join(VALID_REASONING_EFFORTS)}."
        )
    return normalized


def normalize_gemini_model_name(model_name: str) -> str:
    normalized = model_name.strip()
    if not normalized:
        raise ValueError("Gemini model name must not be empty.")
    if "/" in normalized:
        return normalized.rsplit("/", 1)[-1]
    if normalized.lower() == "gemini":
        return "gemini-2.5-pro"
    return normalized


def _lowered_model_name(model_name: str) -> str:
    return normalize_gemini_model_name(model_name).lower()


def is_gemini_3_model(model_name: str) -> bool:
    return "gemini-3" in _lowered_model_name(model_name)


def is_gemini_25_model(model_name: str) -> bool:
    return "2.5" in _lowered_model_name(model_name)


def is_gemini_25_flash_model(model_name: str) -> bool:
    lowered = _lowered_model_name(model_name)
    return "2.5" in lowered and "flash" in lowered and "lite" not in lowered


def is_gemini_3_pro_model(model_name: str) -> bool:
    lowered = _lowered_model_name(model_name)
    return "gemini-3" in lowered and "pro" in lowered


def resolve_gemini_reasoning_effort(
    model_name: str,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
) -> Optional[str]:
    normalized = normalize_reasoning_effort(reasoning_effort)
    if is_gemini_3_model(model_name):
        if normalized in {"xhigh", "high"}:
            return "high"
        if normalized == "medium":
            return "medium"
        if normalized == "low":
            return "low"
        if normalized in {"minimal", "none"}:
            return "low" if is_gemini_3_pro_model(model_name) else "minimal"
        return normalized

    if normalized in {"xhigh", "high"}:
        return "high"
    if normalized == "medium":
        return "medium"
    if normalized in {"low", "minimal"}:
        return "low"
    if normalized == "none":
        return "none" if is_gemini_25_flash_model(model_name) else "low"
    return normalized


def resolve_gemini_thinking_budget(
    model_name: str,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
) -> Optional[int]:
    effective = resolve_gemini_reasoning_effort(model_name, reasoning_effort)
    if not is_gemini_25_model(model_name):
        return None
    lowered = _lowered_model_name(model_name)
    if effective == "none":
        return 0
    if effective == "low":
        if "pro" in lowered:
            return 128
        if "lite" in lowered:
            return 512
        return 1024
    if effective == "medium":
        if "pro" in lowered:
            return 4096
        if "lite" in lowered:
            return 2048
        return 4096
    if effective == "high":
        return 16384 if "pro" in lowered else 8192
    return None


def resolve_gemini_thinking_level(
    model_name: str,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
) -> Optional[str]:
    if not is_gemini_3_model(model_name):
        return None
    effective = resolve_gemini_reasoning_effort(model_name, reasoning_effort)
    return effective if effective in {"minimal", "low", "medium", "high"} else None


def build_gemini_generation_config(
    *,
    model_name: str,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
) -> Any:
    try:
        from google.genai import types
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Python dependency: google-genai. Install the Gemini provider dependencies."
        ) from exc

    config_kwargs: dict[str, Any] = {"temperature": DEFAULT_GEMINI_TEMPERATURE}
    thinking_level = resolve_gemini_thinking_level(model_name, reasoning_effort)
    thinking_budget = resolve_gemini_thinking_budget(model_name, reasoning_effort)
    if thinking_level is not None:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=thinking_level
        )
    elif thinking_budget is not None:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_budget=thinking_budget
        )
    return types.GenerateContentConfig(**config_kwargs)


def require_gemini_api_key() -> str:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    raise ProviderConfigurationError(
        "GEMINI_API_KEY or GOOGLE_API_KEY is not set. Add one to the environment or inject a client."
    )


def create_gemini_client(*, api_key: Optional[str] = None) -> Any:
    try:
        from google import genai
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Python dependency: google-genai. Install the Gemini provider dependencies."
        ) from exc
    return genai.Client(api_key=api_key or require_gemini_api_key())


def token_usage_from_response(response: Any) -> dict[str, int | float]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {}
    aliases = {
        "prompt_token_count": "prompt_tokens",
        "candidates_token_count": "completion_tokens",
        "total_token_count": "total_tokens",
        "thoughts_token_count": "reasoning_tokens",
    }
    normalized: dict[str, int | float] = {}
    for source_name, target_name in aliases.items():
        value = (
            usage.get(source_name)
            if isinstance(usage, dict)
            else getattr(usage, source_name, None)
        )
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            normalized[target_name] = value
    return normalized
