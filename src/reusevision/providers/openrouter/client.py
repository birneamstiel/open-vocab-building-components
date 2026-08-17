"""OpenRouter client creation and request primitives.

The OpenAI SDK import is deliberately deferred until a client must be created.
Tests and callers may inject any object implementing the used chat-completions
surface without installing or initializing the SDK.
"""

from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from PIL import Image

from reusevision.domain import ProviderConfigurationError, ProviderResponseError


DEFAULT_REASONING_EFFORT = "low"
VALID_REASONING_EFFORTS = ("xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class ModelConfig:
    family: str
    openrouter_model: str
    resize_long_edge: Optional[int] = 1024
    temperature: float = 0.1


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


def infer_model_config(model_name: str) -> ModelConfig:
    normalized = model_name.strip().lower()
    aliases = {
        "gemini": "google/gemini-2.5-pro",
        "gpt": "openai/gpt-4o",
        "qwen": "qwen/qwen2.5-vl-72b-instruct",
        "qwen2.5": "qwen/qwen2.5-vl-72b-instruct",
        "qwen3": "qwen/qwen3-vl-plus",
    }
    resolved_name = aliases.get(normalized, model_name)
    lowered_name = resolved_name.lower()
    if "gemini" in lowered_name:
        return ModelConfig(family="gemini", openrouter_model=resolved_name)
    if "qwen2.5" in lowered_name or "qwen-2.5" in lowered_name:
        return ModelConfig(family="qwen25", openrouter_model=resolved_name)
    if "qwen3" in lowered_name or "qwen-3" in lowered_name:
        return ModelConfig(family="qwen3", openrouter_model=resolved_name)
    return ModelConfig(family="generic_json", openrouter_model=resolved_name)


def require_openrouter_api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ProviderConfigurationError(
            "OPENROUTER_API_KEY is not set. Add it to the environment or inject a client."
        )
    return api_key


def create_openrouter_client(*, api_key: Optional[str] = None) -> Any:
    try:
        from openai import OpenAI
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing Python dependency: openai. Install the OpenRouter provider dependencies."
        ) from exc

    return OpenAI(
        api_key=api_key or require_openrouter_api_key(),
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": os.environ.get("OPENROUTER_APP_URL", "http://localhost"),
            "X-Title": os.environ.get("OPENROUTER_APP_NAME", "object-count-eval"),
        },
    )


def pil_to_data_url(image: Image.Image, image_format: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    base64_payload = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime_type = "image/png" if image_format.upper() == "PNG" else "image/jpeg"
    return f"data:{mime_type};base64,{base64_payload}"


def extract_json_text(response_text: str) -> str:
    stripped = response_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def response_content_to_text(content: Any) -> str:
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise ProviderResponseError(
            "The OpenRouter response did not contain a JSON text payload."
        )
    return content


def create_structured_completion(
    *,
    client: Any,
    model_config: ModelConfig,
    image: Image.Image,
    prompt: str,
    response_format: Mapping[str, Any],
    reasoning_effort: str,
) -> tuple[Any, str]:
    response = client.chat.completions.create(
        model=model_config.openrouter_model,
        temperature=model_config.temperature,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": pil_to_data_url(image)},
                    },
                ],
            }
        ],
        response_format=dict(response_format),
        extra_body={
            "reasoning": {"effort": normalize_reasoning_effort(reasoning_effort)},
            "provider": {"require_parameters": True},
        },
    )
    content = response_content_to_text(response.choices[0].message.content)
    return response, content


def token_usage_from_response(response: Any) -> dict[str, int | float]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if isinstance(usage, Mapping):
        source = usage
    else:
        source = {
            key: getattr(usage, key)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if getattr(usage, key, None) is not None
        }
    normalized: dict[str, int | float] = {}
    for key, value in source.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        normalized[str(key)] = value
    return normalized
