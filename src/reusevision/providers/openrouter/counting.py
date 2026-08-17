"""OpenRouter direct-count provider."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Mapping, Optional, Sequence

from reusevision.domain import (
    CountPrediction,
    CountResult,
    ImageInput,
    InferenceMetadata,
    ProviderResponseError,
)
from reusevision.providers._images import load_rgb_image, normalize_candidate_labels

from .client import (
    DEFAULT_REASONING_EFFORT,
    create_openrouter_client,
    create_structured_completion,
    extract_json_text,
    infer_model_config,
    normalize_reasoning_effort,
    token_usage_from_response,
)


def build_direct_count_response_format(classes: Sequence[str]) -> dict[str, Any]:
    normalized_classes = [str(class_name) for class_name in classes]
    class_properties = {
        class_name: {"type": "integer", "minimum": 0}
        for class_name in normalized_classes
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "object_class_counts",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "counts": {
                        "type": "object",
                        "properties": class_properties,
                        "required": normalized_classes,
                        "additionalProperties": False,
                    }
                },
                "required": ["counts"],
                "additionalProperties": False,
            },
        },
    }


def build_direct_count_prompt(classes: Sequence[str]) -> str:
    allowed_classes_json = json.dumps(list(classes), ensure_ascii=False)
    return (
        "You are assisting in counting building construction products. Carefully examine the image "
        "and estimate how many visible instances of each allowed object class appear.\n\n"
        "Requirements:\n"
        "- Return JSON only.\n"
        "- Use only the allowed class names exactly as given.\n"
        "- Return integer counts.\n"
        "- Use 0 when a class is not visible.\n"
        "- Do not return boxes, coordinates, or prose.\n\n"
        f"Allowed object classes: {allowed_classes_json}\n"
    )


def parse_direct_count_response(
    response_text: str,
    *,
    classes: Sequence[str],
) -> dict[str, Any]:
    try:
        data = json.loads(extract_json_text(response_text))
    except json.JSONDecodeError as exc:
        raise ProviderResponseError("OpenRouter did not return valid JSON.") from exc
    if not isinstance(data, dict):
        raise ProviderResponseError(
            f"Expected a JSON object response, got {type(data).__name__}."
        )
    counts_payload = data.get("counts")
    if not isinstance(counts_payload, Mapping):
        raise ProviderResponseError("Structured output is missing a 'counts' object.")

    normalized_classes = [str(class_name) for class_name in classes]
    allowed_labels = set(normalized_classes)
    normalized_counts = {class_name: 0 for class_name in normalized_classes}
    for raw_label, raw_value in counts_payload.items():
        label = str(raw_label)
        if label not in allowed_labels:
            raise ProviderResponseError(
                f"Count label is not in the allowed class set: {label}"
            )
        if isinstance(raw_value, bool):
            raise ProviderResponseError(
                f"Count value must be an integer for label: {label}"
            )
        try:
            numeric_value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ProviderResponseError(
                f"Count value must be numeric for label: {label}"
            ) from exc
        if not math.isfinite(numeric_value) or numeric_value < 0.0:
            raise ProviderResponseError(
                f"Count value must be finite and non-negative for label: {label}"
            )
        if not numeric_value.is_integer():
            raise ProviderResponseError(
                f"Count value must be an integer for label: {label}"
            )
        normalized_counts[label] = int(numeric_value)
    return {"counts": normalized_counts}


class OpenRouterCountProvider:
    def __init__(
        self,
        model_name: str,
        *,
        client: Any = None,
        api_key: Optional[str] = None,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    ) -> None:
        self.model_config = infer_model_config(model_name)
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        self._client = client
        self._api_key = api_key

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = create_openrouter_client(api_key=self._api_key)
        return self._client

    def predict_counts(
        self,
        image: ImageInput,
        candidate_labels: Sequence[str],
    ) -> CountResult:
        labels = normalize_candidate_labels(candidate_labels, require_nonempty=False)
        pil_image = load_rgb_image(image)
        if not labels:
            metadata = InferenceMetadata(
                provider="openrouter",
                model=self.model_config.openrouter_model,
                input_size_wh=pil_image.size,
                extra={"reasoning_effort": self.reasoning_effort},
            )
            return CountResult(
                prediction=CountPrediction(counts={}),
                metadata=metadata,
                raw_response={"response_text": '{"counts": {}}', "response_json": {"counts": {}}},
            )

        started = time.perf_counter()
        response, content = create_structured_completion(
            client=self.client,
            model_config=self.model_config,
            image=pil_image,
            prompt=build_direct_count_prompt(labels),
            response_format=build_direct_count_response_format(labels),
            reasoning_effort=self.reasoning_effort,
        )
        elapsed = time.perf_counter() - started
        response_json = parse_direct_count_response(content, classes=labels)
        return CountResult(
            prediction=CountPrediction(counts=dict(response_json["counts"])),
            metadata=InferenceMetadata(
                provider="openrouter",
                model=self.model_config.openrouter_model,
                input_size_wh=pil_image.size,
                elapsed_seconds=elapsed,
                token_usage=token_usage_from_response(response),
                extra={
                    "model_family": self.model_config.family,
                    "reasoning_effort": self.reasoning_effort,
                },
            ),
            raw_response={"response_text": content, "response_json": response_json},
        )
