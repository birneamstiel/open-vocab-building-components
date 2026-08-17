"""OpenRouter zero-shot classification provider."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Mapping, Optional, Sequence

from reusevision.domain import (
    ClassificationPrediction,
    ClassificationResult,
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


def resolve_requested_prediction_count(
    candidate_labels: Sequence[str], top_k: int
) -> int:
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    return min(int(top_k), len(candidate_labels))


def build_classification_prompt(
    candidate_labels: Sequence[str], requested_prediction_count: int
) -> str:
    allowed_labels_json = json.dumps(list(candidate_labels), ensure_ascii=False)
    return (
        "Classify the image using only the allowed labels.\n\n"
        "Requirements:\n"
        f"- Return between 1 and {requested_prediction_count} predictions.\n"
        "- Each prediction label must exactly match one allowed label string.\n"
        "- Sort predictions from most likely to least likely.\n"
        "- Each score must be a confidence value between 0 and 1.\n"
        "- Do not include prose outside the JSON response.\n\n"
        f"Allowed labels: {allowed_labels_json}\n"
    )


def build_classification_response_format(
    candidate_labels: Sequence[str], requested_prediction_count: int
) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "image_classification_predictions",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "predictions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {
                                    "type": "string",
                                    "description": "Exact class label from the allowed list.",
                                },
                                "score": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                },
                            },
                            "required": ["label", "score"],
                            "additionalProperties": False,
                        },
                        "minItems": 1,
                        "maxItems": requested_prediction_count,
                    }
                },
                "required": ["predictions"],
                "additionalProperties": False,
            },
        },
    }


def parse_classification_response(
    response_text: str,
    *,
    candidate_labels: Sequence[str],
    requested_prediction_count: int,
) -> dict[str, Any]:
    try:
        data = json.loads(extract_json_text(response_text))
    except json.JSONDecodeError as exc:
        raise ProviderResponseError("OpenRouter did not return valid JSON.") from exc
    if not isinstance(data, dict):
        raise ProviderResponseError(
            f"Expected a JSON object response, got {type(data).__name__}."
        )
    predictions = data.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ProviderResponseError(
            "Structured output is missing a non-empty 'predictions' list."
        )
    if len(predictions) > requested_prediction_count:
        raise ProviderResponseError(
            "Structured output returned more predictions than requested: "
            f"{len(predictions)} > {requested_prediction_count}."
        )

    allowed_labels = set(candidate_labels)
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    previous_score: Optional[float] = None
    for item in predictions:
        if not isinstance(item, Mapping):
            raise ProviderResponseError("Each prediction must be a JSON object.")
        label = str(item.get("label", "")).strip()
        if not label:
            raise ProviderResponseError("Prediction label must not be empty.")
        if label not in allowed_labels:
            raise ProviderResponseError(
                f"Prediction label is not in the allowed candidate set: {label}"
            )
        if label in seen:
            raise ProviderResponseError(
                f"Prediction labels must be unique. Duplicate label: {label}"
            )
        try:
            score = float(item.get("score"))
        except (TypeError, ValueError) as exc:
            raise ProviderResponseError(
                f"Prediction score must be numeric for label: {label}"
            ) from exc
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ProviderResponseError(
                f"Prediction score must be within [0, 1] for label: {label}"
            )
        if previous_score is not None and score > previous_score + 1e-9:
            raise ProviderResponseError(
                "Predictions must be sorted from most likely to least likely."
            )
        normalized.append({"label": label, "score": score})
        seen.add(label)
        previous_score = score
    return {"predictions": normalized}


class OpenRouterClassificationProvider:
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

    def classify(
        self,
        image: ImageInput,
        candidate_labels: Sequence[str],
        *,
        top_k: int,
    ) -> ClassificationResult:
        labels = normalize_candidate_labels(candidate_labels)
        requested_count = resolve_requested_prediction_count(labels, top_k)
        pil_image = load_rgb_image(image)
        started = time.perf_counter()
        response, content = create_structured_completion(
            client=self.client,
            model_config=self.model_config,
            image=pil_image,
            prompt=build_classification_prompt(labels, requested_count),
            response_format=build_classification_response_format(labels, requested_count),
            reasoning_effort=self.reasoning_effort,
        )
        elapsed = time.perf_counter() - started
        response_json = parse_classification_response(
            content,
            candidate_labels=labels,
            requested_prediction_count=requested_count,
        )
        predictions = tuple(
            ClassificationPrediction(
                label=item["label"],
                score=float(item["score"]),
                rank=rank,
            )
            for rank, item in enumerate(response_json["predictions"], start=1)
        )
        return ClassificationResult(
            predictions=predictions,
            metadata=InferenceMetadata(
                provider="openrouter",
                model=self.model_config.openrouter_model,
                input_size_wh=pil_image.size,
                elapsed_seconds=elapsed,
                token_usage=token_usage_from_response(response),
                extra={
                    "model_family": self.model_config.family,
                    "reasoning_effort": self.reasoning_effort,
                    "requested_prediction_count": requested_count,
                },
            ),
            raw_response={"response_text": content, "response_json": response_json},
        )
