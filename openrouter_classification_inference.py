from __future__ import annotations

import json
import math
from typing import Any, Mapping, Optional, Sequence

from openai import OpenAI
from PIL import Image

from openrouter_counting_utils import (
    DEFAULT_REASONING_EFFORT,
    create_openrouter_client,
    extract_json_text,
    infer_model_config,
    normalize_reasoning_effort,
    pil_to_data_url,
)


def normalize_candidate_labels(candidate_labels: Sequence[str]) -> list[str]:
    normalized_labels: list[str] = []
    seen = set()
    for raw_label in candidate_labels:
        label = str(raw_label).strip()
        if not label:
            raise ValueError("Candidate labels must not be empty.")
        if label in seen:
            raise ValueError(f"Duplicate candidate label: {label}")
        seen.add(label)
        normalized_labels.append(label)
    if not normalized_labels:
        raise ValueError("At least one candidate label is required.")
    return normalized_labels


def resolve_requested_prediction_count(
    candidate_labels: Sequence[str],
    top_k: int,
) -> int:
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    return min(int(top_k), len(candidate_labels))


def build_classification_prompt(
    candidate_labels: Sequence[str],
    requested_prediction_count: int,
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
    candidate_labels: Sequence[str],
    requested_prediction_count: int,
) -> dict[str, Any]:
    prediction_item_schema = {
        "type": "object",
        "properties": {
            "label": {
                "type": "string",
                # "enum": list(candidate_labels),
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
    }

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
                        "items": prediction_item_schema,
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
    data = json.loads(extract_json_text(response_text))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object response, got {type(data).__name__}.")

    predictions = data.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("Structured output is missing a non-empty 'predictions' list.")
    if len(predictions) > requested_prediction_count:
        raise ValueError(
            "Structured output returned more predictions than requested: "
            f"{len(predictions)} > {requested_prediction_count}."
        )

    allowed_labels = set(candidate_labels)
    normalized_predictions: list[dict[str, Any]] = []
    seen_labels = set()
    previous_score: Optional[float] = None

    for item in predictions:
        if not isinstance(item, Mapping):
            raise ValueError("Each prediction must be a JSON object.")

        label = str(item.get("label", "")).strip()
        if not label:
            raise ValueError("Prediction label must not be empty.")
        if label not in allowed_labels:
            raise ValueError(f"Prediction label is not in the allowed candidate set: {label}")
        if label in seen_labels:
            raise ValueError(f"Prediction labels must be unique. Duplicate label: {label}")

        try:
            score = float(item.get("score"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Prediction score must be numeric for label: {label}") from exc
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise ValueError(f"Prediction score must be within [0, 1] for label: {label}")
        if previous_score is not None and score > previous_score + 1e-9:
            raise ValueError("Predictions must be sorted from most likely to least likely.")

        normalized_predictions.append(
            {
                "label": label,
                "score": score,
            }
        )
        seen_labels.add(label)
        previous_score = score

    return {"predictions": normalized_predictions}


def run_openrouter_classification_inference(
    image: Image.Image,
    candidate_labels: Sequence[str],
    model_name: str,
    *,
    top_k: int,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    client: Optional[OpenAI] = None,
) -> dict[str, Any]:
    normalized_labels = normalize_candidate_labels(candidate_labels)
    requested_prediction_count = resolve_requested_prediction_count(
        normalized_labels,
        top_k,
    )
    model_config = infer_model_config(model_name)
    prompt = build_classification_prompt(
        normalized_labels,
        requested_prediction_count,
    )
    response_format = build_classification_response_format(
        normalized_labels,
        requested_prediction_count,
    )
    image_data_url = pil_to_data_url(image)
    openrouter_client = client or create_openrouter_client()
    normalized_reasoning_effort = normalize_reasoning_effort(reasoning_effort)

    response = openrouter_client.chat.completions.create(
        model=model_config.openrouter_model,
        temperature=model_config.temperature,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        response_format=response_format,
        extra_body={
            "reasoning": {
                "effort": normalized_reasoning_effort,
            }
        },
    )

    content = response.choices[0].message.content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The OpenRouter response did not contain a JSON text payload.")

    response_json = parse_classification_response(
        content,
        candidate_labels=normalized_labels,
        requested_prediction_count=requested_prediction_count,
    )
    return {
        "response_text": content,
        "response_json": response_json,
        "predictions": response_json["predictions"],
        "model_config": model_config,
        "input_image_size_wh": image.size,
        "requested_prediction_count": requested_prediction_count,
    }
