from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from reusevision.domain import ProviderResponseError
from reusevision.providers.openrouter.classification import (
    OpenRouterClassificationProvider,
    parse_classification_response,
    resolve_requested_prediction_count,
)
from reusevision.providers.openrouter.client import (
    extract_json_text,
    infer_model_config,
    normalize_reasoning_effort,
    response_content_to_text,
    token_usage_from_response,
)
from reusevision.providers.openrouter.counting import (
    OpenRouterCountProvider,
    parse_direct_count_response,
)
from reusevision.providers.openrouter.detection import (
    OpenRouterDetectionProvider,
    normalize_detections,
    parse_detection_response,
)


class RecordingClient:
    def __init__(self, payload: dict[str, Any], *, usage: object = None) -> None:
        self.payload = payload
        self.usage = usage
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create_completion)
        )

    def _create_completion(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(self.payload))
                )
            ],
            usage=self.usage,
        )


@pytest.mark.parametrize(
    ("model_name", "family", "resolved"),
    [
        ("gemini", "gemini", "google/gemini-2.5-pro"),
        ("qwen2.5", "qwen25", "qwen/qwen2.5-vl-72b-instruct"),
        ("qwen3", "qwen3", "qwen/qwen3-vl-plus"),
        ("vendor/custom-model", "generic_json", "vendor/custom-model"),
    ],
)
def test_model_aliases_resolve_to_a_parser_family_and_backend_name(
    model_name: str, family: str, resolved: str
) -> None:
    config = infer_model_config(model_name)

    assert config.family == family
    assert config.openrouter_model == resolved


def test_reasoning_effort_is_normalized_and_validated() -> None:
    assert normalize_reasoning_effort(None) == "low"
    assert normalize_reasoning_effort(" HIGH ") == "high"

    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        normalize_reasoning_effort("maximum")


def test_json_fences_and_multipart_text_are_normalized() -> None:
    assert extract_json_text('```json\n{"counts": {}}\n```') == '{"counts": {}}'
    assert response_content_to_text([{"text": '{"counts":'}, {"text": " {}}"}]) == (
        '{"counts": {}}'
    )


@pytest.mark.parametrize("content", [None, "", [], [{"text": ""}]])
def test_empty_response_content_raises_a_provider_error(content: object) -> None:
    with pytest.raises(ProviderResponseError, match="JSON text payload"):
        response_content_to_text(content)


def test_token_usage_normalizes_mapping_and_sdk_object_shapes() -> None:
    assert token_usage_from_response(
        SimpleNamespace(
            usage={
                "prompt_tokens": 3,
                "total_tokens": 5.0,
                "cached": True,
                "detail": "ignored",
            }
        )
    ) == {"prompt_tokens": 3, "total_tokens": 5.0}
    assert token_usage_from_response(
        SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=3,
                completion_tokens=2,
                total_tokens=5,
            )
        )
    ) == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert token_usage_from_response(SimpleNamespace()) == {}


@pytest.mark.parametrize(
    "parser,kwargs",
    [
        (parse_detection_response, {}),
        (parse_direct_count_response, {"classes": ["window"]}),
        (
            parse_classification_response,
            {"candidate_labels": ["window"], "requested_prediction_count": 1},
        ),
    ],
)
def test_malformed_json_is_reported_as_a_provider_response_error(
    parser: Any, kwargs: dict[str, object]
) -> None:
    with pytest.raises(ProviderResponseError, match="valid JSON"):
        parser("not json", **kwargs)


def test_detection_parser_accepts_fenced_json_and_rejects_wrong_envelopes() -> None:
    assert parse_detection_response('```json\n{"detections": []}\n```') == {
        "detections": []
    }

    with pytest.raises(ProviderResponseError, match="JSON object"):
        parse_detection_response("[]")
    with pytest.raises(ProviderResponseError, match="detections.*list"):
        parse_detection_response('{"detections": {}}')


def test_detection_normalization_scales_coordinates_and_isolates_bad_items() -> None:
    response = {
        "detections": [
            {
                "label": "window",
                "confidence": 0.75,
                "box_2d": {"xmin": 100, "ymin": 200, "xmax": 900, "ymax": 800},
            },
            {
                "label": "door",
                "confidence": 0.6,
                "box_2d": {"xmin": 0, "ymin": 0, "xmax": 500, "ymax": 500},
            },
            {
                "label": "window",
                "confidence": 0.6,
                "box_2d": {"xmin": 500, "ymin": 0, "xmax": 500, "ymax": 500},
            },
        ]
    }

    predictions, issues = normalize_detections(
        response,
        image_size_wh=(20, 10),
        candidate_labels=["window"],
        include_masks=False,
    )

    assert len(predictions) == 1
    assert predictions[0].label == "window"
    assert predictions[0].confidence == pytest.approx(0.75)
    assert predictions[0].bbox_xyxy == pytest.approx((2.0, 2.0, 18.0, 8.0))
    assert predictions[0].metadata == {"native_index": 0}
    assert [issue.index for issue in issues] == [1, 2]
    assert [issue.code for issue in issues] == [
        "invalid_openrouter_detection",
        "invalid_openrouter_detection",
    ]


def test_detection_normalization_creates_a_full_original_image_mask() -> None:
    response = {
        "detections": [
            {
                "label": "window",
                "confidence": 0.75,
                "box_2d": {"xmin": 100, "ymin": 200, "xmax": 900, "ymax": 800},
                "segmentation": {
                    "polygons": [[100, 200, 900, 200, 900, 800, 100, 800]]
                },
            }
        ]
    }

    predictions, issues = normalize_detections(
        response,
        image_size_wh=(20, 10),
        candidate_labels=["window"],
        include_masks=True,
    )

    assert issues == ()
    assert len(predictions) == 1
    assert predictions[0].mask is not None
    assert predictions[0].mask.size_hw == (10, 20)
    assert isinstance(predictions[0].mask.as_coco_rle()["counts"], str)


def test_detection_normalization_supports_qwen_point_pair_polygon_format() -> None:
    """Qwen 3.8's ``[[x, y], ...]`` polygon format is normalized."""
    response = {
        "detections": [
            {
                "label": "window",
                "confidence": 0.75,
                "box_2d": {"xmin": 100, "ymin": 200, "xmax": 900, "ymax": 800},
                "segmentation": {
                    "polygons": [[100, 200], [900, 200], [900, 800], [100, 800]]
                },
            }
        ]
    }

    predictions, issues = normalize_detections(
        response,
        image_size_wh=(20, 10),
        candidate_labels=["window"],
        include_masks=True,
    )

    assert issues == ()
    assert predictions[0].mask is not None


@pytest.mark.parametrize(
    "segmentation",
    [None, {"polygons": [[100, 200, 900, 200]]}],
)
def test_missing_or_malformed_requested_mask_preserves_bbox_and_emits_mask_issue(
    segmentation: object,
) -> None:
    response = {
        "detections": [
            {
                "label": "window",
                "confidence": 0.75,
                "box_2d": {"xmin": 100, "ymin": 200, "xmax": 900, "ymax": 800},
                "segmentation": segmentation,
            }
        ]
    }

    predictions, issues = normalize_detections(
        response,
        image_size_wh=(20, 10),
        candidate_labels=["window"],
        include_masks=True,
    )

    assert len(predictions) == 1
    assert predictions[0].bbox_xyxy == pytest.approx((2.0, 2.0, 18.0, 8.0))
    assert predictions[0].mask is None
    assert [(issue.code, issue.index) for issue in issues] == [
        ("invalid_openrouter_mask", 0)
    ]


def test_stubbed_detection_provider_returns_only_canonical_predictions() -> None:
    client = RecordingClient(
        {
            "detections": [
                {
                    "label": "window",
                    "confidence": 0.8,
                    "box_2d": {"xmin": 0, "ymin": 0, "xmax": 500, "ymax": 500},
                }
            ]
        },
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2, total_tokens=6),
    )
    provider = OpenRouterDetectionProvider("vendor/model", client=client)

    result = provider.predict_instances(
        Image.new("RGB", (20, 10)), ["window"], include_masks=False
    )

    assert len(client.requests) == 1
    assert result.predictions[0].bbox_xyxy == pytest.approx((0.0, 0.0, 10.0, 5.0))
    assert result.metadata.provider == "openrouter"
    assert result.metadata.input_size_wh == (20, 10)
    assert result.metadata.token_usage == {
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "total_tokens": 6,
    }
    assert client.requests[0]["extra_body"]["provider"] == {
        "require_parameters": True
    }


def test_empty_detection_labels_short_circuit_without_accessing_the_client() -> None:
    provider = OpenRouterDetectionProvider("vendor/model")

    result = provider.predict_instances(Image.new("RGB", (4, 3)), [])

    assert result.predictions == ()
    assert result.raw_response["response_json"] == {"detections": []}
    assert provider._client is None


def test_count_parser_fills_omitted_classes_and_returns_plain_integers() -> None:
    parsed = parse_direct_count_response(
        '{"counts": {"window": "2", "door": 1.0}}',
        classes=["window", "door", "roof"],
    )

    assert parsed == {"counts": {"window": 2, "door": 1, "roof": 0}}
    assert all(type(value) is int for value in parsed["counts"].values())


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ('{"counts": {"unknown": 1}}', "allowed class set"),
        ('{"counts": {"window": true}}', "must be an integer"),
        ('{"counts": {"window": -1}}', "non-negative"),
        ('{"counts": {"window": 1.5}}', "must be an integer"),
        ('{"counts": {"window": "NaN"}}', "finite"),
    ],
)
def test_count_parser_rejects_values_that_cannot_be_canonical_counts(
    payload: str, message: str
) -> None:
    with pytest.raises(ProviderResponseError, match=message):
        parse_direct_count_response(payload, classes=["window"])


def test_stubbed_count_provider_returns_a_canonical_result() -> None:
    client = RecordingClient({"counts": {"window": 2}})
    provider = OpenRouterCountProvider("vendor/model", client=client)

    result = provider.predict_counts(Image.new("RGB", (8, 6)), ["window"])

    assert result.counts == {"window": 2}
    assert result.metadata.provider == "openrouter"
    assert result.metadata.input_size_wh == (8, 6)
    assert len(client.requests) == 1


def test_requested_classification_count_is_bounded_by_available_labels() -> None:
    assert resolve_requested_prediction_count(["a", "b"], 10) == 2
    with pytest.raises(ValueError, match="top_k"):
        resolve_requested_prediction_count(["a"], 0)


def test_classification_parser_preserves_valid_rank_order() -> None:
    parsed = parse_classification_response(
        '{"predictions": [{"label": "window", "score": 0.8}, '
        '{"label": "door", "score": 0.2}]}',
        candidate_labels=["window", "door", "roof"],
        requested_prediction_count=2,
    )

    assert parsed == {
        "predictions": [
            {"label": "window", "score": 0.8},
            {"label": "door", "score": 0.2},
        ]
    }


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ('{"predictions": []}', "non-empty"),
        ('{"predictions": [{"label": "unknown", "score": 0.8}]}', "candidate set"),
        (
            (
                '{"predictions": [{"label": "window", "score": 0.8}, '
                '{"label": "window", "score": 0.2}]}'
            ),
            "unique",
        ),
        (
            (
                '{"predictions": [{"label": "window", "score": 0.2}, '
                '{"label": "door", "score": 0.8}]}'
            ),
            "sorted",
        ),
        ('{"predictions": [{"label": "window", "score": 2}]}', "within"),
    ],
)
def test_classification_parser_rejects_noncanonical_rankings(
    payload: str, message: str
) -> None:
    with pytest.raises(ProviderResponseError, match=message):
        parse_classification_response(
            payload,
            candidate_labels=["window", "door"],
            requested_prediction_count=2,
        )


def test_stubbed_classification_provider_assigns_one_based_ranks() -> None:
    client = RecordingClient(
        {
            "predictions": [
                {"label": "window", "score": 0.8},
                {"label": "door", "score": 0.2},
            ]
        }
    )
    provider = OpenRouterClassificationProvider("vendor/model", client=client)

    result = provider.classify(Image.new("RGB", (8, 6)), ["window", "door"], top_k=2)

    assert [(item.label, item.score, item.rank) for item in result.predictions] == [
        ("window", 0.8, 1),
        ("door", 0.2, 2),
    ]
    assert result.metadata.input_size_wh == (8, 6)
    assert result.metadata.extra["requested_prediction_count"] == 2
    assert len(client.requests) == 1
