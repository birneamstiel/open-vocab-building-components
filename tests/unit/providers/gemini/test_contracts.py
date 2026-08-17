from __future__ import annotations

import base64
import io
from types import SimpleNamespace
from typing import Any

import pycocotools.mask as mask_utils
import pytest
from PIL import Image

from reusevision.domain import ProviderResponseError
from reusevision.providers.gemini.client import (
    normalize_gemini_model_name,
    resolve_gemini_reasoning_effort,
    resolve_gemini_thinking_budget,
    resolve_gemini_thinking_level,
    token_usage_from_response,
)
from reusevision.providers.gemini.detection import (
    GeminiDetectionProvider,
    normalize_detections,
    parse_gemini_detection_response,
)


class RecordingGeminiClient:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.requests: list[dict[str, Any]] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **request: Any) -> Any:
        self.requests.append(request)
        return self.response


def _png_data_url(*, size: tuple[int, int] = (2, 2), value: int = 255) -> str:
    buffer = io.BytesIO()
    Image.new("L", size, value).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        (" gemini ", "gemini-2.5-pro"),
        ("google/gemini-2.5-flash", "gemini-2.5-flash"),
        ("publishers/google/models/gemini-3-pro-preview", "gemini-3-pro-preview"),
        ("gemini-custom", "gemini-custom"),
    ],
)
def test_model_aliases_are_resolved_without_loading_the_google_sdk(
    model_name: str, expected: str
) -> None:
    assert normalize_gemini_model_name(model_name) == expected


def test_model_specific_reasoning_aliases_are_resolved() -> None:
    assert resolve_gemini_reasoning_effort("gemini-2.5-pro", "none") == "low"
    assert resolve_gemini_reasoning_effort("gemini-2.5-flash", "none") == "none"
    assert resolve_gemini_thinking_budget("gemini-2.5-flash", "medium") == 4096
    assert resolve_gemini_thinking_level("gemini-3-flash-preview", "minimal") == (
        "minimal"
    )


def test_parser_accepts_native_list_boxes_and_json_fences() -> None:
    parsed = parse_gemini_detection_response(
        """```json
        [{"label": "window", "box_2d": [100, 200, 800, 900]}]
        ```"""
    )

    assert parsed == {
        "detections": [
            {
                "label": "window",
                "box_2d": [100, 200, 800, 900],
            }
        ]
    }

    predictions, issues = normalize_detections(
        parsed,
        image_size_wh=(20, 10),
        candidate_labels=["window"],
        include_masks=False,
    )
    assert issues == ()
    assert predictions[0].bbox_xyxy == pytest.approx((4.0, 1.0, 18.0, 8.0))


def test_malformed_json_is_exposed_as_a_provider_response_error() -> None:
    with pytest.raises(ProviderResponseError, match="valid JSON"):
        parse_gemini_detection_response("not json")


def test_coordinate_normalization_clamps_to_original_image_and_isolates_bad_items() -> (
    None
):
    predictions, issues = normalize_detections(
        {
            "detections": [
                {
                    "label": "window",
                    "confidence": 0.75,
                    "box_2d": {
                        "xmin": -100,
                        "ymin": 200,
                        "xmax": 1100,
                        "ymax": 800,
                    },
                },
                {
                    "label": "door",
                    "confidence": 0.5,
                    "box_2d": {"xmin": 0, "ymin": 0, "xmax": 500, "ymax": 500},
                },
                {"label": "window", "confidence": 0.5},
                "not-an-object",
            ]
        },
        image_size_wh=(20, 10),
        candidate_labels=["window"],
        include_masks=False,
    )

    assert len(predictions) == 1
    assert predictions[0].bbox_xyxy == pytest.approx((0.0, 2.0, 20.0, 8.0))
    assert predictions[0].metadata == {"native_index": 0}
    assert [issue.index for issue in issues] == [1, 2, 3]
    assert all(issue.code == "invalid_gemini_detection" for issue in issues)


def test_explicit_zero_confidence_is_preserved() -> None:
    predictions, issues = normalize_detections(
        {
            "detections": [
                {
                    "label": "window",
                    "confidence": 0.0,
                    "box_2d": {"xmin": 0, "ymin": 0, "xmax": 500, "ymax": 500},
                }
            ]
        },
        image_size_wh=(20, 10),
        candidate_labels=["window"],
        include_masks=False,
    )

    assert issues == ()
    assert predictions[0].confidence == 0.0


def test_box_local_mask_becomes_a_full_original_image_coco_rle() -> None:
    predictions, issues = normalize_detections(
        {
            "detections": [
                {
                    "label": "window",
                    "confidence": 0.8,
                    "box_2d": {
                        "xmin": 250,
                        "ymin": 250,
                        "xmax": 750,
                        "ymax": 750,
                    },
                    "mask": _png_data_url(),
                }
            ]
        },
        image_size_wh=(8, 6),
        candidate_labels=["window"],
        include_masks=True,
    )

    assert issues == ()
    assert predictions[0].mask is not None
    assert predictions[0].mask.size_hw == (6, 8)
    decoded = mask_utils.decode(predictions[0].mask.as_coco_rle())
    assert decoded.shape == (6, 8)
    assert int(decoded.sum()) == 16


@pytest.mark.parametrize("mask_payload", [None, "not-base64"])
def test_missing_or_malformed_mask_is_a_recoverable_issue_and_keeps_the_box_prediction(
    mask_payload: str | None,
) -> None:
    detection = {
        "label": "window",
        "confidence": 0.8,
        "box_2d": {"xmin": 0, "ymin": 0, "xmax": 500, "ymax": 500},
    }
    if mask_payload is not None:
        detection["mask"] = mask_payload
    predictions, issues = normalize_detections(
        {"detections": [detection]},
        image_size_wh=(20, 10),
        candidate_labels=["window"],
        include_masks=True,
    )

    assert len(predictions) == 1
    assert predictions[0].mask is None
    assert [(issue.code, issue.index) for issue in issues] == [
        ("invalid_gemini_mask", 0)
    ]


def test_stubbed_provider_uses_original_coordinates_and_reports_resized_input_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = SimpleNamespace(
        text=('[{"label":"window","confidence":0.6,"box_2d":[250,250,750,750]}]'),
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=4,
            total_token_count=14,
            thoughts_token_count=3,
        ),
    )
    client = RecordingGeminiClient(response)
    monkeypatch.setattr(
        "reusevision.providers.gemini.detection.build_gemini_generation_config",
        lambda **kwargs: {"stub_config": kwargs},
    )
    provider = GeminiDetectionProvider(
        "google/gemini-2.5-flash", client=client, long_edge=100
    )

    result = provider.predict_instances(
        Image.new("RGB", (200, 100)), ["window"], include_masks=False
    )

    assert len(client.requests) == 1
    assert client.requests[0]["model"] == "gemini-2.5-flash"
    assert client.requests[0]["contents"][1].size == (100, 50)
    assert result.predictions[0].bbox_xyxy == pytest.approx((50, 25, 150, 75))
    assert result.metadata.provider == "gemini"
    assert result.metadata.model == "gemini-2.5-flash"
    assert result.metadata.input_size_wh == (100, 50)
    assert result.metadata.extra["original_image_size_wh"] == (200, 100)
    assert result.metadata.extra["reasoning_effort"] == "low"
    assert result.metadata.token_usage == {
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
        "reasoning_tokens": 3,
    }
    assert result.raw_response["response_json"]["detections"][0]["label"] == ("window")


def test_stubbed_provider_isolates_a_malformed_native_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = SimpleNamespace(
        text=(
            '[{"label":"window","confidence":0.6,'
            '"box_2d":[250,250,750,750]},'
            '{"label":"window","confidence":0.5,"box_2d":[0,0,500]}]'
        ),
        usage_metadata=None,
    )
    monkeypatch.setattr(
        "reusevision.providers.gemini.detection.build_gemini_generation_config",
        lambda **_kwargs: {},
    )
    provider = GeminiDetectionProvider(
        "gemini-2.5-flash",
        client=RecordingGeminiClient(response),
        long_edge=None,
    )

    result = provider.predict_instances(
        Image.new("RGB", (20, 10)), ["window"], include_masks=False
    )

    assert len(result.predictions) == 1
    assert result.predictions[0].bbox_xyxy == pytest.approx((5, 2.5, 15, 7.5))
    assert [(issue.code, issue.index) for issue in result.issues] == [
        ("invalid_gemini_detection", 1)
    ]


def test_client_loading_is_lazy_cached_and_skipped_for_empty_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    calls: list[str | None] = []

    def fake_create_client(*, api_key: str | None = None) -> object:
        calls.append(api_key)
        return sentinel

    monkeypatch.setattr(
        "reusevision.providers.gemini.detection.create_gemini_client",
        fake_create_client,
    )
    provider = GeminiDetectionProvider("gemini", api_key="secret")

    empty_result = provider.predict_instances(Image.new("RGB", (4, 3)), [])

    assert empty_result.predictions == ()
    assert calls == []
    assert provider.client is sentinel
    assert provider.client is sentinel
    assert calls == ["secret"]


def test_token_usage_accepts_mapping_and_sdk_attribute_shapes() -> None:
    assert token_usage_from_response(
        SimpleNamespace(
            usage_metadata={
                "prompt_token_count": 2,
                "candidates_token_count": 1.5,
                "total_token_count": 4,
                "thoughts_token_count": True,
            }
        )
    ) == {"prompt_tokens": 2, "completion_tokens": 1.5, "total_tokens": 4}
