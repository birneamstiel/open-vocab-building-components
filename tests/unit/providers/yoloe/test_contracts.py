from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pycocotools.mask as mask_utils
import pytest
from PIL import Image

from reusevision.providers.yoloe.detection import (
    YoloeDetectionProvider,
    normalize_yoloe_response,
)
from reusevision.providers.yoloe.runtime import (
    DEFAULT_YOLOE_MODEL,
    YoloeRuntime,
    load_yoloe_runtime,
    resolve_yoloe_model_name,
    run_yoloe_inference,
    serialize_yoloe_result,
)


class NativeTensor:
    """Small Torch-tensor-shaped value for serialization tests."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def detach(self) -> NativeTensor:
        return self

    def cpu(self) -> NativeTensor:
        return self

    def tolist(self) -> Any:
        return self.value


class NativePolygon:
    def __init__(self, points: list[list[float]]) -> None:
        self.points = points

    def tolist(self) -> list[list[float]]:
        return self.points


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        (None, DEFAULT_YOLOE_MODEL),
        ("", DEFAULT_YOLOE_MODEL),
        (" s ", "yoloe-11s-seg.pt"),
        ("SMALL", "yoloe-11s-seg.pt"),
        ("m", "yoloe-11m-seg.pt"),
        ("large", "yoloe-11l-seg.pt"),
        (" custom-checkpoint.pt ", "custom-checkpoint.pt"),
    ],
)
def test_model_aliases_resolve_without_importing_ultralytics(
    model_name: str | None, expected: str
) -> None:
    assert resolve_yoloe_model_name(model_name) == expected


def test_native_result_serialization_normalizes_boxes_labels_scores_and_polygons() -> (
    None
):
    result = SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=NativeTensor([[2, 1, 8, 9], [-2, -1, 12, 11]]),
            conf=NativeTensor([0.8, 0.6]),
            cls=NativeTensor([1, 0]),
        ),
        names={0: "door", 1: "window"},
        masks=SimpleNamespace(
            xy=[
                NativePolygon([[2, 1], [8, 1], [8, 9], [2, 9]]),
                NativePolygon([[0, 0], [10, 0], [10, 10], [0, 10]]),
            ]
        ),
    )

    serialized = serialize_yoloe_result(result, ["door", "window"], (10, 10))

    assert serialized == {
        "orig_img_h": 10,
        "orig_img_w": 10,
        "pred_boxes": [[0.2, 0.1, 0.6, 0.8], [0.0, 0.0, 1.0, 1.0]],
        "pred_scores": [0.8, 0.6],
        "pred_labels": ["window", "door"],
        "pred_masks": [
            [2.0, 1.0, 8.0, 1.0, 8.0, 9.0, 2.0, 9.0],
            [0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0],
        ],
        "class_names": ["door", "window"],
    }


def test_normalization_scales_boxes_and_converts_polygon_to_full_image_rle() -> None:
    predictions, issues = normalize_yoloe_response(
        {
            "orig_img_h": 10,
            "orig_img_w": 20,
            "pred_labels": ["window"],
            "pred_scores": [0.8],
            "pred_boxes": [[0.1, 0.2, 0.4, 0.5]],
            "pred_masks": [[2, 2, 10, 2, 10, 7, 2, 7]],
        },
        candidate_labels=["window"],
        include_masks=True,
    )

    assert issues == ()
    assert len(predictions) == 1
    prediction = predictions[0]
    assert prediction.bbox_xyxy == pytest.approx((2.0, 2.0, 10.0, 7.0))
    assert prediction.metadata == {"native_index": 0}
    assert prediction.mask is not None
    assert prediction.mask.size_hw == (10, 20)
    decoded = mask_utils.decode(prediction.mask.as_coco_rle())
    assert decoded.shape == (10, 20)
    assert int(decoded.sum()) > 0


def test_malformed_native_rows_become_indexed_recoverable_issues() -> None:
    predictions, issues = normalize_yoloe_response(
        {
            "orig_img_h": 10,
            "orig_img_w": 20,
            "pred_labels": ["window", "unknown", "door", "door"],
            "pred_scores": [0.9, 0.8, 0.7, 1.5],
            "pred_boxes": [
                [0.1, 0.2, 0.4, 0.5],
                [0.0, 0.0, 0.2, 0.2],
                [0.0, 0.0, 0.2],
                [0.5, 0.2, 0.2, 0.3],
            ],
        },
        candidate_labels=["window", "door"],
        include_masks=False,
    )

    assert [prediction.label for prediction in predictions] == ["window"]
    assert [issue.index for issue in issues] == [1, 2, 3]
    assert all(issue.code == "invalid_yoloe_detection" for issue in issues)


def test_parallel_array_mismatches_are_not_silently_truncated() -> None:
    predictions, issues = normalize_yoloe_response(
        {
            "orig_img_h": 10,
            "orig_img_w": 20,
            "pred_labels": ["window", "door"],
            "pred_scores": [0.9],
            "pred_boxes": [[0.1, 0.2, 0.4, 0.5], [0.6, 0.1, 0.2, 0.3]],
        },
        candidate_labels=["window", "door"],
        include_masks=False,
    )

    assert [prediction.label for prediction in predictions] == ["window"]
    assert [(issue.code, issue.index) for issue in issues] == [
        ("invalid_yoloe_detection", 1)
    ]
    assert "parallel" in issues[0].message.lower()


@pytest.mark.parametrize("polygon", [None, [2, 2, 10, 2]])
def test_missing_or_malformed_requested_polygon_preserves_bbox_and_emits_mask_issue(
    polygon: list[int] | None,
) -> None:
    predictions, issues = normalize_yoloe_response(
        {
            "orig_img_h": 10,
            "orig_img_w": 20,
            "pred_labels": ["window", "door"],
            "pred_scores": [0.9, 0.8],
            "pred_boxes": [[0.1, 0.2, 0.4, 0.5], [0.6, 0.1, 0.2, 0.3]],
            "pred_masks": [polygon, [12, 1, 16, 1, 16, 4, 12, 4]],
        },
        candidate_labels=["window", "door"],
        include_masks=True,
    )

    assert [prediction.label for prediction in predictions] == ["window", "door"]
    assert predictions[0].mask is None
    assert predictions[1].mask is not None
    assert [(issue.code, issue.index) for issue in issues] == [
        ("invalid_yoloe_mask", 0)
    ]
    assert "mask" in issues[0].message.lower() or "polygon" in issues[0].message.lower()


def test_runtime_executes_a_native_shaped_model_without_ultralytics_imports() -> None:
    native_result = SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=NativeTensor([[2, 1, 8, 9]]),
            conf=NativeTensor([0.8]),
            cls=NativeTensor([0]),
        ),
        names=["window"],
        masks=None,
    )

    class NativeModel:
        def __init__(self) -> None:
            self.embedding_requests: list[list[str]] = []
            self.class_updates: list[tuple[list[str], object]] = []
            self.calls: list[dict[str, Any]] = []

        def get_text_pe(self, labels: list[str]) -> object:
            self.embedding_requests.append(labels)
            return "embeddings"

        def set_classes(self, labels: list[str], embeddings: object) -> None:
            self.class_updates.append((labels, embeddings))

        def __call__(self, **kwargs: Any) -> list[Any]:
            self.calls.append(kwargs)
            return [native_result]

    model = NativeModel()
    runtime = YoloeRuntime(
        model=model,
        checkpoint_name="yoloe-test.pt",
        threshold=0.3,
    )

    serialized = run_yoloe_inference(
        Image.new("RGB", (10, 10)), ["window"], runtime, threshold=0.45
    )

    assert model.embedding_requests == [["window"]]
    assert model.class_updates == [(["window"], "embeddings")]
    assert model.calls[0]["conf"] == 0.45
    assert model.calls[0]["source"].size == (10, 10)
    assert serialized["pred_labels"] == ["window"]
    assert serialized["pred_boxes"] == [[0.2, 0.1, 0.6, 0.8]]
    assert serialized["pred_masks"] == [None]


def test_stubbed_provider_returns_canonical_predictions_and_runtime_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = YoloeRuntime(
        model=object(), checkpoint_name="yoloe-runtime.pt", threshold=0.1
    )
    calls: list[dict[str, Any]] = []

    def fake_inference(
        image: Image.Image,
        class_names: list[str],
        supplied_runtime: YoloeRuntime,
        threshold: float,
    ) -> dict[str, Any]:
        calls.append(
            {
                "size": image.size,
                "class_names": class_names,
                "runtime": supplied_runtime,
                "threshold": threshold,
            }
        )
        return {
            "orig_img_h": image.height,
            "orig_img_w": image.width,
            "pred_labels": ["window"],
            "pred_scores": [0.7],
            "pred_boxes": [[0.25, 0.25, 0.5, 0.5]],
            "pred_masks": [],
        }

    monkeypatch.setattr(
        "reusevision.providers.yoloe.detection.run_yoloe_inference", fake_inference
    )
    provider = YoloeDetectionProvider(
        "small", runtime=runtime, confidence_threshold=0.25
    )

    result = provider.predict_instances(Image.new("RGB", (20, 12)), ["window"])

    assert calls == [
        {
            "size": (20, 12),
            "class_names": ["window"],
            "runtime": runtime,
            "threshold": 0.25,
        }
    ]
    assert result.predictions[0].bbox_xyxy == pytest.approx((5, 3, 15, 9))
    assert result.metadata.provider == "yoloe"
    assert result.metadata.model == "yoloe-runtime.pt"
    assert result.metadata.input_size_wh == (20, 12)
    assert result.metadata.extra == {"confidence_threshold": 0.25}
    assert result.raw_response["pred_labels"] == ["window"]


def test_runtime_loading_is_lazy_cached_and_skipped_for_empty_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = YoloeRuntime(
        model=object(), checkpoint_name="yoloe-runtime.pt", threshold=0.1
    )
    calls: list[dict[str, Any]] = []

    def fake_loader(**kwargs: Any) -> YoloeRuntime:
        calls.append(kwargs)
        return runtime

    monkeypatch.setattr(
        "reusevision.providers.yoloe.detection.load_yoloe_runtime", fake_loader
    )
    provider = YoloeDetectionProvider("medium", confidence_threshold=0.2)

    empty_result = provider.predict_instances(Image.new("RGB", (5, 4)), [])

    assert empty_result.predictions == ()
    assert calls == []
    assert provider.runtime is runtime
    assert provider.runtime is runtime
    assert calls == [{"model_name": "yoloe-11m-seg.pt", "threshold": 0.2}]


def test_runtime_loader_resolves_alias_and_constructs_only_the_selected_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed: list[str] = []
    model_sentinel = object()

    class FakeYoloe:
        def __new__(cls, checkpoint_name: str) -> object:
            constructed.append(checkpoint_name)
            return model_sentinel

    monkeypatch.setattr(
        "reusevision.providers.yoloe.runtime.import_yoloe_class", lambda: FakeYoloe
    )

    runtime = load_yoloe_runtime("small", threshold=0.35)

    assert constructed == ["yoloe-11s-seg.pt"]
    assert runtime.model is model_sentinel
    assert runtime.checkpoint_name == "yoloe-11s-seg.pt"
    assert runtime.threshold == 0.35
