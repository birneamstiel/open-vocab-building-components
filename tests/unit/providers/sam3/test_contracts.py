from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pycocotools.mask as mask_utils
import pytest
from PIL import Image

from reusevision.providers.sam3.detection import (
    Sam3DetectionProvider,
    normalize_sam3_response,
)
from reusevision.providers.sam3.runtime import Sam3Runtime, load_sam3_runtime
from tests.unit.providers.sam3.distribution_contract import (
    REQUIRED_SAM3_MODULE_PATHS,
    assert_sam3_distribution_complete,
)


class FakeDevice:
    def __init__(self, value: str = "cpu") -> None:
        self.value = value
        self.type = value

    def __str__(self) -> str:
        return self.value


def _encoded_rectangle_mask(
    *, image_size_wh: tuple[int, int], bbox_xyxy: tuple[int, int, int, int]
) -> bytes:
    width, height = image_size_wh
    xmin, ymin, xmax, ymax = bbox_xyxy
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[ymin:ymax, xmin:xmax] = 1
    return mask_utils.encode(np.asfortranarray(mask))["counts"]


def test_normalization_scales_boxes_and_preserves_full_image_rle_masks() -> None:
    mask_counts = _encoded_rectangle_mask(
        image_size_wh=(100, 50), bbox_xyxy=(10, 10, 50, 35)
    )

    predictions, issues = normalize_sam3_response(
        {
            "orig_img_h": 50,
            "orig_img_w": 100,
            "pred_labels": ["window"],
            "pred_scores": [0.85],
            "pred_boxes": [[0.1, 0.2, 0.4, 0.5]],
            "pred_masks": [mask_counts],
        },
        candidate_labels=["window"],
        include_masks=True,
    )

    assert issues == ()
    assert len(predictions) == 1
    prediction = predictions[0]
    assert prediction.bbox_xyxy == pytest.approx((10.0, 10.0, 50.0, 35.0))
    assert prediction.confidence == pytest.approx(0.85)
    assert prediction.metadata == {"native_index": 0}
    assert prediction.mask is not None
    assert prediction.mask.size_hw == (50, 100)
    assert isinstance(prediction.mask.counts, str)
    assert int(mask_utils.decode(prediction.mask.as_coco_rle()).sum()) == 1000


def test_malformed_native_rows_become_indexed_recoverable_issues() -> None:
    predictions, issues = normalize_sam3_response(
        {
            "orig_img_h": 50,
            "orig_img_w": 100,
            "pred_labels": ["window", "unknown", "door", "door"],
            "pred_scores": [0.9, 0.8, 0.7, 0.6],
            "pred_boxes": [
                [0.1, 0.2, 0.4, 0.5],
                [0.0, 0.0, 0.2, 0.2],
                [0.0, 0.0, 0.2],
                [0.8, 0.2, -0.2, 0.5],
            ],
        },
        candidate_labels=["window", "door"],
        include_masks=False,
    )

    assert [prediction.label for prediction in predictions] == ["window"]
    assert [issue.index for issue in issues] == [1, 2, 3]
    assert all(issue.code == "invalid_sam3_detection" for issue in issues)


def test_parallel_array_mismatches_are_not_silently_truncated() -> None:
    predictions, issues = normalize_sam3_response(
        {
            "orig_img_h": 50,
            "orig_img_w": 100,
            "pred_labels": ["window", "door"],
            "pred_scores": [0.9],
            "pred_boxes": [[0.1, 0.2, 0.4, 0.5], [0.6, 0.1, 0.2, 0.3]],
        },
        candidate_labels=["window", "door"],
        include_masks=False,
    )

    assert [prediction.label for prediction in predictions] == ["window"]
    assert [(issue.code, issue.index) for issue in issues] == [
        ("invalid_sam3_detection", 1)
    ]
    assert "parallel" in issues[0].message.lower()


@pytest.mark.parametrize(
    ("native_masks", "expected_message"),
    [([], "mask is missing"), ([[]], "RLE counts")],
)
def test_missing_or_malformed_requested_mask_preserves_bbox_and_emits_a_mask_issue(
    native_masks: list[Any],
    expected_message: str,
) -> None:
    predictions, issues = normalize_sam3_response(
        {
            "orig_img_h": 50,
            "orig_img_w": 100,
            "pred_labels": ["window"],
            "pred_scores": [0.9],
            "pred_boxes": [[0.1, 0.2, 0.4, 0.5]],
            "pred_masks": native_masks,
        },
        candidate_labels=["window"],
        include_masks=True,
    )

    assert len(predictions) == 1
    assert predictions[0].label == "window"
    assert predictions[0].mask is None
    assert [(issue.code, issue.index) for issue in issues] == [("invalid_sam3_mask", 0)]
    assert expected_message in issues[0].message


def test_stubbed_provider_returns_canonical_predictions_and_runtime_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    runtime = Sam3Runtime(
        model=object(),
        device=FakeDevice(),
        checkpoint_path="/models/sam3.pt",
        threshold=0.3,
    )

    def fake_inference(
        image: Image.Image,
        class_names: list[str],
        supplied_runtime: Sam3Runtime,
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
            "pred_scores": [0.75],
            "pred_boxes": [[0.25, 0.25, 0.5, 0.5]],
            "pred_masks": [(0, image.width * image.height)],
        }

    monkeypatch.setattr(
        "reusevision.providers.sam3.detection.run_sam3_multiclass_inference",
        fake_inference,
    )
    provider = Sam3DetectionProvider(
        runtime=runtime,
        confidence_threshold=0.42,
    )

    result = provider.predict_instances(
        Image.new("RGB", (20, 12)), ["window"], include_masks=True
    )

    assert calls == [
        {
            "size": (20, 12),
            "class_names": ["window"],
            "runtime": runtime,
            "threshold": 0.42,
        }
    ]
    assert result.predictions[0].bbox_xyxy == pytest.approx((5, 3, 15, 9))
    assert result.predictions[0].mask is not None
    assert result.predictions[0].mask.size_hw == (12, 20)
    assert result.metadata.provider == "sam3"
    assert result.metadata.model == "/models/sam3.pt"
    assert result.metadata.input_size_wh == (20, 12)
    assert result.metadata.extra == {
        "confidence_threshold": 0.42,
        "device": "cpu",
    }
    assert result.raw_response["pred_labels"] == ["window"]


def test_runtime_loading_is_lazy_cached_and_skipped_for_empty_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = Sam3Runtime(
        model=object(),
        device=FakeDevice(),
        checkpoint_path=None,
        threshold=0.3,
    )
    calls: list[dict[str, Any]] = []

    def fake_loader(**kwargs: Any) -> Sam3Runtime:
        calls.append(kwargs)
        return runtime

    monkeypatch.setattr(
        "reusevision.providers.sam3.detection.load_sam3_runtime", fake_loader
    )
    provider = Sam3DetectionProvider(
        checkpoint_path="checkpoint.pt", confidence_threshold=0.4, device="cpu"
    )

    empty_result = provider.predict_instances(Image.new("RGB", (5, 4)), [])

    assert empty_result.predictions == ()
    assert calls == []
    assert provider.runtime is runtime
    assert provider.runtime is runtime
    assert calls == [
        {
            "checkpoint_path": "checkpoint.pt",
            "threshold": 0.4,
            "device": "cpu",
        }
    ]


def test_runtime_loader_resolves_checkpoint_and_calls_native_builder_through_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder_calls: list[dict[str, Any]] = []
    model_sentinel = object()
    torch_stub = ModuleType("torch")
    torch_stub.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    torch_stub.device = FakeDevice  # type: ignore[attr-defined]
    sam3_stub = ModuleType("sam3")
    sam3_stub.__path__ = []  # type: ignore[attr-defined]
    model_builder_stub = ModuleType("sam3.model_builder")

    def fake_builder(**kwargs: Any) -> object:
        builder_calls.append(kwargs)
        return model_sentinel

    model_builder_stub.build_sam3_image_model = fake_builder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "sam3", sam3_stub)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", model_builder_stub)

    checkpoint = tmp_path / "weights" / "sam3.pt"
    runtime = load_sam3_runtime(checkpoint, threshold=0.45, device="mps")

    assert builder_calls == [
        {"checkpoint_path": str(checkpoint.resolve()), "device": "mps"}
    ]
    assert runtime.model is model_sentinel
    assert str(runtime.device) == "mps"
    assert runtime.checkpoint_path == str(checkpoint.resolve())
    assert runtime.threshold == 0.45


def test_distribution_completeness_helper_accepts_an_extracted_artifact_root(
    tmp_path: Path,
) -> None:
    package_root = tmp_path / "wheel-contents" / "sam3"
    for relative_path in REQUIRED_SAM3_MODULE_PATHS:
        source_path = package_root / relative_path
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.touch()

    resolved = assert_sam3_distribution_complete(tmp_path / "wheel-contents")

    assert resolved == package_root


def test_distribution_completeness_helper_reports_every_missing_adapter_module(
    tmp_path: Path,
) -> None:
    package_root = tmp_path / "sam3"
    package_root.mkdir()
    (package_root / "model_builder.py").touch()

    with pytest.raises(AssertionError) as error:
        assert_sam3_distribution_complete(package_root)

    message = str(error.value)
    assert "eval/postprocessors.py" in message
    assert "train/data/collator.py" in message
    assert "model_builder.py" not in message
