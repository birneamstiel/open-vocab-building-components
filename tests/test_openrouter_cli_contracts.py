from __future__ import annotations

from pathlib import Path

import pytest

from reusevision.cli import classification as classification_cli
from reusevision.cli import counting as counting_cli
from reusevision.cli import detection as detection_cli
from reusevision.providers.openrouter import classification as openrouter_classification
from reusevision.providers.openrouter import counting as openrouter_counting
from reusevision.providers.openrouter import detection as openrouter_detection
from tests.conftest import assert_matches_expected_json, normalize_openrouter_request

MODEL = "openai/gpt-4o"


def normalized_requests(client) -> list[dict]:
    return [normalize_openrouter_request(request) for request in client.requests]


def counting_args(files, output_root: Path, command: str) -> list[str]:
    return [
        "--env-file",
        str(files.env_file),
        "--wandb-project",
        "pytest-counting",
        command,
        "--provider",
        "openrouter",
        "--coco-json",
        str(files.coco_json),
        "--model",
        MODEL,
        "--output-root",
        str(output_root),
    ]


def ap_args(files, output_root: Path, command: str) -> list[str]:
    return [
        "--env-file",
        str(files.env_file),
        "--wandb-project",
        "pytest-ap",
        command,
        "--provider",
        "openrouter",
        "--coco-json",
        str(files.coco_json),
        "--model",
        MODEL,
        "--output-root",
        str(output_root),
    ]


def classification_args(files, output_root: Path, command: str) -> list[str]:
    return [
        "--env-file",
        str(files.env_file),
        "--wandb-project",
        "pytest-classification",
        command,
        "--provider",
        "openrouter",
        "--classes-json",
        str(files.classes_json),
        "--images-json",
        str(files.images_json),
        "--model",
        MODEL,
        "--output-root",
        str(output_root),
        "--top-k",
        "2",
    ]


@pytest.mark.usefixtures("stub_external_reporting")
def test_quantity_estimation_eval_one_calls_openrouter_with_present_classes(
    evaluation_files,
    openrouter_client_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = openrouter_client_factory(
        {
            "detections": [
                {
                    "label": "window",
                    "confidence": 0.9,
                    "box_2d": {"xmin": 150, "ymin": 150, "xmax": 550, "ymax": 850},
                }
            ]
        }
    )
    monkeypatch.setattr(
        openrouter_detection,
        "create_openrouter_client",
        lambda **_kwargs: client,
    )
    args = counting_args(evaluation_files, tmp_path / "runs", "eval-one") + [
        "--classes-mode",
        "present_only",
        "--counting-mode",
        "detect_then_count",
        "--image-name",
        f"images/{evaluation_files.first_image_name}",
    ]

    assert counting_cli.main(args) == 0
    assert len(client.requests) == 1
    assert_matches_expected_json(
        normalized_requests(client),
        "openrouter_requests/quantity_estimation.eval-one.present_only.detect_then_count.json",
    )


@pytest.mark.usefixtures("stub_external_reporting")
def test_quantity_estimation_eval_all_uses_evaluated_image_class_union(
    evaluation_files,
    openrouter_client_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    response = {"counts": {"window": 1, "facade panel": 0}}
    client = openrouter_client_factory(response, response)
    monkeypatch.setattr(
        openrouter_counting,
        "create_openrouter_client",
        lambda **_kwargs: client,
    )
    args = counting_args(evaluation_files, tmp_path / "runs", "eval-all") + [
        "--classes-mode",
        "evaluated_images",
        "--counting-mode",
        "direct_count",
        "--max-images",
        "2",
    ]

    assert counting_cli.main(args) == 0
    assert len(client.requests) == 2
    assert_matches_expected_json(
        normalized_requests(client),
        "openrouter_requests/quantity_estimation.eval-all.evaluated_images.direct_count.json",
    )


@pytest.mark.usefixtures("stub_external_reporting")
def test_scene_identification_eval_one_calls_openrouter_bbox_backend(
    evaluation_files,
    openrouter_client_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = openrouter_client_factory(
        {
            "detections": [
                {
                    "label": "window",
                    "confidence": 0.95,
                    "box_2d": {"xmin": 150, "ymin": 150, "xmax": 550, "ymax": 850},
                }
            ]
        }
    )
    monkeypatch.setattr(
        openrouter_detection,
        "create_openrouter_client",
        lambda **_kwargs: client,
    )
    args = ap_args(evaluation_files, tmp_path / "runs", "eval-one") + [
        "--classes-mode",
        "present_only",
        "--iou-type",
        "bbox",
        "--image-name",
        f"images/{evaluation_files.first_image_name}",
    ]

    assert detection_cli.main(args) == 0
    assert len(client.requests) == 1
    assert_matches_expected_json(
        normalized_requests(client),
        "openrouter_requests/scene_identification.eval-one.present_only.bbox.json",
    )


@pytest.mark.usefixtures("stub_external_reporting")
def test_subcomponent_segmentation_eval_all_calls_openrouter_with_all_classes(
    evaluation_files,
    openrouter_client_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = openrouter_client_factory(
        {
            "detections": [
                {
                    "label": "window",
                    "confidence": 0.95,
                    "box_2d": {"xmin": 150, "ymin": 150, "xmax": 550, "ymax": 850},
                    "segmentation": {
                        "polygons": [[150, 150, 550, 150, 550, 850, 150, 850]]
                    },
                }
            ]
        }
    )
    monkeypatch.setattr(
        openrouter_detection,
        "create_openrouter_client",
        lambda **_kwargs: client,
    )
    args = ap_args(evaluation_files, tmp_path / "runs", "eval-all") + [
        "--classes-mode",
        "all",
        "--iou-type",
        "segm",
        "--max-images",
        "1",
    ]

    assert detection_cli.main(args) == 0
    assert len(client.requests) == 1
    assert_matches_expected_json(
        normalized_requests(client),
        "openrouter_requests/subcomponent_segmentation.eval-all.all.segm.json",
    )


@pytest.mark.usefixtures("stub_external_reporting")
def test_detailed_classification_eval_one_calls_openrouter(
    evaluation_files,
    openrouter_client_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = openrouter_client_factory(
        {
            "predictions": [
                {"label": "window", "score": 0.9},
                {"label": "facade panel", "score": 0.1},
            ]
        }
    )
    monkeypatch.setattr(
        openrouter_classification,
        "create_openrouter_client",
        lambda **_kwargs: client,
    )
    args = classification_args(evaluation_files, tmp_path / "runs", "eval-one") + [
        "--image-name",
        evaluation_files.first_image_name,
    ]

    assert classification_cli.main(args) == 0
    assert len(client.requests) == 1
    assert_matches_expected_json(
        normalized_requests(client),
        "openrouter_requests/detailed_classification.eval-one.json",
    )


@pytest.mark.usefixtures("stub_external_reporting")
def test_detailed_classification_eval_all_calls_openrouter_for_selected_records(
    evaluation_files,
    openrouter_client_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = openrouter_client_factory(
        {
            "predictions": [
                {"label": "window", "score": 0.9},
                {"label": "facade panel", "score": 0.1},
            ]
        },
        {
            "predictions": [
                {"label": "facade panel", "score": 0.8},
                {"label": "roof tile", "score": 0.2},
            ]
        },
    )
    monkeypatch.setattr(
        openrouter_classification,
        "create_openrouter_client",
        lambda **_kwargs: client,
    )
    args = classification_args(evaluation_files, tmp_path / "runs", "eval-all") + [
        "--max-images",
        "2",
    ]

    assert classification_cli.main(args) == 0
    assert len(client.requests) == 2
    assert_matches_expected_json(
        normalized_requests(client),
        "openrouter_requests/detailed_classification.eval-all.json",
    )
