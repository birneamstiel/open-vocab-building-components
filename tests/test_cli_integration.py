from __future__ import annotations

import json
from pathlib import Path

import pytest

import openrouter_ap
import openrouter_counting
import zero_shot_classification
from reusevision.cli import classification as classification_cli
from reusevision.cli import common
from reusevision.cli import counting as counting_cli
from reusevision.cli import detection as detection_cli
from reusevision.domain import Capability, CountResult, InferenceMetadata
from reusevision.reporting import WandbReporter


@pytest.mark.parametrize(
    "cli_module",
    [detection_cli, counting_cli, classification_cli],
)
def test_package_cli_help_is_available_without_provider_setup(
    cli_module,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_module.main(["--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "eval-one" in output
    assert "eval-all" in output


def test_root_scripts_are_thin_compatibility_shims() -> None:
    assert openrouter_ap.main is detection_cli.main
    assert openrouter_ap.build_parser is detection_cli.build_parser
    assert openrouter_counting.main is counting_cli.main
    assert openrouter_counting.build_parser is counting_cli.build_parser
    assert zero_shot_classification.main is classification_cli.main
    assert zero_shot_classification.build_parser is classification_cli.build_parser


def test_detection_cli_evaluates_offline_predictions_without_provider(
    evaluation_files,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    predictions_path = tmp_path / "offline-predictions.json"
    predictions_path.write_text(
        json.dumps(
            [
                {
                    "image_id": 1,
                    "category_id": 1,
                    "score": 0.95,
                    "bbox": [3, 2, 8, 8],
                }
            ]
        ),
        encoding="utf-8",
    )

    def fail_if_provider_created(*_args, **_kwargs):
        raise AssertionError("offline evaluation must not instantiate a provider")

    monkeypatch.setattr(
        detection_cli,
        "create_detection_provider",
        fail_if_provider_created,
    )
    output_root = tmp_path / "runs"

    return_code = detection_cli.main(
        [
            "eval-one",
            "--provider",
            "openrouter",
            "--coco-json",
            str(evaluation_files.coco_json),
            "--output-root",
            str(output_root),
            "--predictions-json",
            str(predictions_path),
            "--iou-type",
            "bbox",
            "--image-name",
            f"images/{evaluation_files.first_image_name}",
        ]
    )

    assert return_code == 0
    run_dirs = list(output_root.iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    run_config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    saved_predictions = json.loads(
        (run_dir / "predictions.json").read_text(encoding="utf-8")
    )
    assert run_config["model_name"] == "predictions-file"
    assert run_config["task"] == "detection"
    assert saved_predictions == [
        {
            "image_id": 1,
            "category_id": 1,
            "score": 0.95,
            "bbox": [3.0, 2.0, 8.0, 8.0],
        }
    ]
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "per_image_summary.csv").is_file()
    assert (run_dir / "per_class_ap.csv").is_file()
    assert len(list((run_dir / "visualizations").glob("*.png"))) == 1


def test_counting_cli_reports_unsupported_direct_count_capability(
    evaluation_files,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    return_code = counting_cli.main(
        [
            "eval-one",
            "--provider",
            "sam3",
            "--coco-json",
            str(evaluation_files.coco_json),
            "--output-root",
            str(tmp_path / "runs"),
            "--counting-mode",
            "direct_count",
            "--image-name",
            f"images/{evaluation_files.first_image_name}",
        ]
    )

    assert return_code == 1
    assert "does not support capability 'direct_count'" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_counting_eval_one_missing_image_returns_nonzero(
    evaluation_files,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = json.loads(evaluation_files.coco_json.read_text(encoding="utf-8"))
    missing_name = "images/missing-image.png"
    payload["images"][0]["file_name"] = missing_name
    missing_coco = tmp_path / "missing-image-coco.json"
    missing_coco.write_text(json.dumps(payload), encoding="utf-8")

    class UnexpectedCountCapability:
        def predict_counts(self, *_args, **_kwargs) -> CountResult:
            raise AssertionError("missing image must not reach inference")

    monkeypatch.setattr(
        counting_cli,
        "create_count_provider",
        lambda *_args, **_kwargs: UnexpectedCountCapability(),
    )
    monkeypatch.setattr(
        common,
        "create_reporter",
        lambda **_kwargs: WandbReporter.disabled(),
    )
    output_root = tmp_path / "missing-image-runs"

    return_code = counting_cli.main(
        [
            "eval-one",
            "--provider",
            "openrouter",
            "--coco-json",
            str(missing_coco),
            "--model",
            "openai/gpt-4o",
            "--output-root",
            str(output_root),
            "--counting-mode",
            "direct_count",
            "--image-name",
            missing_name,
        ]
    )

    assert return_code != 0
    assert "Could not resolve image path" in capsys.readouterr().err


def test_detection_offline_input_issues_are_persisted(
    evaluation_files,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    predictions_path = tmp_path / "partly-invalid-predictions.json"
    predictions_path.write_text(
        json.dumps(
            [
                {
                    "image_id": 1,
                    "category_id": 1,
                    "score": 0.95,
                    "bbox": [3, 2, 8, 8],
                },
                "not-a-prediction-object",
                {
                    "image_id": 999,
                    "category_id": 1,
                    "score": 0.8,
                    "bbox": [0, 0, 1, 1],
                },
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        common,
        "create_reporter",
        lambda **_kwargs: WandbReporter.disabled(),
    )
    output_root = tmp_path / "offline-issue-runs"

    return_code = detection_cli.main(
        [
            "eval-one",
            "--provider",
            "openrouter",
            "--coco-json",
            str(evaluation_files.coco_json),
            "--output-root",
            str(output_root),
            "--predictions-json",
            str(predictions_path),
            "--iou-type",
            "bbox",
            "--image-name",
            f"images/{evaluation_files.first_image_name}",
        ]
    )

    assert return_code == 0
    run_dir = next(output_root.iterdir())
    input_issues = json.loads((run_dir / "input_issues.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    run_payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))

    assert len(input_issues) == 2
    assert {issue["prediction_index"] for issue in input_issues} == {1, 2}
    assert all(issue["code"] == "invalid_prediction" for issue in input_issues)
    assert any("mapping" in issue["message"] for issue in input_issues)
    assert any("Unknown image_id" in issue["message"] for issue in input_issues)
    assert summary["num_input_issues"] == 2
    assert summary["input_issues"] == input_issues
    assert run_payload["num_input_issues"] == 2
    assert run_payload["input_issues"] == input_issues


@pytest.mark.parametrize(
    ("iou_type", "expected_capability"),
    [
        ("bbox", Capability.DETECTION_BOXES),
        ("segm", Capability.DETECTION_MASKS),
        ("both", Capability.DETECTION_MASKS),
    ],
)
def test_detection_cli_requests_the_required_provider_capability(
    evaluation_files,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    iou_type: str,
    expected_capability: Capability,
) -> None:
    requested: list[Capability] = []

    class EmptyDetectionCapability:
        def predict_instances(self, image, _classes, *, include_masks=False):
            from reusevision.domain import DetectionResult

            return DetectionResult(
                predictions=(),
                metadata=InferenceMetadata(
                    provider="stub",
                    model="stub-model",
                    input_size_wh=image.size,
                ),
            )

    def create_stub_provider(_provider: str, **kwargs):
        requested.append(
            Capability.DETECTION_MASKS
            if kwargs["require_masks"]
            else Capability.DETECTION_BOXES
        )
        return EmptyDetectionCapability()

    monkeypatch.setattr(detection_cli, "create_detection_provider", create_stub_provider)
    monkeypatch.setattr(
        common,
        "create_reporter",
        lambda **_kwargs: WandbReporter.disabled(),
    )

    return_code = detection_cli.main(
        [
            "eval-one",
            "--provider",
            "openrouter",
            "--coco-json",
            str(evaluation_files.coco_json),
            "--model",
            "openai/gpt-4o",
            "--output-root",
            str(tmp_path / f"{iou_type}-runs"),
            "--iou-type",
            iou_type,
            "--image-name",
            f"images/{evaluation_files.first_image_name}",
        ]
    )

    assert return_code == 0
    assert requested == [expected_capability]
