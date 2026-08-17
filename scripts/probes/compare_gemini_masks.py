"""Manually compare Gemini mask inference through two production providers.

This probe makes external API calls and is intentionally not an automated test.
It delegates request construction and response parsing to the OpenRouter and
native Gemini provider adapters, then compares their canonical predictions.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image

from reusevision.config import (
    DEFAULT_REASONING_EFFORT,
    VALID_REASONING_EFFORTS,
    load_env_file,
)
from reusevision.evaluation.detection import (
    render_and_save_detection_visualization,
)
from reusevision.providers import create_detection_provider
from reusevision.reporting import make_run_dir, write_json

DEFAULT_OPENROUTER_MODEL = "google/gemini-2.5-pro"
DEFAULT_GEMINI_MODEL = "gemini-2.5-pro"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "MANUAL PROBE: compare instance masks from a Gemini model through "
            "OpenRouter and the native Gemini API. This performs two API calls."
        )
    )
    parser.add_argument("image", type=Path, help="Local image to send to both APIs.")
    parser.add_argument(
        "--classes",
        nargs="+",
        required=True,
        metavar="LABEL",
        help="Candidate labels shared by both provider calls.",
    )
    parser.add_argument(
        "--openrouter-model",
        default=DEFAULT_OPENROUTER_MODEL,
    )
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument(
        "--reasoning-effort",
        choices=VALID_REASONING_EFFORTS,
        default=DEFAULT_REASONING_EFFORT,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/probes/gemini_masks"),
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help=(
            "Optional environment file containing OPENROUTER_API_KEY and "
            "GEMINI_API_KEY or GOOGLE_API_KEY."
        ),
    )
    return parser


def _result_summary(result: Any) -> dict[str, Any]:
    return {
        "provider": result.metadata.provider,
        "model": result.metadata.model,
        "prediction_count": len(result.predictions),
        "mask_count": sum(
            prediction.mask is not None for prediction in result.predictions
        ),
        "labels": [prediction.label for prediction in result.predictions],
        "issues": [asdict(issue) for issue in result.issues],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_env_file(args.env_file)

    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        parser.error(f"image does not exist: {image_path}")
    output_root = args.output_root.expanduser().resolve()
    run_dir = make_run_dir(output_root, args.run_name or image_path.stem)

    provider_configs = (
        ("openrouter", args.openrouter_model),
        ("gemini", args.gemini_model),
    )
    summaries: dict[str, Any] = {}
    failures: dict[str, str] = {}
    with Image.open(image_path) as source_image:
        image = source_image.convert("RGB")

    for provider_name, model_name in provider_configs:
        try:
            provider = create_detection_provider(
                provider_name,
                model_name=model_name,
                reasoning_effort=args.reasoning_effort,
            )
            result = provider.predict_instances(
                image,
                args.classes,
                include_masks=True,
            )
            write_json(run_dir / f"{provider_name}_result.json", result)
            visualization_path, visualization_issues = (
                render_and_save_detection_visualization(
                    pil_image=image,
                    predictions=result.predictions,
                    out_path=run_dir / f"{provider_name}_overlay.png",
                )
            )
            summaries[provider_name] = {
                **_result_summary(result),
                "visualization": visualization_path,
                "visualization_issues": visualization_issues,
            }
        except Exception as exc:  # noqa: BLE001 - preserve both probe outcomes.
            failures[provider_name] = str(exc)

    summary = {
        "manual_probe": True,
        "image": str(image_path),
        "candidate_labels": list(args.classes),
        "results": summaries,
        "failures": failures,
    }
    summary_path = write_json(run_dir / "comparison_summary.json", summary)

    for provider_name, provider_summary in summaries.items():
        print(
            f"{provider_name}: {provider_summary['prediction_count']} predictions, "
            f"{provider_summary['mask_count']} masks"
        )
    for provider_name, message in failures.items():
        print(f"{provider_name}: FAILED - {message}")
    print(f"Probe output: {run_dir}")
    print(f"Comparison summary: {summary_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
