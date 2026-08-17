"""Run one SAM3 prediction through the production detection stack."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from reusevision.config import load_env_file
from reusevision.evaluation.detection import (
    render_and_save_detection_visualization,
)
from reusevision.providers import create_detection_provider
from reusevision.reporting import safe_stem, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run SAM3 on one local image and save canonical predictions plus "
            "a provider-independent visualization."
        )
    )
    parser.add_argument("image", type=Path, help="Local image to process.")
    parser.add_argument(
        "--classes",
        nargs="+",
        required=True,
        metavar="LABEL",
        help="One or more candidate class labels.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional local SAM3 checkpoint; otherwise the runtime default is used.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Minimum SAM3 confidence (default: 0.3).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional runtime device such as cpu, cuda, or mps.",
    )
    parser.add_argument(
        "--boxes-only",
        action="store_true",
        help="Request boxes without retaining instance masks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/demos/sam3"),
        help="Directory for the JSON response and rendered image.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional environment file, for example one containing HF_TOKEN.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be within [0, 1].")

    load_env_file(args.env_file)
    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        parser.error(f"image does not exist: {image_path}")

    provider = create_detection_provider(
        "sam3",
        checkpoint_path=args.checkpoint,
        confidence_threshold=args.threshold,
        device=args.device,
    )
    result = provider.predict_instances(
        image_path,
        args.classes,
        include_masks=not args.boxes_only,
    )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(image_path.stem)
    predictions_path = write_json(output_dir / f"{stem}_predictions.json", result)
    with Image.open(image_path) as source_image:
        visualization_path, visualization_issues = (
            render_and_save_detection_visualization(
                pil_image=source_image.convert("RGB"),
                predictions=result.predictions,
                out_path=output_dir / f"{stem}_overlay.png",
            )
        )

    print(f"Detections: {len(result.predictions)}")
    print(f"Provider issues: {len(result.issues)}")
    print(f"Visualization issues: {len(visualization_issues)}")
    print(f"Predictions: {predictions_path}")
    print(f"Visualization: {visualization_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
