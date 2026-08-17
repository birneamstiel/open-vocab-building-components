"""Run one SigLIP2 prediction through the production classification stack."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from reusevision.config import load_env_file
from reusevision.datasets import ClassificationClassCatalog
from reusevision.evaluation.classification import normalize_predictions
from reusevision.providers import create_classification_provider
from reusevision.reporting import write_json

DEFAULT_MODEL = "google/siglip2-so400m-patch14-384"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Classify one local image with SigLIP2 using the repository's class "
            "catalog, provider, and label-normalization APIs."
        )
    )
    parser.add_argument("image", type=Path, help="Local image to classify.")
    parser.add_argument(
        "--classes-json",
        type=Path,
        required=True,
        help="Classification class catalog.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".hf_cache"),
        help="Writable Hugging Face cache directory.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--label-key",
        choices=("name", "name_en"),
        default="name_en",
        help="Catalog field passed to the model.",
    )
    parser.add_argument(
        "--display-key",
        choices=("name", "name_en"),
        default="name",
        help="Catalog field used when printing results.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optionally save the canonical result and normalized ranking as JSON.",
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
    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    load_env_file(args.env_file)
    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        parser.error(f"image does not exist: {image_path}")

    catalog = ClassificationClassCatalog.from_path(
        args.classes_json,
        label_key=args.label_key,
        display_key=args.display_key,
    )
    provider = create_classification_provider(
        "siglip2",
        model_name=args.model,
        cache_dir=args.cache_dir,
    )
    result = provider.classify(
        image_path,
        catalog.candidate_labels,
        top_k=args.top_k,
    )
    normalized = normalize_predictions(result.predictions, catalog)
    shown = normalized[: min(args.top_k, len(normalized))]

    print(f"Image: {image_path}")
    print(f"Model: {result.metadata.model}")
    print(f"Top {len(shown)} predictions:")
    for prediction in shown:
        print(
            f"{prediction.rank}. {prediction.display_label} "
            f"(candidate: {prediction.candidate_label}; "
            f"canonical: {prediction.label}) - {prediction.score:.4f}"
        )
    if result.issues:
        print(f"Provider issues: {len(result.issues)}")

    if args.json_output is not None:
        output_path = write_json(
            args.json_output.expanduser().resolve(),
            {
                "image": str(image_path),
                "inference": result,
                "normalized_predictions": [
                    prediction.to_mapping() for prediction in normalized
                ],
            },
        )
        print(f"JSON output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
