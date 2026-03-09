#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

SYNCED_DATASET_JSON_HINT = Path(
    ""
    "evaluation_dataset/UC3/"
    "labelme-test/dataset_coco/annotations.json"
)
VALID_CLASSES_MODES = ("present_only", "all")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate OpenRouter-hosted VLMs on a COCO-like dataset for object counting."
        ),
        epilog=(
            "Example synced dataset JSON: "
            f"{SYNCED_DATASET_JSON_HINT}"
        ),
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        help="Optional path to a .env file containing OPENROUTER_API_KEY.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--coco-json",
        type=Path,
        required=True,
        help="Path to the COCO-like annotations JSON file.",
    )
    shared.add_argument(
        "--model",
        required=True,
        help="OpenRouter model id or supported alias, for example 'gemini' or 'qwen2.5'.",
    )
    shared.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory where timestamped run folders should be created.",
    )
    shared.add_argument(
        "--run-name",
        help="Optional suffix added to the timestamped run directory name.",
    )
    shared.add_argument(
        "--classes-mode",
        choices=VALID_CLASSES_MODES,
        default="present_only",
        help="Prompt only classes present in the GT for each image, or all dataset classes.",
    )
    shared.add_argument(
        "--conf-threshold",
        type=float,
        default=None,
        help="Optional confidence threshold applied before counting detections.",
    )

    eval_one_parser = subparsers.add_parser(
        "eval-one",
        parents=[shared],
        help="Evaluate a single image selected by file name.",
    )
    eval_one_parser.add_argument(
        "--image-name",
        required=True,
        help="Exact COCO image file_name to evaluate.",
    )

    eval_all_parser = subparsers.add_parser(
        "eval-all",
        parents=[shared],
        help="Evaluate every image in the dataset, or a limited subset.",
    )
    eval_all_parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on the number of images to process.",
    )

    return parser


def print_single_result(result: dict) -> None:
    print(f"Finished single-image evaluation for: {result['image'].get('file_name')}")
    print(f"Model: {result['model_name']}")
    print(f"Image path: {result['img_path']}")
    print("Summary:")
    print(json.dumps(result["summary"], indent=2))

    dataframe = result["df"]
    if not dataframe.empty:
        print("Top class errors:")
        print(dataframe.head(20).to_string(index=False))

    if result.get("run_dir"):
        print(f"Run directory: {result['run_dir']}")
    if result.get("viz_path"):
        print(f"Visualization: {result['viz_path']}")
    if result.get("viz_error"):
        print(f"Visualization error: {result['viz_error']}")


def print_dataset_result(result: dict) -> None:
    summary_df = result["summary_df"]
    per_class_df = result["per_class_df"]

    print(f"Finished dataset evaluation with model: {result['model_name']}")
    if result.get("run_dir"):
        print(f"Run directory: {result['run_dir']}")

    if not summary_df.empty:
        status_counts = summary_df["status"].value_counts(dropna=False).to_dict()
        print(f"Status counts: {status_counts}")
        print("Per-image summary preview:")
        print(summary_df.head(20).to_string(index=False))
    else:
        print("No images were evaluated.")

    if not per_class_df.empty:
        print("Largest per-class absolute errors:")
        print(per_class_df.head(20).to_string(index=False))


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        from openrouter_counting_utils import (
            CocoDataset,
            create_openrouter_client,
            eval_all_images,
            eval_one_image,
            load_env_file,
        )
    except ModuleNotFoundError as exc:
        print(
            f"Missing Python dependency: {exc.name}. Install the required packages first.",
            file=sys.stderr,
        )
        return 1

    loaded_env = load_env_file(args.env_file)
    if loaded_env is not None:
        print(f"Loaded environment variables from {loaded_env}")

    try:
        dataset = CocoDataset.from_path(args.coco_json)
        client = create_openrouter_client()
    except Exception as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        return 1

    print(
        "Loaded dataset "
        f"{dataset.coco_json_path} with {dataset.num_images} images, "
        f"{dataset.num_annotations} annotations, and {len(dataset.all_classes)} classes."
    )

    try:
        if args.command == "eval-one":
            result = eval_one_image(
                dataset=dataset,
                image_name=args.image_name,
                model_name=args.model,
                output_root=args.output_root,
                run_name=args.run_name,
                classes_mode=args.classes_mode,
                conf_threshold=args.conf_threshold,
                client=client,
            )
            print_single_result(result)
            return 0

        result = eval_all_images(
            dataset=dataset,
            model_name=args.model,
            output_root=args.output_root,
            run_name=args.run_name,
            classes_mode=args.classes_mode,
            max_images=args.max_images,
            conf_threshold=args.conf_threshold,
            client=client,
        )
        print_dataset_result(result)
        return 0
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
