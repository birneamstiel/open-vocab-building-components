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
VALID_CLASSES_MODES = ("present_only", "all", "evaluated_images")
VALID_PROVIDERS = ("openrouter", "sam3", "yoloe")
VALID_COUNTING_MODES = ("detect_then_count", "direct_count")
VALID_REASONING_EFFORTS = ("xhigh", "high", "medium", "low", "minimal", "none")
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_CLASSES_MODE = "present_only"
DEFAULT_COUNTING_MODE = "detect_then_count"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate OpenRouter or local SAM3/YOLOE models on a COCO-like dataset for object counting."
        ),
        epilog=(
            "Example synced dataset JSON: "
            f"{SYNCED_DATASET_JSON_HINT}"
        ),
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        required=True,
        help="Path to a .env file containing WANDB_API_KEY and any provider-specific credentials.",
    )
    parser.add_argument(
        "--wandb-project",
        required=True,
        help="Weights & Biases project id used for this evaluation run.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--provider",
        choices=VALID_PROVIDERS,
        default="openrouter",
        help="Inference backend to use.",
    )
    shared.add_argument(
        "--coco-json",
        type=Path,
        required=True,
        help="Path to the COCO-like annotations JSON file.",
    )
    shared.add_argument(
        "--model",
        default=None,
        help=(
            "OpenRouter model id, optional run label for local SAM3 mode, "
            "or YOLOE model size/checkpoint. For --provider yoloe, defaults to yoloe-11l-seg.pt."
        ),
    )
    shared.add_argument(
        "--sam3-checkpoint",
        type=Path,
        default=None,
        help="Optional local SAM3 checkpoint path used when --provider sam3.",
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
        default=DEFAULT_CLASSES_MODE,
        help=(
            "Class selection mode: use only GT classes present in each image, "
            "all dataset classes, or the union of classes present in the evaluated image subset."
        ),
    )
    shared.add_argument(
        "--conf-threshold",
        type=float,
        default=None,
        help="Optional confidence threshold applied in detect_then_count mode.",
    )
    shared.add_argument(
        "--counting-mode",
        choices=VALID_COUNTING_MODES,
        default=DEFAULT_COUNTING_MODE,
        help=(
            "Counting inference mode: detect objects and count them afterwards, or ask directly for "
            "per-class counts when the provider supports it."
        ),
    )
    shared.add_argument(
        "--reasoning-effort",
        choices=VALID_REASONING_EFFORTS,
        default=DEFAULT_REASONING_EFFORT,
        help=(
            "OpenRouter reasoning effort. Ignored for local SAM3 and YOLOE runs. "
            f"Defaults to {DEFAULT_REASONING_EFFORT}."
        ),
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
    print(f"Provider: {result['provider']}")
    print(f"Model: {result['model_name']}")
    print(f"Counting mode: {result['counting_mode']}")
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
    aggregate_summary = result.get("aggregate_summary")

    print(f"Finished dataset evaluation with provider: {result['provider']}")
    print(f"Finished dataset evaluation with model: {result['model_name']}")
    print(f"Counting mode: {result['counting_mode']}")
    if result.get("run_dir"):
        print(f"Run directory: {result['run_dir']}")
    if aggregate_summary:
        print("Aggregate summary:")
        print(json.dumps(aggregate_summary, indent=2))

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
            eval_all_images,
            eval_one_image,
            initialize_provider_resources,
            load_env_file,
            normalize_counting_mode,
            normalize_provider,
            validate_counting_mode_support,
            validate_required_env_vars,
        )
    except ModuleNotFoundError as exc:
        print(
            f"Missing Python dependency: {exc.name}. Install the required packages first.",
            file=sys.stderr,
        )
        return 1

    loaded_env = load_env_file(args.env_file)
    if loaded_env is not None:
        print(f"Loaded environment variables from {loaded_env.path}")

    try:
        wandb_project = args.wandb_project.strip()
        if not wandb_project:
            parser.error("--wandb-project must not be empty.")
        provider = normalize_provider(args.provider)
        counting_mode = normalize_counting_mode(args.counting_mode)
        validate_counting_mode_support(
            normalized_provider=provider,
            counting_mode=counting_mode,
        )
        validate_required_env_vars(normalized_provider=provider, env_load=loaded_env)
        model_name = args.model
        if provider == "openrouter" and not model_name:
            parser.error("--model is required when --provider openrouter.")
        if provider == "sam3" and not model_name:
            model_name = "sam3-local"

        dataset = CocoDataset.from_path(args.coco_json)
        resources = initialize_provider_resources(
            provider=provider,
            model_name=model_name,
            conf_threshold=args.conf_threshold,
            sam3_checkpoint=args.sam3_checkpoint,
        )
        if provider == "yoloe":
            model_name = resources["yoloe_runtime"].checkpoint_name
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
                model_name=model_name,
                wandb_project=wandb_project,
                output_root=args.output_root,
                run_name=args.run_name,
                classes_mode=args.classes_mode,
                conf_threshold=args.conf_threshold,
                counting_mode=counting_mode,
                reasoning_effort=args.reasoning_effort,
                provider=provider,
                client=resources["client"],
                sam3_runtime=resources["sam3_runtime"],
                yoloe_runtime=resources["yoloe_runtime"],
                sam3_checkpoint=args.sam3_checkpoint,
            )
            print_single_result(result)
            return 0

        result = eval_all_images(
            dataset=dataset,
            model_name=model_name,
            wandb_project=wandb_project,
            output_root=args.output_root,
            run_name=args.run_name,
            classes_mode=args.classes_mode,
            max_images=args.max_images,
            conf_threshold=args.conf_threshold,
            counting_mode=counting_mode,
            reasoning_effort=args.reasoning_effort,
            provider=provider,
            client=resources["client"],
            sam3_runtime=resources["sam3_runtime"],
            yoloe_runtime=resources["yoloe_runtime"],
            sam3_checkpoint=args.sam3_checkpoint,
        )
        print_dataset_result(result)
        return 0
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
