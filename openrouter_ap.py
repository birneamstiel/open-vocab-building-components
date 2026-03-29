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
VALID_PROVIDERS = ("openrouter", "gemini", "sam3", "yoloe")
VALID_REASONING_EFFORTS = ("xhigh", "high", "medium", "low", "minimal", "none")
VALID_IOU_TYPES = ("bbox", "segm", "both")
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_CLASSES_MODE = "evaluated_images"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate OpenRouter, native Gemini, or local SAM3/YOLOE predictions with COCO-style AP "
            "for bbox and instance segmentation."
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
        help="Inference backend to use. Ignored when --predictions-json is supplied.",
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
            "OpenRouter model id, native Gemini model id, optional run label for local SAM3 mode, "
            "or YOLOE model size/checkpoint. Ignored when --predictions-json is supplied."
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
        help="Optional provider confidence threshold used during live inference.",
    )
    shared.add_argument(
        "--image-level-recall-threshold",
        type=float,
        default=None,
        help=(
            "Optional score threshold used when computing image-level recall. "
            "Defaults to --conf-threshold when set, otherwise 0.0."
        ),
    )
    shared.add_argument(
        "--reasoning-effort",
        choices=VALID_REASONING_EFFORTS,
        default=DEFAULT_REASONING_EFFORT,
        help=(
            "Provider reasoning effort. Ignored for local SAM3, YOLOE, and offline prediction-file runs. "
            f"Defaults to {DEFAULT_REASONING_EFFORT}."
        ),
    )
    shared.add_argument(
        "--iou-type",
        choices=VALID_IOU_TYPES,
        default="both",
        help="Which COCO IoU metric type to evaluate.",
    )
    shared.add_argument(
        "--predictions-json",
        type=Path,
        default=None,
        help="Optional COCO results JSON file for offline evaluation instead of live inference.",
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


def print_ap_result(result: dict) -> None:
    summary = result["summary"]
    print(f"Finished AP evaluation with provider: {result['provider']}")
    print(f"Finished AP evaluation with model: {result['model_name']}")
    if result.get("run_dir"):
        print(f"Run directory: {result['run_dir']}")

    image_level_recall = summary.get("image_level_recall")
    if isinstance(image_level_recall, dict):
        ilr_value = image_level_recall.get("mean")
        ilr_threshold = image_level_recall.get("threshold")
        if ilr_value is not None and ilr_threshold is not None:
            print(f"Image-level recall: {float(ilr_value):.4f} @ threshold {float(ilr_threshold):.3f}")

    print("Summary:")
    print(json.dumps(summary, indent=2))

    per_class_df = result.get("per_class_df")
    if per_class_df is not None and not per_class_df.empty:
        print("Per-class AP preview:")
        print(per_class_df.head(20).to_string(index=False))

    per_image_df = result.get("per_image_df")
    if per_image_df is not None and not per_image_df.empty:
        print("Per-image AP summary preview:")
        print(per_image_df.head(20).to_string(index=False))


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        from openrouter_ap_utils import (
            eval_all_images_ap,
            eval_one_image_ap,
            normalize_iou_types,
        )
        from openrouter_counting_utils import (
            CocoDataset,
            initialize_provider_resources,
            load_env_file,
            normalize_provider,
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
        if args.image_level_recall_threshold is not None:
            if not 0.0 <= float(args.image_level_recall_threshold) <= 1.0:
                parser.error("--image-level-recall-threshold must be within [0.0, 1.0].")
        provider = normalize_provider(args.provider)
        needs_live_inference = args.predictions_json is None
        validation_provider = provider if needs_live_inference else "sam3"
        validate_required_env_vars(normalized_provider=validation_provider, env_load=loaded_env)

        model_name = args.model
        resources = {
            "client": None,
            "sam3_runtime": None,
            "yoloe_runtime": None,
        }
        if needs_live_inference:
            if provider in {"openrouter", "gemini"} and not model_name:
                parser.error(
                    "--model is required when --provider openrouter or --provider gemini unless "
                    "--predictions-json is used."
                )
            if provider == "sam3" and not model_name:
                model_name = "sam3-local"

            resources = initialize_provider_resources(
                provider=provider,
                model_name=model_name,
                conf_threshold=args.conf_threshold,
                sam3_checkpoint=args.sam3_checkpoint,
            )
            if provider == "yoloe":
                model_name = resources["yoloe_runtime"].checkpoint_name
        else:
            model_name = model_name or "predictions-file"

        requested_iou_types = normalize_iou_types(args.iou_type)
        dataset = CocoDataset.from_path(args.coco_json)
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
            result = eval_one_image_ap(
                dataset=dataset,
                image_name=args.image_name,
                model_name=model_name,
                wandb_project=wandb_project,
                output_root=args.output_root,
                run_name=args.run_name,
                classes_mode=args.classes_mode,
                conf_threshold=args.conf_threshold,
                image_level_recall_threshold=args.image_level_recall_threshold,
                reasoning_effort=args.reasoning_effort,
                provider=provider,
                requested_iou_types=requested_iou_types,
                predictions_json=args.predictions_json,
                client=resources["client"],
                sam3_runtime=resources["sam3_runtime"],
                yoloe_runtime=resources["yoloe_runtime"],
                sam3_checkpoint=args.sam3_checkpoint,
            )
            print_ap_result(result)
            return 0

        result = eval_all_images_ap(
            dataset=dataset,
            model_name=model_name,
            wandb_project=wandb_project,
            output_root=args.output_root,
            run_name=args.run_name,
            classes_mode=args.classes_mode,
            max_images=args.max_images,
            conf_threshold=args.conf_threshold,
            image_level_recall_threshold=args.image_level_recall_threshold,
            reasoning_effort=args.reasoning_effort,
            provider=provider,
            requested_iou_types=requested_iou_types,
            predictions_json=args.predictions_json,
            client=resources["client"],
            sam3_runtime=resources["sam3_runtime"],
            yoloe_runtime=resources["yoloe_runtime"],
            sam3_checkpoint=args.sam3_checkpoint,
        )
        print_ap_result(result)
        return 0
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
