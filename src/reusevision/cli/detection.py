"""CLI for bounding-box and instance-segmentation detection evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

from reusevision.cli import common
from reusevision.config import DEFAULT_REASONING_EFFORT, VALID_REASONING_EFFORTS
from reusevision.datasets import CocoDataset, VALID_CLASSES_MODES
from reusevision.evaluation.detection import (
    evaluate_detection_records,
    normalize_iou_types,
    render_and_save_detection_visualization,
    selected_category_ids,
)
from reusevision.providers import create_detection_provider, normalize_provider_name
from reusevision.reporting import append_jsonl, make_run_dir, safe_stem, write_json


VALID_PROVIDERS = ("openrouter", "gemini", "sam3", "yoloe")
VALID_IOU_TYPE_ARGS = ("bbox", "segm", "both")
DEFAULT_CLASSES_MODE = "evaluated_images"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate bounding-box and instance-segmentation detections with "
            "COCO AP, image-level recall, and zero-hit class rate."
        )
    )
    common.add_environment_and_reporting_args(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--provider", choices=VALID_PROVIDERS, default="openrouter")
    shared.add_argument("--coco-json", type=Path, required=True)
    shared.add_argument(
        "--model",
        default=None,
        help="Provider model/checkpoint selector. Ignored for offline predictions.",
    )
    shared.add_argument("--sam3-checkpoint", type=Path, default=None)
    shared.add_argument("--output-root", type=Path, required=True)
    shared.add_argument("--run-name", default=None)
    shared.add_argument(
        "--classes-mode",
        choices=VALID_CLASSES_MODES,
        default=DEFAULT_CLASSES_MODE,
    )
    shared.add_argument("--conf-threshold", type=float, default=None)
    shared.add_argument("--image-level-recall-threshold", type=float, default=None)
    shared.add_argument(
        "--reasoning-effort",
        choices=VALID_REASONING_EFFORTS,
        default=DEFAULT_REASONING_EFFORT,
    )
    shared.add_argument("--iou-type", choices=VALID_IOU_TYPE_ARGS, default="both")
    shared.add_argument("--predictions-json", type=Path, default=None)

    one = subparsers.add_parser("eval-one", parents=[shared])
    one.add_argument("--image-name", required=True)
    all_images = subparsers.add_parser("eval-all", parents=[shared])
    all_images.add_argument("--max-images", type=int, default=None)
    return parser


def _model_name(args: argparse.Namespace, capability: Any = None) -> str:
    if args.predictions_json is not None:
        return args.model or "predictions-file"
    if args.provider == "sam3":
        return args.model or "sam3-local"
    if args.provider == "yoloe":
        return str(getattr(capability, "model_name", args.model or "yoloe-11l-seg.pt"))
    if not args.model:
        raise ValueError(f"--model is required when --provider {args.provider}.")
    return str(args.model)


def _config_payload(
    *,
    args: argparse.Namespace,
    dataset: CocoDataset,
    run_dir: Path,
    provider: str,
    model_name: str,
    requested_iou_types: tuple[str, ...],
    records: list[Mapping[str, Any]],
) -> dict[str, Any]:
    image_ids = [int(record["id"]) for record in records]
    category_ids = selected_category_ids(dataset, image_ids)
    command_mode = "ap-eval-one" if args.command == "eval-one" else "ap-eval-all"
    reasoning_effort_used: str | None = None
    if not args.predictions_json and provider == "openrouter":
        reasoning_effort_used = args.reasoning_effort
    elif not args.predictions_json and provider == "gemini":
        from reusevision.providers.gemini.client import resolve_gemini_reasoning_effort

        reasoning_effort_used = resolve_gemini_reasoning_effort(
            model_name,
            args.reasoning_effort,
        )
    return {
        "task": "detection",
        "command_mode": args.command,
        "mode": command_mode,
        "provider": provider,
        "model_name": model_name,
        "coco_json": str(dataset.coco_json_path),
        "dataset_root": str(dataset.dataset_root),
        "classes_mode": args.classes_mode,
        "conf_threshold": args.conf_threshold,
        "image_level_recall_threshold": (
            args.image_level_recall_threshold
            if args.image_level_recall_threshold is not None
            else (args.conf_threshold if args.conf_threshold is not None else 0.0)
        ),
        "iou_type": list(requested_iou_types),
        "prediction_source": "file" if args.predictions_json else "live",
        "predictions_json": str(args.predictions_json.resolve()) if args.predictions_json else None,
        "reasoning_effort_requested": args.reasoning_effort,
        "reasoning_effort_used": reasoning_effort_used,
        "sam3_checkpoint": str(args.sam3_checkpoint.resolve()) if args.sam3_checkpoint else None,
        "image_name": getattr(args, "image_name", None),
        "max_images": getattr(args, "max_images", None),
        "output_root": str(args.output_root.expanduser().resolve()),
        "run_dir": str(run_dir),
        "num_images_in_coco": dataset.num_images,
        "num_annotations_in_coco": dataset.num_annotations,
        "num_classes_in_coco": len(dataset.all_classes),
        "num_images": len(image_ids),
        "num_categories": len(category_ids),
        "image_ids": image_ids,
        "category_ids": category_ids,
        "wandb_project": args.wandb_project,
    }


def _render_visualizations(
    *,
    result: Any,
    dataset: CocoDataset,
    run_dir: Path,
) -> tuple[Any, list[dict[str, Any]], list[Path]]:
    per_image_df = result.per_image_df.copy()
    details: list[dict[str, Any]] = []
    paths: list[Path] = []
    for image_result in result.image_results:
        detail = image_result.detail()
        viz_path: str | None = None
        viz_error: str | None = None
        extra_issues: list[Mapping[str, Any]] = []
        if image_result.image_path is not None:
            try:
                pil_image, _ = dataset.load_pil_image(image_result.image_record)
                name = f"{image_result.image_id}_{safe_stem(Path(image_result.file_name or 'image').name)}.png"
                viz_path, extra_issues = render_and_save_detection_visualization(
                    pil_image=pil_image,
                    predictions=image_result.coco_predictions,
                    category_id_to_name=dataset.cat_id_to_name,
                    out_path=run_dir / "visualizations" / name,
                )
                paths.append(Path(viz_path))
            except Exception as exc:  # visualization must not invalidate metrics
                viz_error = repr(exc)
        detail["viz_path"] = viz_path
        detail["viz_error"] = viz_error
        detail["issues"] = [*detail.get("issues", []), *map(dict, extra_issues)]
        details.append(detail)
        mask = per_image_df["image_id"] == image_result.image_id
        per_image_df.loc[mask, "viz_path"] = viz_path
        per_image_df.loc[mask, "viz_error"] = viz_error
        per_image_df.loc[mask, "num_issues"] = len(detail["issues"])
    return per_image_df, details, paths


def _write_outputs(
    *,
    run_dir: Path,
    config: Mapping[str, Any],
    result: Any,
    per_image_df: Any,
    details: list[dict[str, Any]],
) -> list[Path]:
    input_issues = [dict(issue) for issue in result.input_issues]
    summary_payload = {
        **result.summary,
        "num_input_issues": len(input_issues),
        "input_issues": input_issues,
    }
    run_payload = {**config, **summary_payload}
    paths = [
        write_json(run_dir / "run.json", run_payload),
        write_json(run_dir / "summary.json", summary_payload),
        write_json(run_dir / "predictions.json", list(result.coco_predictions)),
    ]
    if input_issues:
        paths.append(write_json(run_dir / "input_issues.json", input_issues))
    per_image_path = run_dir / "per_image_summary.csv"
    per_class_path = run_dir / "per_class_ap.csv"
    per_image_df.to_csv(per_image_path, index=False)
    result.per_class_df.to_csv(per_class_path, index=False)
    paths.extend([per_image_path, per_class_path])
    details_path = run_dir / "per_image_details.jsonl"
    for detail in details:
        append_jsonl(details_path, detail)
    if details:
        paths.append(details_path)
    return paths


def print_result(result: Any, *, provider: str, model_name: str, run_dir: Path) -> None:
    print(f"Finished detection evaluation with provider: {provider}")
    print(f"Finished detection evaluation with model: {model_name}")
    print(f"Run directory: {run_dir}")
    image_level_recall = result.summary.get("image_level_recall")
    if isinstance(image_level_recall, Mapping):
        mean = image_level_recall.get("mean")
        threshold = image_level_recall.get("threshold")
        if mean is not None and threshold is not None:
            print(f"Image-level recall: {float(mean):.4f} @ threshold {float(threshold):.3f}")
    print("Summary:")
    print(json.dumps(result.summary, indent=2))
    if not result.per_class_df.empty:
        print("Per-class AP preview:")
        print(result.per_class_df.head(20).to_string(index=False))
    if not result.per_image_df.empty:
        print("Per-image detection summary preview:")
        print(result.per_image_df.head(20).to_string(index=False))


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    reporter = None
    try:
        loaded_env = common.load_cli_environment(args.env_file)
        env_scope = common.explicit_env_scope(args.env_file, loaded_env)
        common.validate_probability(args.conf_threshold, option="--conf-threshold")
        common.validate_probability(
            args.image_level_recall_threshold,
            option="--image-level-recall-threshold",
        )
        common.validate_positive(getattr(args, "max_images", None), option="--max-images")
        provider_name = normalize_provider_name(args.provider)
        requested_iou_types = normalize_iou_types(args.iou_type)
        dataset = CocoDataset.from_path(args.coco_json)
        records = (
            [dataset.get_image_record(file_name=args.image_name)]
            if args.command == "eval-one"
            else dataset.iter_images(max_images=args.max_images)
        )
        capability = None
        if args.predictions_json is None:
            api_key = common.resolve_provider_api_key(
                provider_name,
                env_scope=env_scope,
            )
            capability = create_detection_provider(
                provider_name,
                model_name=args.model,
                api_key=api_key,
                reasoning_effort=args.reasoning_effort,
                confidence_threshold=args.conf_threshold,
                checkpoint_path=args.sam3_checkpoint,
                prompt_profile="detection",
                require_masks="segm" in requested_iou_types,
            )
        model_name = _model_name(args, capability)
        run_dir = make_run_dir(
            args.output_root,
            args.run_name or model_name.replace("/", "__"),
        )
        config = _config_payload(
            args=args,
            dataset=dataset,
            run_dir=run_dir,
            provider=provider_name,
            model_name=model_name,
            requested_iou_types=requested_iou_types,
            records=records,
        )
        write_json(run_dir / "run.json", config)
        reporter = common.create_reporter(
            project=args.wandb_project,
            run_dir=run_dir,
            config=config,
            job_type=args.command,
            tags=("detection", provider_name, args.classes_mode, args.command),
            env_scope=env_scope,
        )
        reporter.summary({"status": "running"})
        result = evaluate_detection_records(
            dataset=dataset,
            records=records,
            capability=capability,
            requested_iou_types=requested_iou_types,
            classes_mode=args.classes_mode,
            predictions_json=args.predictions_json,
            conf_threshold=args.conf_threshold,
            image_level_recall_threshold=args.image_level_recall_threshold,
            continue_on_error=args.command == "eval-all",
        )
        per_image_df, details, visualization_paths = _render_visualizations(
            result=result,
            dataset=dataset,
            run_dir=run_dir,
        )
        output_paths = _write_outputs(
            run_dir=run_dir,
            config=config,
            result=result,
            per_image_df=per_image_df,
            details=details,
        )
        for step, image_result in enumerate(result.image_results, start=1):
            if image_result.status == "ok" and image_result.prediction_source == "live":
                reporter.log(
                    {
                        "images_processed": step,
                        "num_predictions": len(image_result.coco_predictions),
                        "num_segm_predictions": image_result.num_segmentation_predictions,
                        "image_level_recall": image_result.image_level_recall.get(
                            "image_level_recall"
                        ),
                    },
                    prefix="per_image",
                    step=step,
                )
        reporter.summary(
            {
                "status": "ok",
                "dataset_name": result.summary["dataset_name"],
                "num_images": result.summary["num_images"],
                "num_categories": result.summary["num_categories"],
            }
        )
        reporter.log(result.summary["image_level_recall"], prefix="image_level_recall")
        reporter.summary(
            result.summary["image_level_recall"],
            prefix="image_level_recall",
        )
        for iou_type in requested_iou_types:
            metrics = result.summary.get(iou_type)
            if metrics:
                reporter.log(metrics, prefix=iou_type)
                reporter.summary(metrics, prefix=iou_type)
        reporter.log_dataframe("tables/per_image_ap_summary", per_image_df)
        reporter.log_dataframe("tables/per_class_ap", result.per_class_df)
        reporter.log_artifact(
            name=f"{run_dir.name}-outputs",
            run_dir=run_dir,
            paths=[*output_paths, *visualization_paths],
        )
        print_result(result, provider=provider_name, model_name=model_name, run_dir=run_dir)
        return 0
    except Exception as exc:
        if reporter is not None:
            reporter.summary({"status": "failed"})
        print(f"Detection evaluation failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if reporter is not None:
            reporter.finish()


if __name__ == "__main__":
    raise SystemExit(main())
