"""CLI for quantity-estimation evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

from reusevision.cli import common
from reusevision.config import DEFAULT_REASONING_EFFORT, VALID_REASONING_EFFORTS
from reusevision.datasets import CocoDataset, VALID_CLASSES_MODES
from reusevision.evaluation.counting import (
    VALID_COUNTING_MODES,
    evaluate_counting_records,
    normalize_counting_mode,
    render_and_save_visualization,
)
from reusevision.providers import (
    create_count_provider,
    create_detection_provider,
    normalize_provider_name,
)
from reusevision.reporting import append_jsonl, make_run_dir, safe_stem, write_json


VALID_PROVIDERS = ("openrouter", "sam3", "yoloe")
DEFAULT_CLASSES_MODE = "present_only"


def _safe_wandb_key_component(value: str | None) -> str:
    normalized = "".join(
        character if character.isalnum() else "_" for character in str(value or "unknown")
    ).strip("_")
    return normalized or "unknown"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate direct or detection-derived object counts on a COCO dataset."
    )
    common.add_environment_and_reporting_args(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--provider", choices=VALID_PROVIDERS, default="openrouter")
    shared.add_argument("--coco-json", type=Path, required=True)
    shared.add_argument("--model", default=None)
    shared.add_argument("--sam3-checkpoint", type=Path, default=None)
    shared.add_argument("--output-root", type=Path, required=True)
    shared.add_argument("--run-name", default=None)
    shared.add_argument(
        "--classes-mode",
        choices=VALID_CLASSES_MODES,
        default=DEFAULT_CLASSES_MODE,
    )
    shared.add_argument("--conf-threshold", type=float, default=None)
    shared.add_argument(
        "--counting-mode",
        choices=VALID_COUNTING_MODES,
        default="detect_then_count",
    )
    shared.add_argument(
        "--reasoning-effort",
        choices=VALID_REASONING_EFFORTS,
        default=DEFAULT_REASONING_EFFORT,
    )
    one = subparsers.add_parser("eval-one", parents=[shared])
    one.add_argument("--image-name", required=True)
    all_images = subparsers.add_parser("eval-all", parents=[shared])
    all_images.add_argument("--max-images", type=int, default=None)
    return parser


def _resolve_model_name(args: argparse.Namespace, capability: Any) -> str:
    if args.provider == "openrouter":
        if not args.model:
            raise ValueError("--model is required when --provider openrouter.")
        return str(args.model)
    if args.provider == "sam3":
        return str(args.model or "sam3-local")
    return str(getattr(capability, "model_name", args.model or "yoloe-11l-seg.pt"))


def _config(
    *,
    args: argparse.Namespace,
    dataset: CocoDataset,
    run_dir: Path,
    provider: str,
    model_name: str,
    counting_mode: str,
    records: list[Mapping[str, Any]],
) -> dict[str, Any]:
    single_record = records[0] if args.command == "eval-one" and records else None
    return {
        "task": "counting",
        "command_mode": args.command,
        "mode": "single_image" if args.command == "eval-one" else "dataset",
        "provider": provider,
        "model_name": model_name,
        "counting_mode": counting_mode,
        "coco_json": str(dataset.coco_json_path),
        "dataset_root": str(dataset.dataset_root),
        "classes_mode": args.classes_mode,
        "conf_threshold": args.conf_threshold,
        "reasoning_effort_used": args.reasoning_effort if provider == "openrouter" else None,
        "reasoning_effort_requested": args.reasoning_effort,
        "sam3_checkpoint": str(args.sam3_checkpoint.resolve()) if args.sam3_checkpoint else None,
        "supports_spatial_output": counting_mode == "detect_then_count",
        "image_name": getattr(args, "image_name", None),
        "max_images": getattr(args, "max_images", None),
        "image_id": int(single_record["id"]) if single_record is not None else None,
        "file_name": single_record.get("file_name") if single_record is not None else None,
        "output_root": str(args.output_root.expanduser().resolve()),
        "run_dir": str(run_dir),
        "num_images_in_coco": dataset.num_images,
        "num_annotations_in_coco": dataset.num_annotations,
        "num_classes_in_coco": len(dataset.all_classes),
        "wandb_project": args.wandb_project,
    }


def _render_and_details(
    *,
    result: Any,
    dataset: CocoDataset,
    run_dir: Path,
    conf_threshold: float | None,
    provider: str,
    model_name: str,
    classes_mode: str,
    reasoning_effort_used: str | None,
) -> tuple[list[dict[str, Any]], list[Path]]:
    details: list[dict[str, Any]] = []
    visualization_paths: list[Path] = []
    for image_result in result.image_results:
        detail = image_result.detail()
        viz_path = None
        viz_error = None
        if (
            image_result.status == "ok"
            and image_result.image_path is not None
            and image_result.detection_predictions
        ):
            try:
                image, _ = dataset.load_pil_image(image_result.image_record)
                target = (
                    run_dir
                    / "visualizations"
                    / f"{image_result.image_id}_{safe_stem(image_result.file_name or 'image')}.png"
                )
                viz_path = render_and_save_visualization(
                    image,
                    image_result.detection_predictions,
                    target,
                    classes=image_result.classes_for_prompt,
                    conf_threshold=conf_threshold,
                )
                visualization_paths.append(Path(viz_path))
            except Exception as exc:
                viz_error = repr(exc)
        detail["viz_path"] = str(viz_path) if viz_path else None
        detail["viz_error"] = viz_error
        raw_response = detail.get("raw_response")
        if isinstance(raw_response, Mapping) and (
            "response_text" in raw_response or "response_json" in raw_response
        ):
            response_text = raw_response.get("response_text")
            response_json = raw_response.get("response_json")
        else:
            response_json = raw_response
            try:
                response_text = (
                    json.dumps(raw_response, ensure_ascii=False)
                    if raw_response is not None
                    else None
                )
            except TypeError:
                response_text = repr(raw_response)
        metadata = detail.get("inference_metadata")
        detail.update(
            {
                "image": dict(image_result.image_record),
                "summary": dict(image_result.summary),
                "response_text": response_text,
                "response_json": response_json,
                "model_name": model_name,
                "provider": provider,
                "input_wh": getattr(metadata, "input_size_wh", None),
                "classes_mode": classes_mode,
                "reasoning_effort_used": reasoning_effort_used,
                "run_dir": str(run_dir),
            }
        )
        details.append(detail)
    return details, visualization_paths


def _write_outputs(
    *,
    run_dir: Path,
    config: Mapping[str, Any],
    result: Any,
    details: list[dict[str, Any]],
) -> list[Path]:
    paths = [
        write_json(run_dir / "run.json", config),
        write_json(run_dir / "summary.json", result.aggregate_summary),
    ]
    summary_path = run_dir / "summary.csv"
    per_class_path = run_dir / "per_class_abs_error.csv"
    result.summary_df.to_csv(summary_path, index=False)
    result.per_class_df.to_csv(per_class_path, index=False)
    paths.extend([summary_path, per_class_path])
    details_path = run_dir / "per_image_details.jsonl"
    for detail in details:
        append_jsonl(details_path, detail)
    if details:
        paths.append(details_path)
    if len(result.image_results) == 1 and result.image_results[0].status == "ok":
        single_path = run_dir / "single_image_table.csv"
        result.image_results[0].class_metrics.to_csv(single_path, index=False)
        paths.append(single_path)
    return paths


def print_result(result: Any, *, provider: str, model_name: str, run_dir: Path) -> None:
    print(f"Finished counting evaluation with provider: {provider}")
    print(f"Finished counting evaluation with model: {model_name}")
    print(f"Counting mode: {result.counting_mode}")
    print(f"Run directory: {run_dir}")
    print("Aggregate summary:")
    print(json.dumps(result.aggregate_summary, indent=2))
    if not result.summary_df.empty:
        print("Per-image summary preview:")
        print(result.summary_df.head(20).to_string(index=False))
    if not result.per_class_df.empty:
        print("Largest per-class absolute errors:")
        print(result.per_class_df.head(20).to_string(index=False))


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    reporter = None
    try:
        loaded_env = common.load_cli_environment(args.env_file)
        env_scope = common.explicit_env_scope(args.env_file, loaded_env)
        common.validate_probability(args.conf_threshold, option="--conf-threshold")
        common.validate_positive(getattr(args, "max_images", None), option="--max-images")
        provider_name = normalize_provider_name(args.provider)
        counting_mode = normalize_counting_mode(args.counting_mode)
        api_key = common.resolve_provider_api_key(
            provider_name,
            env_scope=env_scope,
        )
        if counting_mode == "direct_count":
            capability = create_count_provider(
                provider_name,
                model_name=args.model,
                api_key=api_key,
                reasoning_effort=args.reasoning_effort,
            )
        else:
            capability = create_detection_provider(
                provider_name,
                model_name=args.model,
                api_key=api_key,
                reasoning_effort=args.reasoning_effort,
                confidence_threshold=args.conf_threshold,
                checkpoint_path=args.sam3_checkpoint,
                prompt_profile="counting",
            )
        model_name = _resolve_model_name(args, capability)
        dataset = CocoDataset.from_path(args.coco_json)
        records = (
            [dataset.get_image_record(file_name=args.image_name)]
            if args.command == "eval-one"
            else dataset.iter_images(max_images=args.max_images)
        )
        run_dir = make_run_dir(
            args.output_root,
            args.run_name or model_name.replace("/", "__"),
        )
        config = _config(
            args=args,
            dataset=dataset,
            run_dir=run_dir,
            provider=provider_name,
            model_name=model_name,
            counting_mode=counting_mode,
            records=records,
        )
        write_json(run_dir / "run.json", config)
        reporter = common.create_reporter(
            project=args.wandb_project,
            run_dir=run_dir,
            config=config,
            job_type=args.command,
            tags=("counting", provider_name, counting_mode, args.command),
            env_scope=env_scope,
        )
        reporter.summary({"status": "running"})
        reporter.summary(
            {
                "reasoning_effort_used": (
                    args.reasoning_effort if provider_name == "openrouter" else None
                ),
                "counting_mode": counting_mode,
                "supports_spatial_output": counting_mode == "detect_then_count",
            }
        )
        result = evaluate_counting_records(
            dataset=dataset,
            records=records,
            capability=capability,
            classes_mode=args.classes_mode,
            counting_mode=counting_mode,
            conf_threshold=args.conf_threshold,
            continue_on_error=args.command == "eval-all",
        )
        details, visualization_paths = _render_and_details(
            result=result,
            dataset=dataset,
            run_dir=run_dir,
            conf_threshold=args.conf_threshold,
            provider=provider_name,
            model_name=model_name,
            classes_mode=args.classes_mode,
            reasoning_effort_used=(
                args.reasoning_effort if provider_name == "openrouter" else None
            ),
        )
        output_paths = _write_outputs(
            run_dir=run_dir,
            config=config,
            result=result,
            details=details,
        )
        if args.command == "eval-one" and result.image_results:
            image_result = result.image_results[0]
            if image_result.status == "ok":
                reporter.log(image_result.summary, prefix="single")
                reporter.summary(image_result.summary, prefix="single")
                safe_name = _safe_wandb_key_component(
                    Path(image_result.file_name or "unknown").name
                )
                for metric in ("mae", "rmse", "nae", "sre"):
                    reporter.summary(
                        {f"image_{safe_name}_{metric}": image_result.summary[metric]}
                    )
                reporter.log_dataframe(
                    "tables/single_image_counts",
                    image_result.class_metrics,
                )
                if visualization_paths and hasattr(reporter, "log_image"):
                    reporter.log_image(
                        "visualizations/single_image",
                        visualization_paths[0],
                        caption=image_result.file_name,
                    )
        else:
            example_rows: list[dict[str, Any]] = []
            for step, (image_result, detail) in enumerate(
                zip(result.image_results, details),
                start=1,
            ):
                if image_result.status == "ok":
                    reporter.log(
                        {
                            "image_id": image_result.image_id,
                            "images_processed": step,
                            "mae": image_result.summary["mae"],
                            "rmse": image_result.summary["rmse"],
                            "nae": image_result.summary["nae"],
                            "sre": image_result.summary["sre"],
                            "exact_match_all_classes": int(
                                image_result.summary["exact_match_all_classes"]
                            ),
                        },
                        prefix="per_image",
                        step=step,
                    )
                    safe_name = _safe_wandb_key_component(
                        Path(image_result.file_name or "unknown").name
                    )
                    for metric in ("mae", "rmse", "nae", "sre"):
                        reporter.summary(
                            {
                                f"image_{safe_name}_{metric}": image_result.summary[
                                    metric
                                ]
                            }
                        )
                    example_rows.append(
                        {
                            "image_id": image_result.image_id,
                            "file_name": image_result.file_name,
                            "run_name": run_dir.name,
                            "model_name": model_name,
                            "provider": provider_name,
                            "counting_mode": counting_mode,
                            "raw_image": str(image_result.image_path),
                            "prediction_viz": detail.get("viz_path"),
                            "mae": image_result.summary["mae"],
                            "rmse": image_result.summary["rmse"],
                            "nae": image_result.summary["nae"],
                            "sre": image_result.summary["sre"],
                            "exact_match_all_classes": image_result.summary[
                                "exact_match_all_classes"
                            ],
                            "total_gt_objects": image_result.summary["total_gt_objects"],
                            "total_pred_objects": image_result.summary[
                                "total_pred_objects"
                            ],
                            "gt_counts_json": json.dumps(
                                image_result.gt_counts,
                                ensure_ascii=False,
                            ),
                            "pred_counts_json": json.dumps(
                                image_result.predicted_counts,
                                ensure_ascii=False,
                            ),
                        }
                    )
                else:
                    reporter.log(
                        {
                            "images_processed": step,
                            "images_missing_file": int(
                                image_result.status == "missing_file"
                            ),
                            "images_error": int(image_result.status == "error"),
                        },
                        prefix="progress",
                        step=step,
                    )
            reporter.log(result.aggregate_summary, prefix="dataset")
            reporter.summary(result.aggregate_summary, prefix="dataset")
            reporter.log_dataframe("tables/per_image_summary", result.summary_df)
            reporter.log_dataframe("tables/per_class_abs_error", result.per_class_df)
            example_columns = (
                    "image_id",
                    "file_name",
                    "run_name",
                    "model_name",
                    "provider",
                    "counting_mode",
                    "raw_image",
                    "prediction_viz",
                    "mae",
                    "rmse",
                    "nae",
                    "sre",
                    "exact_match_all_classes",
                    "total_gt_objects",
                    "total_pred_objects",
                    "gt_counts_json",
                    "pred_counts_json",
                )
            if hasattr(reporter, "log_records"):
                reporter.log_records(
                    "tables/per_image_examples",
                    columns=example_columns,
                    records=example_rows,
                    image_columns=("raw_image", "prediction_viz"),
                    caption_column="file_name",
                )
            else:
                import pandas as pd

                reporter.log_dataframe(
                    "tables/per_image_examples",
                    pd.DataFrame(example_rows, columns=example_columns),
                )
        reporter.summary({"status": "ok"})
        reporter.log_artifact(
            name=f"{run_dir.name}-outputs",
            run_dir=run_dir,
            paths=[*output_paths, *visualization_paths],
        )
        print_result(result, provider=provider_name, model_name=model_name, run_dir=run_dir)
        if args.command == "eval-one":
            return 0 if result.image_results and result.image_results[0].status == "ok" else 1
        return 0
    except Exception as exc:
        if reporter is not None:
            reporter.summary({"status": "failed"})
        print(f"Counting evaluation failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if reporter is not None:
            reporter.finish()


if __name__ == "__main__":
    raise SystemExit(main())
