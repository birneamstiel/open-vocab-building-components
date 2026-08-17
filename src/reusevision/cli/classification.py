"""CLI for detailed zero-shot classification evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

from reusevision.cli import common
from reusevision.config import DEFAULT_REASONING_EFFORT, VALID_REASONING_EFFORTS
from reusevision.datasets import ClassificationDataset
from reusevision.evaluation.classification import evaluate_classification_records
from reusevision.providers import create_classification_provider, normalize_provider_name
from reusevision.reporting import append_jsonl, make_run_dir, write_json


VALID_PROVIDERS = ("siglip2", "openrouter")
DEFAULT_SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"
DEFAULT_SIGLIP2_CACHE_DIR = ".hf_cache"
LABEL_KEYS = ("name", "name_en")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate zero-shot image classification.")
    common.add_environment_and_reporting_args(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--provider", choices=VALID_PROVIDERS, default="siglip2")
    shared.add_argument("--classes-json", type=Path, required=True)
    shared.add_argument("--images-json", type=Path, required=True)
    shared.add_argument("--model", default=None)
    shared.add_argument("--output-root", type=Path, required=True)
    shared.add_argument("--run-name", default=None)
    shared.add_argument("--cache-dir", default=DEFAULT_SIGLIP2_CACHE_DIR)
    shared.add_argument("--label-key", choices=LABEL_KEYS, default="name_en")
    shared.add_argument("--display-key", choices=LABEL_KEYS, default="name")
    shared.add_argument("--top-k", type=int, default=5)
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


def _model_name(provider: str, value: str | None) -> str:
    if provider == "siglip2":
        return value or DEFAULT_SIGLIP2_MODEL
    if not value:
        raise ValueError("--model is required when --provider openrouter.")
    return value


def _config(
    *,
    args: argparse.Namespace,
    dataset: ClassificationDataset,
    run_dir: Path,
    provider: str,
    model_name: str,
) -> dict[str, Any]:
    payload = {
        "task": "classification",
        "command_mode": args.command,
        "provider": provider,
        "model_name": model_name,
        "classes_json": str(dataset.classes_json_path),
        "images_json": str(dataset.images_json_path),
        "images_root": str(dataset.images_root),
        "label_key": args.label_key,
        "display_key": args.display_key,
        "top_k": args.top_k,
        "cache_dir": (
            str(Path(args.cache_dir).expanduser().resolve())
            if provider == "siglip2"
            else None
        ),
        "reasoning_effort_used": args.reasoning_effort if provider == "openrouter" else None,
        "image_name": getattr(args, "image_name", None),
        "max_images": getattr(args, "max_images", None),
        "output_root": str(args.output_root.expanduser().resolve()),
        "run_dir": str(run_dir),
        "num_images": dataset.num_images,
        "num_classes": dataset.num_classes,
        "num_images_in_manifest": dataset.num_images,
        "num_classes_in_catalog": dataset.num_classes,
        "wandb_project": args.wandb_project,
    }
    if provider == "openrouter":
        payload["reasoning_effort"] = args.reasoning_effort
        payload["requested_prediction_count"] = min(args.top_k, dataset.num_classes)
    return payload


def _detail_payload(
    image_result: Any,
    *,
    provider: str,
    model_name: str,
) -> dict[str, Any]:
    payload = image_result.to_mapping()
    payload["provider"] = provider
    payload["model_name"] = model_name
    if provider == "openrouter":
        inference_result = image_result.inference_result
        metadata = inference_result.metadata if inference_result is not None else None
        raw_response = inference_result.raw_response if inference_result is not None else None
        payload["requested_prediction_count"] = (
            metadata.extra.get("requested_prediction_count")
            if metadata is not None
            else None
        )
        payload["provider_response_json"] = (
            raw_response.get("response_json")
            if isinstance(raw_response, Mapping)
            else raw_response
        )
    return payload


def _write_outputs(
    *,
    run_dir: Path,
    config: Mapping[str, Any],
    result: Any,
    provider: str,
    model_name: str,
) -> list[Path]:
    paths = [
        write_json(run_dir / "config.json", config),
        write_json(run_dir / "summary.json", result.aggregate_summary),
    ]
    details_path = run_dir / "per_image_predictions.jsonl"
    for image_result in result.image_results:
        append_jsonl(
            details_path,
            _detail_payload(
                image_result,
                provider=provider,
                model_name=model_name,
            ),
        )
    if result.image_results:
        paths.append(details_path)
    per_image_path = run_dir / "per_image_summary.csv"
    per_class_path = run_dir / "per_class_summary.csv"
    result.summary_df.to_csv(per_image_path, index=False)
    result.per_class_df.to_csv(per_class_path, index=False)
    paths.extend([per_image_path, per_class_path])
    return paths


def print_result(result: Any, *, provider: str, model_name: str, run_dir: Path) -> None:
    print(f"Finished classification evaluation with provider: {provider}")
    print(f"Finished classification evaluation with model: {model_name}")
    print(f"Run directory: {run_dir}")
    print("Aggregate summary:")
    print(json.dumps(result.aggregate_summary, indent=2))
    if not result.summary_df.empty:
        print("Per-image summary preview:")
        print(result.summary_df.head(20).to_string(index=False))
    if not result.per_class_df.empty:
        print("Per-class summary preview:")
        print(result.per_class_df.head(20).to_string(index=False))


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    reporter = None
    try:
        loaded_env = common.load_cli_environment(args.env_file)
        env_scope = common.explicit_env_scope(args.env_file, loaded_env)
        common.validate_positive(args.top_k, option="--top-k")
        common.validate_positive(getattr(args, "max_images", None), option="--max-images")
        provider_name = normalize_provider_name(args.provider)
        model_name = _model_name(provider_name, args.model)
        dataset = ClassificationDataset.from_paths(
            classes_json_path=args.classes_json,
            images_json_path=args.images_json,
            label_key=args.label_key,
            display_key=args.display_key,
        )
        records = (
            [dataset.get_image(args.image_name)]
            if args.command == "eval-one"
            else dataset.iter_images(max_images=args.max_images)
        )
        api_key = common.resolve_provider_api_key(
            provider_name,
            env_scope=env_scope,
        )
        capability = create_classification_provider(
            provider_name,
            model_name=model_name,
            api_key=api_key,
            reasoning_effort=args.reasoning_effort,
            cache_dir=args.cache_dir,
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
        )
        write_json(run_dir / "config.json", config)
        reporter = common.create_reporter(
            project=args.wandb_project,
            run_dir=run_dir,
            config=config,
            job_type=args.command,
            tags=("classification", provider_name, args.command),
            env_scope=env_scope,
        )
        reporter.summary({"status": "running"})
        result = evaluate_classification_records(
            dataset=dataset,
            records=records,
            capability=capability,
            top_k=args.top_k,
            continue_on_error=args.command == "eval-all",
        )
        output_paths = _write_outputs(
            run_dir=run_dir,
            config=config,
            result=result,
            provider=provider_name,
            model_name=model_name,
        )
        for step, image_result in enumerate(result.image_results, start=1):
            if image_result.status == "ok":
                reporter.log(
                    {
                        "correct_top1": int(bool(image_result.correct_top1)),
                        "correct_topk": int(bool(image_result.correct_topk)),
                    },
                    prefix="per_image",
                    step=step,
                )
        reporter.log(result.aggregate_summary, prefix="dataset")
        reporter.summary({"status": "ok"})
        reporter.summary(result.aggregate_summary, prefix="dataset")
        reporter.log_dataframe("per_image_summary", result.summary_df)
        reporter.log_dataframe("per_class_summary", result.per_class_df)
        reporter.log_artifact(
            name=f"zero-shot-classification-{run_dir.name}",
            run_dir=run_dir,
            paths=output_paths,
        )
        print_result(result, provider=provider_name, model_name=model_name, run_dir=run_dir)
        if args.command == "eval-one":
            return 0 if result.image_results and result.image_results[0].status == "ok" else 1
        return 0
    except Exception as exc:
        if reporter is not None:
            reporter.summary({"status": "failed"})
        print(f"Classification evaluation failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if reporter is not None:
            reporter.finish()


if __name__ == "__main__":
    raise SystemExit(main())
