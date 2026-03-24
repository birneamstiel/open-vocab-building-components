#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import pandas as pd
import wandb
from PIL import Image
from tqdm import tqdm

from openrouter_classification_inference import run_openrouter_classification_inference
from openrouter_counting_utils import (
    DEFAULT_REASONING_EFFORT,
    VALID_REASONING_EFFORTS,
    append_jsonl,
    create_openrouter_client,
    dataframe_to_wandb_table,
    load_env_file,
    log_wandb_metrics,
    log_wandb_output_artifact,
    make_run_dir,
    require_wandb_api_key,
    resolve_effective_reasoning_effort,
    update_wandb_summary,
    validate_required_env_vars,
    write_json,
)
from siglip2_inference import (
    DEFAULT_SIGLIP2_CACHE_DIR,
    DEFAULT_SIGLIP2_MODEL,
    load_siglip2_runtime,
    run_siglip2_inference,
)

VALID_PROVIDERS = ("siglip2", "openrouter")
LABEL_KEYS = ("name", "name_en")


@dataclass(frozen=True)
class ClassificationClassCatalog:
    classes_json_path: Path
    candidate_labels: list[str]
    canonical_labels: list[str]
    candidate_to_canonical: dict[str, str]
    canonical_to_display: dict[str, str]
    canonical_to_german: dict[str, str]
    label_key: str
    display_key: str

    @classmethod
    def from_path(
        cls,
        classes_json_path: Path | str,
        *,
        label_key: str,
        display_key: str,
    ) -> "ClassificationClassCatalog":
        resolved_path = Path(classes_json_path).expanduser().resolve()
        with resolved_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        if not isinstance(payload, list):
            raise ValueError("Classes JSON must contain a top-level list.")

        candidate_labels: list[str] = []
        canonical_labels: list[str] = []
        candidate_to_canonical: dict[str, str] = {}
        canonical_to_display: dict[str, str] = {}
        canonical_to_german: dict[str, str] = {}
        seen_candidates = set()
        seen_canonical = set()

        for entry in payload:
            if isinstance(entry, str):
                candidate_label = entry.strip()
                canonical_label = entry.strip()
                display_label = entry.strip()
                german_label = entry.strip()
            elif isinstance(entry, Mapping):
                candidate_label = str(entry.get(label_key, "")).strip()
                canonical_label = str(entry.get("name_en", "")).strip()
                display_label = str(entry.get(display_key, "")).strip() or canonical_label
                german_label = str(entry.get("name", "")).strip() or canonical_label
            else:
                raise ValueError(f"Unsupported class entry: {entry!r}")

            if not candidate_label:
                raise ValueError(f"Missing '{label_key}' in class entry: {entry!r}")
            if not canonical_label:
                raise ValueError(f"Missing 'name_en' in class entry: {entry!r}")
            if candidate_label in seen_candidates:
                raise ValueError(f"Duplicate candidate class label: {candidate_label}")
            if canonical_label in seen_canonical:
                raise ValueError(f"Duplicate canonical class label: {canonical_label}")

            seen_candidates.add(candidate_label)
            seen_canonical.add(canonical_label)
            candidate_labels.append(candidate_label)
            canonical_labels.append(canonical_label)
            candidate_to_canonical[candidate_label] = canonical_label
            canonical_to_display[canonical_label] = display_label
            canonical_to_german[canonical_label] = german_label

        if not candidate_labels:
            raise ValueError("No classes found in classes JSON.")

        return cls(
            classes_json_path=resolved_path,
            candidate_labels=candidate_labels,
            canonical_labels=canonical_labels,
            candidate_to_canonical=candidate_to_canonical,
            canonical_to_display=canonical_to_display,
            canonical_to_german=canonical_to_german,
            label_key=label_key,
            display_key=display_key,
        )

    @property
    def num_classes(self) -> int:
        return len(self.canonical_labels)

    def canonical_for_candidate(self, candidate_label: str) -> str:
        return self.candidate_to_canonical.get(candidate_label, candidate_label)

    def display_for_canonical(self, canonical_label: str) -> str:
        return self.canonical_to_display.get(canonical_label, canonical_label)

    def german_for_canonical(self, canonical_label: str) -> str:
        return self.canonical_to_german.get(canonical_label, canonical_label)


@dataclass(frozen=True)
class ClassificationImageRecord:
    image_name: str
    image_path: Path
    image_path_raw: str
    gt_class: str
    gt_class_de: str


@dataclass(frozen=True)
class ClassificationDataset:
    classes_json_path: Path
    images_json_path: Path
    images_root: Path
    catalog: ClassificationClassCatalog
    images: list[ClassificationImageRecord]
    images_by_name: dict[str, ClassificationImageRecord]

    @classmethod
    def from_paths(
        cls,
        *,
        classes_json_path: Path | str,
        images_json_path: Path | str,
        label_key: str,
        display_key: str,
    ) -> "ClassificationDataset":
        catalog = ClassificationClassCatalog.from_path(
            classes_json_path,
            label_key=label_key,
            display_key=display_key,
        )
        resolved_images_path = Path(images_json_path).expanduser().resolve()
        with resolved_images_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        if not isinstance(payload, list):
            raise ValueError("Images JSON must contain a top-level list.")

        images_root = resolved_images_path.parent
        images: list[ClassificationImageRecord] = []
        images_by_name: dict[str, ClassificationImageRecord] = {}
        known_classes = set(catalog.canonical_labels)

        for entry in payload:
            if not isinstance(entry, Mapping):
                raise ValueError(f"Unsupported image entry: {entry!r}")

            image_name = str(entry.get("image_name", "")).strip()
            image_path_raw = str(entry.get("image_path", "")).strip()
            gt_class = str(entry.get("gt_class", "")).strip()
            gt_class_de = str(entry.get("gt_class_de", "")).strip()

            if not image_name:
                raise ValueError(f"Missing 'image_name' in image entry: {entry!r}")
            if not image_path_raw:
                raise ValueError(f"Missing 'image_path' in image entry: {entry!r}")
            if not gt_class:
                raise ValueError(f"Missing 'gt_class' in image entry: {entry!r}")
            if gt_class not in known_classes:
                raise ValueError(
                    f"Ground-truth class '{gt_class}' is not present in the class catalog."
                )

            raw_path = Path(image_path_raw).expanduser()
            resolved_image_path = (
                raw_path.resolve() if raw_path.is_absolute() else (images_root / raw_path).resolve()
            )
            resolved_gt_class_de = gt_class_de or catalog.german_for_canonical(gt_class)

            record = ClassificationImageRecord(
                image_name=image_name,
                image_path=resolved_image_path,
                image_path_raw=image_path_raw,
                gt_class=gt_class,
                gt_class_de=resolved_gt_class_de,
            )
            if image_name in images_by_name:
                raise ValueError(f"Duplicate image_name in images JSON: {image_name}")
            images.append(record)
            images_by_name[image_name] = record

        return cls(
            classes_json_path=catalog.classes_json_path,
            images_json_path=resolved_images_path,
            images_root=images_root,
            catalog=catalog,
            images=images,
            images_by_name=images_by_name,
        )

    @property
    def num_images(self) -> int:
        return len(self.images)

    @property
    def num_classes(self) -> int:
        return self.catalog.num_classes

    def get_image(self, image_name: str) -> ClassificationImageRecord:
        try:
            return self.images_by_name[image_name]
        except KeyError as exc:
            raise KeyError(f"Unknown image_name: {image_name}") from exc

    def iter_images(self, max_images: Optional[int] = None) -> list[ClassificationImageRecord]:
        if max_images is None:
            return list(self.images)
        return list(self.images[:max_images])


def normalize_provider(provider: str) -> str:
    normalized = provider.strip().lower()
    aliases = {
        "siglip": "siglip2",
        "google/siglip2": "siglip2",
    }
    resolved = aliases.get(normalized, normalized)
    if resolved not in VALID_PROVIDERS:
        raise ValueError(
            f"Unsupported provider '{provider}'. Choose from: {', '.join(VALID_PROVIDERS)}."
        )
    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate zero-shot image classification on the UC4 dataset.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        required=True,
        help=(
            "Path to a .env file containing WANDB_API_KEY and any provider-specific "
            "credentials such as OPENROUTER_API_KEY."
        ),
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
        default="siglip2",
        help="Inference backend to use.",
    )
    shared.add_argument(
        "--classes-json",
        type=Path,
        required=True,
        help="Path to the UC4 class catalog JSON.",
    )
    shared.add_argument(
        "--images-json",
        type=Path,
        required=True,
        help="Path to the UC4 image manifest JSON.",
    )
    shared.add_argument(
        "--model",
        default=None,
        help=(
            "Model identifier for the selected provider. Defaults to "
            f"{DEFAULT_SIGLIP2_MODEL} for SigLIP2. Required for OpenRouter."
        ),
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
        "--cache-dir",
        default=DEFAULT_SIGLIP2_CACHE_DIR,
        help=(
            "Writable cache directory for Hugging Face files. "
            f"Default: {DEFAULT_SIGLIP2_CACHE_DIR}. Ignored for OpenRouter."
        ),
    )
    shared.add_argument(
        "--label-key",
        default="name_en",
        choices=LABEL_KEYS,
        help="Class field used as candidate labels for inference. Default: name_en.",
    )
    shared.add_argument(
        "--display-key",
        default="name",
        choices=LABEL_KEYS,
        help="Class field used for display labels in outputs. Default: name.",
    )
    shared.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-k threshold used for accuracy metrics and output previews. Default: 5.",
    )
    shared.add_argument(
        "--reasoning-effort",
        choices=VALID_REASONING_EFFORTS,
        default=DEFAULT_REASONING_EFFORT,
        help="OpenRouter reasoning effort. Ignored for SigLIP2 runs. Default: low.",
    )

    eval_one_parser = subparsers.add_parser(
        "eval-one",
        parents=[shared],
        help="Evaluate a single image selected by image_name.",
    )
    eval_one_parser.add_argument(
        "--image-name",
        required=True,
        help="Exact UC4 image_name to evaluate.",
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


def build_wandb_config(
    *,
    command_mode: str,
    dataset: ClassificationDataset,
    provider: str,
    model_name: str,
    run_dir: Path,
    output_root: Path,
    label_key: str,
    display_key: str,
    top_k: int,
    cache_dir: str,
    reasoning_effort: Optional[str],
    requested_prediction_count: Optional[int],
    image_name: Optional[str] = None,
    max_images: Optional[int] = None,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "command_mode": command_mode,
        "provider": provider,
        "model_name": model_name,
        "classes_json": str(dataset.classes_json_path),
        "images_json": str(dataset.images_json_path),
        "images_root": str(dataset.images_root),
        "num_images_in_manifest": dataset.num_images,
        "num_classes_in_catalog": dataset.num_classes,
        "label_key": label_key,
        "display_key": display_key,
        "top_k": top_k,
        "output_root": str(output_root.expanduser().resolve()),
        "run_dir": str(run_dir),
    }
    if provider == "siglip2":
        config["cache_dir"] = str(Path(cache_dir).expanduser().resolve())
    if reasoning_effort is not None:
        config["reasoning_effort"] = reasoning_effort
    if requested_prediction_count is not None:
        config["requested_prediction_count"] = requested_prediction_count
    if image_name is not None:
        config["image_name"] = image_name
    if max_images is not None:
        config["max_images"] = max_images
    return config


def create_classification_wandb_run(
    *,
    command_mode: str,
    dataset: ClassificationDataset,
    provider: str,
    model_name: str,
    wandb_project: str,
    run_dir: Path,
    output_root: Path,
    label_key: str,
    display_key: str,
    top_k: int,
    cache_dir: str,
    reasoning_effort: Optional[str],
    requested_prediction_count: Optional[int],
    image_name: Optional[str] = None,
    max_images: Optional[int] = None,
) -> Any:
    require_wandb_api_key()
    wandb.login(key=require_wandb_api_key(), relogin=True)
    entity = os.environ.get("WANDB_ENTITY", "").strip() or None
    group = os.environ.get("WANDB_RUN_GROUP", "").strip() or None
    tags = [provider, "zero-shot-classification", command_mode]
    return wandb.init(
        project=wandb_project,
        entity=entity,
        group=group,
        job_type=command_mode,
        name=run_dir.name,
        tags=tags,
        dir=str(run_dir),
        config=build_wandb_config(
            command_mode=command_mode,
            dataset=dataset,
            provider=provider,
            model_name=model_name,
            run_dir=run_dir,
            output_root=output_root,
            label_key=label_key,
            display_key=display_key,
            top_k=top_k,
            cache_dir=cache_dir,
            reasoning_effort=reasoning_effort,
            requested_prediction_count=requested_prediction_count,
            image_name=image_name,
            max_images=max_images,
        ),
    )


def resolve_effective_model_name(
    *,
    provider: str,
    model_name: Optional[str],
) -> str:
    normalized_provider = normalize_provider(provider)
    resolved_model_name = (model_name or "").strip()
    if normalized_provider == "siglip2":
        return resolved_model_name or DEFAULT_SIGLIP2_MODEL
    if resolved_model_name:
        return resolved_model_name
    raise ValueError("--model is required when --provider openrouter.")


def initialize_provider_resources(
    *,
    provider: str,
    model_name: str,
    cache_dir: str,
) -> dict[str, Any]:
    normalized_provider = normalize_provider(provider)
    resources: dict[str, Any] = {
        "provider": normalized_provider,
        "siglip2_runtime": None,
        "client": None,
    }
    if normalized_provider == "siglip2":
        resources["siglip2_runtime"] = load_siglip2_runtime(
            model_name=model_name,
            cache_dir=cache_dir,
        )
        return resources
    if normalized_provider == "openrouter":
        resources["client"] = create_openrouter_client()
        return resources
    raise RuntimeError(f"Unsupported provider: {normalized_provider}")


def run_classification_inference(
    *,
    provider_resources: Mapping[str, Any],
    provider: str,
    model_name: str,
    pil_image: Image.Image,
    candidate_labels: list[str],
    top_k: int,
    reasoning_effort: Optional[str],
) -> dict[str, Any]:
    normalized_provider = normalize_provider(provider)
    if normalized_provider == "siglip2":
        runtime = provider_resources.get("siglip2_runtime")
        if runtime is None:
            raise RuntimeError("SigLIP2 inference requested without an initialized runtime.")
        return run_siglip2_inference(
            runtime=runtime,
            image=pil_image,
            candidate_labels=candidate_labels,
        )
    if normalized_provider == "openrouter":
        return run_openrouter_classification_inference(
            image=pil_image,
            candidate_labels=candidate_labels,
            model_name=model_name,
            top_k=top_k,
            reasoning_effort=reasoning_effort or DEFAULT_REASONING_EFFORT,
            client=provider_resources.get("client"),
        )
    raise RuntimeError(f"Unsupported provider: {normalized_provider}")


def normalize_predictions(
    raw_predictions: Iterable[Mapping[str, Any]],
    catalog: ClassificationClassCatalog,
) -> list[dict[str, Any]]:
    normalized_predictions: list[dict[str, Any]] = []
    for rank, item in enumerate(raw_predictions, start=1):
        candidate_label = str(item.get("label", ""))
        canonical_label = catalog.canonical_for_candidate(candidate_label)
        normalized_predictions.append(
            {
                "rank": rank,
                "candidate_label": candidate_label,
                "label": canonical_label,
                "display_label": catalog.display_for_canonical(canonical_label),
                "score": float(item.get("score", 0.0)),
            }
        )
    return normalized_predictions


def load_pil_image(image_path: Path) -> Image.Image:
    with Image.open(image_path) as image:
        return image.convert("RGB")


def evaluate_image_record(
    *,
    record: ClassificationImageRecord,
    dataset: ClassificationDataset,
    provider_resources: Mapping[str, Any],
    provider: str,
    model_name: str,
    top_k: int,
    reasoning_effort: Optional[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "image_name": record.image_name,
        "image_path": str(record.image_path),
        "image_path_raw": record.image_path_raw,
        "gt_class": record.gt_class,
        "gt_class_de": record.gt_class_de,
        "provider": provider,
        "model_name": model_name,
    }

    if not record.image_path.exists():
        return {
            **result,
            "status": "missing_file",
            "error": f"Image file does not exist: {record.image_path}",
            "pred_top1": None,
            "pred_top1_display": None,
            "pred_top1_score": None,
            "correct_top1": None,
            "correct_topk": None,
            "gt_rank": None,
            "gt_score": None,
            "topk_predictions": [],
            "predictions": [],
        }

    try:
        pil_image = load_pil_image(record.image_path)
        inference = run_classification_inference(
            provider_resources=provider_resources,
            provider=provider,
            model_name=model_name,
            pil_image=pil_image,
            candidate_labels=dataset.catalog.candidate_labels,
            top_k=top_k,
            reasoning_effort=reasoning_effort,
        )
        predictions = normalize_predictions(inference["predictions"], dataset.catalog)
        effective_top_k = min(max(1, top_k), len(predictions)) if predictions else max(1, top_k)
        topk_predictions = predictions[:effective_top_k]
        top_prediction = predictions[0] if predictions else None

        gt_prediction = next(
            (prediction for prediction in predictions if prediction["label"] == record.gt_class),
            None,
        )

        response_payload = {
            **result,
            "status": "ok",
            "error": None,
            "pred_top1": top_prediction["label"] if top_prediction else None,
            "pred_top1_display": (
                top_prediction["display_label"] if top_prediction else None
            ),
            "pred_top1_score": top_prediction["score"] if top_prediction else None,
            "correct_top1": bool(top_prediction and top_prediction["label"] == record.gt_class),
            "correct_topk": any(
                prediction["label"] == record.gt_class for prediction in topk_predictions
            ),
            "gt_rank": gt_prediction["rank"] if gt_prediction else None,
            "gt_score": gt_prediction["score"] if gt_prediction else None,
            "topk_predictions": topk_predictions,
            "predictions": predictions,
        }
        if provider == "openrouter":
            response_payload["requested_prediction_count"] = inference.get(
                "requested_prediction_count"
            )
            response_payload["provider_response_json"] = inference.get("response_json")
        return response_payload
    except Exception as exc:
        return {
            **result,
            "status": "error",
            "error": str(exc),
            "pred_top1": None,
            "pred_top1_display": None,
            "pred_top1_score": None,
            "correct_top1": None,
            "correct_topk": None,
            "gt_rank": None,
            "gt_score": None,
            "topk_predictions": [],
            "predictions": [],
        }


def result_to_summary_row(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "image_name": result.get("image_name"),
        "image_path": result.get("image_path"),
        "gt_class": result.get("gt_class"),
        "gt_class_de": result.get("gt_class_de"),
        "pred_top1": result.get("pred_top1"),
        "pred_top1_display": result.get("pred_top1_display"),
        "pred_top1_score": result.get("pred_top1_score"),
        "correct_top1": result.get("correct_top1"),
        "correct_topk": result.get("correct_topk"),
        "gt_rank": result.get("gt_rank"),
        "gt_score": result.get("gt_score"),
        "status": result.get("status"),
        "error": result.get("error"),
        "topk_predictions_json": json.dumps(
            result.get("topk_predictions", []),
            ensure_ascii=False,
        ),
    }


def build_summary_df(results: list[Mapping[str, Any]]) -> pd.DataFrame:
    rows = [result_to_summary_row(result) for result in results]
    columns = [
        "image_name",
        "image_path",
        "gt_class",
        "gt_class_de",
        "pred_top1",
        "pred_top1_display",
        "pred_top1_score",
        "correct_top1",
        "correct_topk",
        "gt_rank",
        "gt_score",
        "status",
        "error",
        "topk_predictions_json",
    ]
    dataframe = pd.DataFrame(rows, columns=columns)
    if not dataframe.empty:
        dataframe = dataframe.sort_values(["status", "image_name"], ascending=[True, True])
    return dataframe


def most_common_value(series: pd.Series) -> Optional[str]:
    cleaned = series.dropna().astype(str)
    if cleaned.empty:
        return None
    return str(cleaned.value_counts().index[0])


def build_per_class_df(
    summary_df: pd.DataFrame,
    dataset: ClassificationDataset,
) -> pd.DataFrame:
    columns = [
        "gt_class",
        "gt_class_display",
        "support",
        "top1_accuracy",
        "topk_accuracy",
        "mean_top1_confidence",
        "mean_gt_rank",
        "most_common_wrong_prediction",
        "most_common_wrong_prediction_display",
    ]
    ok_df = summary_df.loc[summary_df["status"] == "ok"].copy()
    if ok_df.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for gt_class, group in ok_df.groupby("gt_class", sort=True):
        wrong_predictions = group.loc[group["correct_top1"] == False, "pred_top1"]
        most_common_wrong = most_common_value(wrong_predictions)
        rows.append(
            {
                "gt_class": gt_class,
                "gt_class_display": dataset.catalog.display_for_canonical(str(gt_class)),
                "support": int(len(group)),
                "top1_accuracy": float(group["correct_top1"].astype(float).mean()),
                "topk_accuracy": float(group["correct_topk"].astype(float).mean()),
                "mean_top1_confidence": float(group["pred_top1_score"].dropna().astype(float).mean())
                if not group["pred_top1_score"].dropna().empty
                else 0.0,
                "mean_gt_rank": float(group["gt_rank"].dropna().astype(float).mean())
                if not group["gt_rank"].dropna().empty
                else 0.0,
                "most_common_wrong_prediction": most_common_wrong,
                "most_common_wrong_prediction_display": (
                    dataset.catalog.display_for_canonical(most_common_wrong)
                    if most_common_wrong
                    else None
                ),
            }
        )

    dataframe = pd.DataFrame(rows, columns=columns)
    if not dataframe.empty:
        dataframe = dataframe.sort_values(["support", "gt_class"], ascending=[False, True])
    return dataframe


def compute_aggregate_summary(
    summary_df: pd.DataFrame,
    *,
    top_k: int,
    dataset: ClassificationDataset,
) -> dict[str, Any]:
    if summary_df.empty or "status" not in summary_df.columns:
        return {
            "images_total": 0,
            "images_ok": 0,
            "images_error": 0,
            "images_missing_file": 0,
            "classes_total": dataset.num_classes,
            "classes_evaluated": 0,
            "top_k": top_k,
            "top1_accuracy": 0.0,
            "topk_accuracy": 0.0,
            "mean_top1_confidence": 0.0,
            "mean_gt_rank": 0.0,
        }

    status_counts = summary_df["status"].fillna("unknown").value_counts().to_dict()
    ok_df = summary_df.loc[summary_df["status"] == "ok"].copy()

    return {
        "images_total": int(len(summary_df)),
        "images_ok": int(status_counts.get("ok", 0)),
        "images_error": int(status_counts.get("error", 0)),
        "images_missing_file": int(status_counts.get("missing_file", 0)),
        "classes_total": int(dataset.num_classes),
        "classes_evaluated": int(ok_df["gt_class"].nunique()) if not ok_df.empty else 0,
        "top_k": int(top_k),
        "top1_accuracy": float(ok_df["correct_top1"].astype(float).mean()) if not ok_df.empty else 0.0,
        "topk_accuracy": float(ok_df["correct_topk"].astype(float).mean()) if not ok_df.empty else 0.0,
        "mean_top1_confidence": (
            float(ok_df["pred_top1_score"].dropna().astype(float).mean())
            if not ok_df.empty and not ok_df["pred_top1_score"].dropna().empty
            else 0.0
        ),
        "mean_gt_rank": (
            float(ok_df["gt_rank"].dropna().astype(float).mean())
            if not ok_df.empty and not ok_df["gt_rank"].dropna().empty
            else 0.0
        ),
    }


def write_run_outputs(
    *,
    run_dir: Path,
    config_payload: Mapping[str, Any],
    aggregate_summary: Mapping[str, Any],
    results: list[Mapping[str, Any]],
    summary_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
) -> dict[str, Path]:
    config_path = run_dir / "config.json"
    summary_path = run_dir / "summary.json"
    per_image_predictions_path = run_dir / "per_image_predictions.jsonl"
    per_image_summary_path = run_dir / "per_image_summary.csv"
    per_class_summary_path = run_dir / "per_class_summary.csv"

    write_json(config_path, config_payload)
    write_json(summary_path, aggregate_summary)
    for result in results:
        append_jsonl(per_image_predictions_path, result)
    summary_df.to_csv(per_image_summary_path, index=False)
    per_class_df.to_csv(per_class_summary_path, index=False)

    return {
        "config_path": config_path,
        "summary_path": summary_path,
        "per_image_predictions_path": per_image_predictions_path,
        "per_image_summary_path": per_image_summary_path,
        "per_class_summary_path": per_class_summary_path,
    }


def run_evaluation(
    *,
    dataset: ClassificationDataset,
    records: list[ClassificationImageRecord],
    command_mode: str,
    provider: str,
    model_name: str,
    cache_dir: str,
    top_k: int,
    wandb_project: str,
    output_root: Path,
    run_name: Optional[str],
    label_key: str,
    display_key: str,
    reasoning_effort: Optional[str],
    image_name: Optional[str] = None,
    max_images: Optional[int] = None,
) -> dict[str, Any]:
    run_dir = make_run_dir(
        output_root,
        run_name=run_name or model_name.replace("/", "__"),
    )
    requested_prediction_count = (
        min(max(1, top_k), dataset.num_classes) if provider == "openrouter" else None
    )
    config_payload = build_wandb_config(
        command_mode=command_mode,
        dataset=dataset,
        provider=provider,
        model_name=model_name,
        run_dir=run_dir,
        output_root=output_root,
        label_key=label_key,
        display_key=display_key,
        top_k=top_k,
        cache_dir=cache_dir,
        reasoning_effort=reasoning_effort,
        requested_prediction_count=requested_prediction_count,
        image_name=image_name,
        max_images=max_images,
    )
    write_json(run_dir / "config.json", config_payload)

    wandb_run = create_classification_wandb_run(
        command_mode=command_mode,
        dataset=dataset,
        provider=provider,
        model_name=model_name,
        wandb_project=wandb_project,
        run_dir=run_dir,
        output_root=output_root,
        label_key=label_key,
        display_key=display_key,
        top_k=top_k,
        cache_dir=cache_dir,
        reasoning_effort=reasoning_effort,
        requested_prediction_count=requested_prediction_count,
        image_name=image_name,
        max_images=max_images,
    )
    update_wandb_summary(wandb_run, {"status": "running"})

    try:
        provider_resources = initialize_provider_resources(
            provider=provider,
            model_name=model_name,
            cache_dir=cache_dir,
        )

        results: list[dict[str, Any]] = []
        iterator = tqdm(
            records,
            desc="Evaluating images",
            unit="image",
            total=len(records),
        )
        for index, record in enumerate(iterator, start=1):
            result = evaluate_image_record(
                record=record,
                dataset=dataset,
                provider_resources=provider_resources,
                provider=provider,
                model_name=model_name,
                top_k=top_k,
                reasoning_effort=reasoning_effort,
            )
            results.append(result)
            if result["status"] == "ok":
                log_wandb_metrics(
                    wandb_run,
                    {
                        "correct_top1": int(bool(result["correct_top1"])),
                        "correct_topk": int(bool(result["correct_topk"])),
                    },
                    prefix="per_image",
                    step=index,
                )

        summary_df = build_summary_df(results)
        per_class_df = build_per_class_df(summary_df, dataset)
        aggregate_summary = compute_aggregate_summary(
            summary_df,
            top_k=top_k,
            dataset=dataset,
        )
        output_paths = write_run_outputs(
            run_dir=run_dir,
            config_payload=config_payload,
            aggregate_summary=aggregate_summary,
            results=results,
            summary_df=summary_df,
            per_class_df=per_class_df,
        )

        log_wandb_metrics(wandb_run, aggregate_summary, prefix="dataset")
        update_wandb_summary(wandb_run, {"status": "ok"})
        update_wandb_summary(wandb_run, aggregate_summary, prefix="dataset")
        if not summary_df.empty:
            wandb_run.log({"per_image_summary": dataframe_to_wandb_table(summary_df)})
        if not per_class_df.empty:
            wandb_run.log({"per_class_summary": dataframe_to_wandb_table(per_class_df)})
        log_wandb_output_artifact(
            wandb_run,
            run_dir=run_dir,
            artifact_name=f"zero-shot-classification-{run_dir.name}",
            include_paths=list(output_paths.values()),
        )

        return {
            "provider": provider,
            "model_name": model_name,
            "run_dir": run_dir,
            "aggregate_summary": aggregate_summary,
            "summary_df": summary_df,
            "per_class_df": per_class_df,
        }
    except Exception:
        update_wandb_summary(wandb_run, {"status": "failed"})
        raise
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def print_single_result(result: Mapping[str, Any]) -> None:
    summary_df: pd.DataFrame = result["summary_df"]
    aggregate_summary = result["aggregate_summary"]
    print(f"Finished single-image classification with provider: {result['provider']}")
    print(f"Finished single-image classification with model: {result['model_name']}")
    print(f"Run directory: {result['run_dir']}")
    print("Summary:")
    print(json.dumps(aggregate_summary, indent=2))
    if not summary_df.empty:
        print("Prediction:")
        print(summary_df.head(1).to_string(index=False))


def print_dataset_result(result: Mapping[str, Any]) -> None:
    summary_df: pd.DataFrame = result["summary_df"]
    per_class_df: pd.DataFrame = result["per_class_df"]
    aggregate_summary = result["aggregate_summary"]

    print(f"Finished dataset classification with provider: {result['provider']}")
    print(f"Finished dataset classification with model: {result['model_name']}")
    print(f"Run directory: {result['run_dir']}")
    print("Aggregate summary:")
    print(json.dumps(aggregate_summary, indent=2))

    if not summary_df.empty:
        status_counts = summary_df["status"].value_counts(dropna=False).to_dict()
        print(f"Status counts: {status_counts}")
        print("Per-image summary preview:")
        print(summary_df.head(20).to_string(index=False))

    if not per_class_df.empty:
        print("Per-class summary preview:")
        print(per_class_df.head(20).to_string(index=False))


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.top_k < 1:
            parser.error("--top-k must be >= 1.")
        if getattr(args, "max_images", None) is not None and args.max_images < 1:
            parser.error("--max-images must be >= 1.")

        loaded_env = load_env_file(args.env_file)
        if loaded_env is not None:
            print(f"Loaded environment variables from {loaded_env.path}")
        provider = normalize_provider(args.provider)
        validate_required_env_vars(normalized_provider=provider, env_load=loaded_env)
        effective_reasoning_effort = resolve_effective_reasoning_effort(
            provider,
            args.reasoning_effort,
        )
        effective_model_name = resolve_effective_model_name(
            provider=provider,
            model_name=args.model,
        )
        wandb_project = args.wandb_project.strip()
        if not wandb_project:
            parser.error("--wandb-project must not be empty.")

        dataset = ClassificationDataset.from_paths(
            classes_json_path=args.classes_json,
            images_json_path=args.images_json,
            label_key=args.label_key,
            display_key=args.display_key,
        )
    except Exception as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        return 1

    print(
        "Loaded dataset "
        f"{dataset.images_json_path} with {dataset.num_images} images and {dataset.num_classes} classes."
    )

    try:
        if args.command == "eval-one":
            record = dataset.get_image(args.image_name)
            result = run_evaluation(
                dataset=dataset,
                records=[record],
                command_mode="eval-one",
                provider=provider,
                model_name=effective_model_name,
                cache_dir=args.cache_dir,
                top_k=args.top_k,
                wandb_project=wandb_project,
                output_root=args.output_root,
                run_name=args.run_name,
                label_key=args.label_key,
                display_key=args.display_key,
                reasoning_effort=effective_reasoning_effort,
                image_name=args.image_name,
            )
            print_single_result(result)
            summary_df = result["summary_df"]
            if summary_df.empty or summary_df.iloc[0]["status"] != "ok":
                return 1
            return 0

        records = dataset.iter_images(max_images=args.max_images)
        result = run_evaluation(
            dataset=dataset,
            records=records,
            command_mode="eval-all",
            provider=provider,
            model_name=effective_model_name,
            cache_dir=args.cache_dir,
            top_k=args.top_k,
            wandb_project=wandb_project,
            output_root=args.output_root,
            run_name=args.run_name,
            label_key=args.label_key,
            display_key=args.display_key,
            reasoning_effort=effective_reasoning_effort,
            max_images=args.max_images,
        )
        print_dataset_result(result)
        return 0
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
