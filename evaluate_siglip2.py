import argparse
import json
from pathlib import Path

from openrouter_counting_utils import load_env_file
from siglip2_inference import (
    DEFAULT_SIGLIP2_CACHE_DIR,
    DEFAULT_SIGLIP2_MODEL,
    load_image,
    load_siglip2_runtime,
    run_siglip2_inference,
)

DEFAULT_CLASSES = "20260311_classes_gpt5-4.json"
DEFAULT_ENV_FILE = ".env.local"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run SigLIP2 zero-shot classification for a single image."
    )
    parser.add_argument("image", help="Path or URL to the image to evaluate.")
    parser.add_argument(
        "--classes",
        default=DEFAULT_CLASSES,
        help=(
            "Path to the classes JSON file. "
            f"Default: {DEFAULT_CLASSES} (also resolved from ./classification/ if needed)."
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_SIGLIP2_MODEL,
        help=f"Hugging Face model checkpoint. Default: {DEFAULT_SIGLIP2_MODEL}",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top classes to print. Default: 5.",
    )
    parser.add_argument(
        "--label-key",
        default="name_en",
        choices=["name", "name_en"],
        help="JSON field used as candidate label for inference. Default: name_en.",
    )
    parser.add_argument(
        "--display-key",
        default="name",
        choices=["name", "name_en"],
        help="JSON field printed in the output. Default: name.",
    )
    parser.add_argument(
        "--cache-dir",
        default=DEFAULT_SIGLIP2_CACHE_DIR,
        help=f"Writable cache directory for Hugging Face files. Default: {DEFAULT_SIGLIP2_CACHE_DIR}.",
    )
    parser.add_argument(
        "--env-file",
        default=DEFAULT_ENV_FILE,
        help=f"Env file to read HF credentials from. Default: {DEFAULT_ENV_FILE}.",
    )
    return parser.parse_args()


def resolve_classes_path(raw_path):
    path = Path(raw_path)
    if path.exists():
        return path

    alt_path = Path("classification") / raw_path
    if alt_path.exists():
        return alt_path

    raise FileNotFoundError(f"Could not find classes JSON: {raw_path}")


def load_classes(classes_path, label_key, display_key):
    with open(classes_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, list):
        raise ValueError("Classes JSON must contain a top-level list.")

    candidate_labels = []
    display_by_candidate = {}
    canonical_by_candidate = {}

    for entry in payload:
        if isinstance(entry, str):
            candidate_label = entry
            display_label = entry
            canonical_label = entry
        elif isinstance(entry, dict):
            candidate_label = str(entry.get(label_key, "")).strip()
            display_label = str(entry.get(display_key, "")).strip() or candidate_label
            canonical_label = str(entry.get("name_en", "")).strip() or candidate_label
        else:
            raise ValueError(f"Unsupported class entry: {entry!r}")

        if not candidate_label:
            raise ValueError(f"Missing label '{label_key}' in class entry: {entry!r}")

        candidate_labels.append(candidate_label)
        display_by_candidate[candidate_label] = display_label
        canonical_by_candidate[candidate_label] = canonical_label

    if not candidate_labels:
        raise ValueError("No classes found in the JSON file.")

    return candidate_labels, display_by_candidate, canonical_by_candidate


def main():
    args = parse_args()

    env_path = load_env_file(args.env_file)
    classes_path = resolve_classes_path(args.classes)
    candidate_labels, display_by_candidate, canonical_by_candidate = load_classes(
        classes_path,
        label_key=args.label_key,
        display_key=args.display_key,
    )
    image = load_image(args.image)
    runtime = load_siglip2_runtime(
        model_name=args.model,
        cache_dir=args.cache_dir,
    )
    inference = run_siglip2_inference(
        runtime=runtime,
        image=image,
        candidate_labels=candidate_labels,
    )

    print(f"Image: {args.image}")
    print(f"Classes: {classes_path}")
    print(f"Model: {args.model}")
    if env_path is not None:
        print(f"Env file: {env_path.path}")
    print()
    print(f"Top {min(args.top_k, len(inference['predictions']))} predictions:")

    for index, item in enumerate(inference["predictions"][: args.top_k], start=1):
        candidate_label = item["label"]
        display_label = display_by_candidate.get(candidate_label, candidate_label)
        canonical_label = canonical_by_candidate.get(candidate_label, candidate_label)
        confidence = item["score"]
        print(
            f"{index}. {display_label} "
            f"(inference label: {candidate_label}; canonical label: {canonical_label}) - "
            f"{confidence:.4f} ({confidence:.2%})"
        )


if __name__ == "__main__":
    main()
