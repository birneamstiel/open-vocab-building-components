import argparse
import os
import subprocess
import sys
from pathlib import Path

from sam3_inference import (
    ensure_matplotlib_cache_dir,
    get_image_arg,
    load_sam3_runtime,
    run_sam3_multiclass_inference,
    run_sam3_single_prompt,
    write_multiclass_outputs,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run SAM3 image inference, save a visualization, and open it."
    )
    parser.add_argument(
        "--mode",
        choices=("single", "multi"),
        default="single",
        help="Inference mode. Use 'multi' to batch several class prompts together.",
    )
    parser.add_argument(
        "--image",
        default="spind.jpg",
        help="Path to the input image.",
    )
    parser.add_argument(
        "--prompt",
        default="locker",
        help="Single text prompt used in default mode.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help='Class prompts for multi mode, e.g. --classes "large window" "horizontal clerestory window".',
    )
    parser.add_argument(
        "--output-dir",
        default="sam3_output",
        help="Directory used for the JSON response and rendered PNG.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional local checkpoint path. Falls back to the cached Hugging Face checkpoint.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Confidence threshold used for detections.",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Save the visualization without opening it.",
    )
    return parser.parse_args()


def open_image(image_path: Path):
    if sys.platform == "darwin":
        subprocess.run(["open", str(image_path)], check=False)
        return

    if os.name == "nt":
        os.startfile(str(image_path))  # type: ignore[attr-defined]
        return

    subprocess.run(["xdg-open", str(image_path)], check=False)


def validate_args(args):
    if args.mode == "multi" and not args.classes:
        raise ValueError("Multi mode requires at least one class via --classes.")


def main():
    args = parse_args()
    validate_args(args)
    ensure_matplotlib_cache_dir()

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    image_arg = get_image_arg(image_path)

    runtime = load_sam3_runtime(
        checkpoint_path=args.checkpoint,
        threshold=args.threshold,
    )

    if args.mode == "single":
        output_image_path = run_sam3_single_prompt(
            image_arg=image_arg,
            prompt=args.prompt,
            output_dir=args.output_dir,
            runtime=runtime,
        )
        print(f"Visualization saved to: {output_image_path}")
    else:
        inference = run_sam3_multiclass_inference(
            image_path=image_path,
            class_names=args.classes,
            runtime=runtime,
            threshold=args.threshold,
        )
        _, output_image_path = write_multiclass_outputs(
            serialized_response=inference["serialized_response"],
            output_dir=args.output_dir,
            image_arg=image_arg,
            class_names=args.classes,
        )
        print(f"Visualization saved to: {output_image_path}")

    if not args.no_open:
        open_image(output_image_path)


if __name__ == "__main__":
    main()
