import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pycocotools.mask as mask_utils
import torch
from PIL import Image

MPLCONFIGDIR = Path(".cache/matplotlib").resolve()
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt
from matplotlib import patches

from sam3.agent.client_sam3 import call_sam_service
from sam3.agent.helpers.mask_overlap_removal import remove_overlapping_masks
from sam3.eval.postprocessors import PostProcessImage
from sam3.model.box_ops import box_xyxy_to_xywh
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.utils.misc import copy_data_to_device
from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image as Sam3Image,
    InferenceMetadata,
)
from sam3.train.masks_ops import rle_encode
from sam3.train.transforms.basic_for_api import (
    ComposeAPI,
    NormalizeAPI,
    RandomResizeAPI,
    ToTensorAPI,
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


def sanitize_filename(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    sanitized = sanitized.strip("._")
    return sanitized or "query"


def get_color(index: int):
    return plt.get_cmap("tab20")(index % 20)[:3]


def plot_mask(mask, color, ax, alpha: float = 0.4):
    mask_img = torch.as_tensor(mask).cpu().numpy().astype(float)
    overlay = torch.zeros(
        (*mask_img.shape, 4), dtype=torch.float32
    ).numpy()
    overlay[..., :3] = color
    overlay[..., 3] = mask_img * alpha
    ax.imshow(overlay)


def plot_bbox(img_height, img_width, box, text, color, ax):
    x, y, w, h = box
    x *= img_width
    w *= img_width
    y *= img_height
    h *= img_height
    rect = patches.Rectangle(
        (x, y),
        w,
        h,
        linewidth=1.5,
        edgecolor=color,
        facecolor="none",
    )
    ax.add_patch(rect)
    ax.text(
        x,
        max(0, y - 5),
        text,
        color=color,
        weight="bold",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.75, "pad": 2},
    )


def open_image(image_path: Path):
    if sys.platform == "darwin":
        subprocess.run(["open", str(image_path)], check=False)
        return

    if os.name == "nt":
        os.startfile(str(image_path))  # type: ignore[attr-defined]
        return

    subprocess.run(["xdg-open", str(image_path)], check=False)


def get_image_arg(image_path: Path) -> str:
    try:
        return str(image_path.relative_to(Path.cwd()))
    except ValueError:
        return str(image_path)


def build_inference_transform():
    return ComposeAPI(
        transforms=[
            RandomResizeAPI(
                sizes=1008,
                max_size=1008,
                square=True,
                consistent_transform=False,
            ),
            ToTensorAPI(),
            NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def build_postprocessor(threshold: float, device: torch.device):
    return PostProcessImage(
        max_dets_per_img=-1,
        iou_type="segm",
        use_original_sizes_box=True,
        use_original_sizes_mask=True,
        convert_mask_to_rle=False,
        always_interpolate_masks_on_gpu=device.type == "cuda",
        detection_threshold=threshold,
        to_cpu=False,
    )


def create_multiclass_datapoint(image: Image.Image, class_names: list[str]) -> Datapoint:
    height, width = image.height, image.width
    queries = []
    for query_id, class_name in enumerate(class_names, start=1):
        queries.append(
            FindQueryLoaded(
                query_text=class_name,
                image_id=0,
                object_ids_output=[],
                is_exhaustive=True,
                query_processing_order=0,
                inference_metadata=InferenceMetadata(
                    coco_image_id=query_id,
                    original_image_id=query_id,
                    original_category_id=1,
                    original_size=(height, width),
                    object_id=0,
                    frame_index=0,
                ),
            )
        )
    return Datapoint(
        find_queries=queries,
        images=[Sam3Image(data=image, objects=[], size=(height, width))],
    )


def merge_processed_results(processed_results, class_names: list[str]):
    merged = {"scores": [], "boxes": [], "masks": []}
    instance_labels = []

    for query_id, class_name in enumerate(class_names, start=1):
        result = processed_results.get(query_id)
        if result is None or result["scores"].numel() == 0:
            continue

        merged["scores"].append(result["scores"])
        merged["boxes"].append(result["boxes"])
        merged["masks"].append(result["masks"])
        instance_labels.extend([class_name] * int(result["scores"].shape[0]))

    if not merged["scores"]:
        return None, []

    return (
        {
            "scores": torch.cat(merged["scores"], dim=0),
            "boxes": torch.cat(merged["boxes"], dim=0),
            "masks": torch.cat(merged["masks"], dim=0),
        },
        instance_labels,
    )


def sort_serialized_predictions(serialized_response: dict):
    scores = serialized_response["pred_scores"]
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    for key in ("pred_scores", "pred_boxes", "pred_masks", "pred_labels"):
        serialized_response[key] = [serialized_response[key][i] for i in order]
    return serialized_response


def serialize_multiclass_results(
    image_path: Path,
    merged_results,
    instance_labels: list[str],
):
    orig_img_w, orig_img_h = Image.open(image_path).size
    if merged_results is None:
        return {
            "original_image_path": str(image_path),
            "orig_img_h": orig_img_h,
            "orig_img_w": orig_img_w,
            "pred_boxes": [],
            "pred_masks": [],
            "pred_scores": [],
            "pred_labels": [],
        }

    pred_boxes_xyxy = merged_results["boxes"].detach().cpu()
    pred_boxes_xywh = box_xyxy_to_xywh(pred_boxes_xyxy.clone())
    pred_boxes_xywh[:, 0] /= orig_img_w
    pred_boxes_xywh[:, 1] /= orig_img_h
    pred_boxes_xywh[:, 2] /= orig_img_w
    pred_boxes_xywh[:, 3] /= orig_img_h

    pred_masks = rle_encode(merged_results["masks"].detach().cpu().squeeze(1))
    serialized_response = {
        "original_image_path": str(image_path),
        "orig_img_h": orig_img_h,
        "orig_img_w": orig_img_w,
        "pred_boxes": pred_boxes_xywh.tolist(),
        "pred_masks": [mask["counts"] for mask in pred_masks],
        "pred_scores": merged_results["scores"].detach().cpu().tolist(),
        "pred_labels": instance_labels,
    }
    serialized_response = sort_serialized_predictions(serialized_response)
    serialized_response = remove_overlapping_masks(serialized_response)
    if "kept_indices" in serialized_response:
        kept_indices = serialized_response["kept_indices"]
        serialized_response["pred_labels"] = [
            serialized_response["pred_labels"][i] for i in kept_indices
        ]
    return serialized_response


def render_multiclass_visualization(serialized_response: dict, output_image_path: Path):
    image = Image.open(serialized_response["original_image_path"]).convert("RGB")
    image_width, image_height = image.size
    fig, ax = plt.subplots(
        figsize=(max(8, image_width / 120), max(6, image_height / 120))
    )
    ax.imshow(image)

    for idx, (box, mask_rle, score, label) in enumerate(
        zip(
            serialized_response["pred_boxes"],
            serialized_response["pred_masks"],
            serialized_response["pred_scores"],
            serialized_response["pred_labels"],
        )
    ):
        color = get_color(idx)
        decoded_mask = mask_utils.decode(
            {
                "size": [
                    serialized_response["orig_img_h"],
                    serialized_response["orig_img_w"],
                ],
                "counts": mask_rle,
            }
        )
        if decoded_mask.ndim == 3:
            decoded_mask = decoded_mask[:, :, 0]
        plot_mask(decoded_mask > 0, color=color, ax=ax)
        plot_bbox(
            serialized_response["orig_img_h"],
            serialized_response["orig_img_w"],
            box,
            text=f"{label} ({score:.2f})",
            color=color,
            ax=ax,
        )

    ax.axis("off")
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_image_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def build_multiclass_output_paths(
    output_dir: str, image_arg: str, class_names: list[str]
) -> tuple[Path, Path]:
    output_root = Path(output_dir) / image_arg.replace("/", "-")
    output_root.mkdir(parents=True, exist_ok=True)
    prompt_slug = "__".join(sanitize_filename(class_name) for class_name in class_names)
    return output_root / f"{prompt_slug}.json", output_root / f"{prompt_slug}.png"


def run_single_mode(
    processor: Sam3Processor,
    image_arg: str,
    prompt: str,
    output_dir: str,
) -> Path:
    output_json_path = Path(
        call_sam_service(
            sam3_processor=processor,
            image_path=image_arg,
            text_prompt=prompt,
            output_folder_path=output_dir,
        )
    )
    output_image_path = output_json_path.with_suffix(".png")
    if not output_image_path.is_file():
        raise FileNotFoundError(
            f"Visualization was not created at: {output_image_path}"
        )
    return output_image_path


def run_multiclass_mode(
    model,
    image_path: Path,
    image_arg: str,
    class_names: list[str],
    output_dir: str,
    threshold: float,
) -> Path:
    image = Image.open(image_path).convert("RGB")
    transform = build_inference_transform()
    device = next(model.parameters()).device
    postprocessor = build_postprocessor(threshold, device)
    datapoint = create_multiclass_datapoint(image, class_names)
    datapoint = transform(datapoint)

    batch = collate_fn_api([datapoint], dict_key="classes")["classes"]
    batch = copy_data_to_device(batch, device, non_blocking=True)

    with torch.inference_mode():
        output = model(batch)
    processed_results = postprocessor.process_results(output, batch.find_metadatas)
    merged_results, instance_labels = merge_processed_results(
        processed_results, class_names
    )
    serialized_response = serialize_multiclass_results(
        image_path=image_path,
        merged_results=merged_results,
        instance_labels=instance_labels,
    )

    output_json_path, output_image_path = build_multiclass_output_paths(
        output_dir=output_dir,
        image_arg=image_arg,
        class_names=class_names,
    )
    with output_json_path.open("w", encoding="utf-8") as handle:
        json.dump(serialized_response, handle, indent=4)
    render_multiclass_visualization(serialized_response, output_image_path)
    print(f"Visualization saved to: {output_image_path}")
    return output_image_path


def validate_args(args):
    if args.mode == "multi" and not args.classes:
        raise ValueError("Multi mode requires at least one class via --classes.")


def main():
    args = parse_args()
    validate_args(args)
    MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    image_arg = get_image_arg(image_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam3_image_model(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    if args.mode == "single":
        processor = Sam3Processor(model, device=device, confidence_threshold=args.threshold)
        output_image_path = run_single_mode(
            processor=processor,
            image_arg=image_arg,
            prompt=args.prompt,
            output_dir=args.output_dir,
        )
        print(f"Visualization saved to: {output_image_path}")
    else:
        output_image_path = run_multiclass_mode(
            model=model,
            image_path=image_path,
            image_arg=image_arg,
            class_names=args.classes,
            output_dir=args.output_dir,
            threshold=args.threshold,
        )

    if not args.no_open:
        open_image(output_image_path)


if __name__ == "__main__":
    main()
