from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pycocotools.mask as mask_utils
import torch
from PIL import Image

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

DEFAULT_MPLCONFIGDIR = Path(".cache/matplotlib").resolve()


@dataclass
class Sam3Runtime:
    model: Any
    device: torch.device
    checkpoint_path: Optional[str]
    threshold: float


def ensure_matplotlib_cache_dir() -> Path:
    mplconfigdir = DEFAULT_MPLCONFIGDIR
    os.environ.setdefault("MPLCONFIGDIR", str(mplconfigdir))
    mplconfigdir.mkdir(parents=True, exist_ok=True)
    return mplconfigdir


def sanitize_filename(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    sanitized = sanitized.strip("._")
    return sanitized or "query"


def get_image_arg(image_path: Path) -> str:
    try:
        return str(image_path.relative_to(Path.cwd()))
    except ValueError:
        return str(image_path)


def load_sam3_runtime(
    checkpoint_path: Optional[str] = None,
    threshold: float = 0.5,
    device: Optional[str] = None,
) -> Sam3Runtime:
    resolved_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_sam3_image_model(
        checkpoint_path=checkpoint_path,
        device=str(resolved_device),
    )
    return Sam3Runtime(
        model=model,
        device=resolved_device,
        checkpoint_path=checkpoint_path,
        threshold=threshold,
    )


def build_single_prompt_processor(runtime: Sam3Runtime) -> Sam3Processor:
    return Sam3Processor(
        runtime.model,
        device=str(runtime.device),
        confidence_threshold=runtime.threshold,
    )


def build_inference_transform() -> ComposeAPI:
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


def build_postprocessor(threshold: float, device: torch.device) -> PostProcessImage:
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


def create_multiclass_datapoint(
    image: Image.Image,
    class_names: Sequence[str],
) -> Datapoint:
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


def merge_processed_results(
    processed_results: Mapping[int, Mapping[str, torch.Tensor]],
    class_names: Sequence[str],
) -> tuple[Optional[dict[str, torch.Tensor]], list[str]]:
    merged: dict[str, list[torch.Tensor]] = {"scores": [], "boxes": [], "masks": []}
    instance_labels: list[str] = []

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


def sort_serialized_predictions(serialized_response: dict[str, Any]) -> dict[str, Any]:
    scores = serialized_response["pred_scores"]
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    for key in ("pred_scores", "pred_boxes", "pred_masks", "pred_labels"):
        serialized_response[key] = [serialized_response[key][index] for index in order]
    return serialized_response


def serialize_multiclass_results(
    image_path: Path,
    merged_results: Optional[Mapping[str, torch.Tensor]],
    instance_labels: Sequence[str],
) -> dict[str, Any]:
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
        "pred_labels": list(instance_labels),
    }
    serialized_response = sort_serialized_predictions(serialized_response)
    serialized_response = remove_overlapping_masks(serialized_response)
    if "kept_indices" in serialized_response:
        kept_indices = serialized_response["kept_indices"]
        serialized_response["pred_labels"] = [
            serialized_response["pred_labels"][index] for index in kept_indices
        ]
    return serialized_response


def run_sam3_multiclass_inference(
    image_path: Path | str,
    class_names: Sequence[str],
    runtime: Sam3Runtime,
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    resolved_image_path = Path(image_path).expanduser().resolve()
    image = Image.open(resolved_image_path).convert("RGB")
    effective_threshold = runtime.threshold if threshold is None else threshold
    transform = build_inference_transform()
    postprocessor = build_postprocessor(effective_threshold, runtime.device)
    datapoint = create_multiclass_datapoint(image, class_names)
    datapoint = transform(datapoint)

    batch = collate_fn_api([datapoint], dict_key="classes")["classes"]
    batch = copy_data_to_device(batch, runtime.device, non_blocking=True)

    with torch.inference_mode():
        output = runtime.model(batch)
    processed_results = postprocessor.process_results(output, batch.find_metadatas)
    merged_results, instance_labels = merge_processed_results(processed_results, class_names)
    serialized_response = serialize_multiclass_results(
        image_path=resolved_image_path,
        merged_results=merged_results,
        instance_labels=instance_labels,
    )
    return {
        "serialized_response": serialized_response,
        "detections": sam3_serialized_to_detections(serialized_response),
        "input_image_size_wh": image.size,
    }


def run_sam3_single_prompt(
    image_arg: str,
    prompt: str,
    output_dir: str,
    runtime: Sam3Runtime,
) -> Path:
    processor = build_single_prompt_processor(runtime)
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


def build_multiclass_output_paths(
    output_dir: str | Path,
    image_arg: str,
    class_names: Sequence[str],
) -> tuple[Path, Path]:
    output_root = Path(output_dir) / image_arg.replace("/", "-")
    output_root.mkdir(parents=True, exist_ok=True)
    prompt_slug = "__".join(sanitize_filename(class_name) for class_name in class_names)
    return output_root / f"{prompt_slug}.json", output_root / f"{prompt_slug}.png"


def write_multiclass_outputs(
    serialized_response: Mapping[str, Any],
    output_dir: str | Path,
    image_arg: str,
    class_names: Sequence[str],
) -> tuple[Path, Path]:
    output_json_path, output_image_path = build_multiclass_output_paths(
        output_dir=output_dir,
        image_arg=image_arg,
        class_names=class_names,
    )
    with output_json_path.open("w", encoding="utf-8") as handle:
        json.dump(serialized_response, handle, indent=4)
    render_multiclass_visualization(serialized_response, output_image_path)
    return output_json_path, output_image_path


def get_color(index: int) -> tuple[float, float, float]:
    ensure_matplotlib_cache_dir()
    import matplotlib.pyplot as plt

    return plt.get_cmap("tab20")(index % 20)[:3]


def plot_mask(mask: Any, color: tuple[float, float, float], ax: Any, alpha: float = 0.4) -> None:
    mask_img = torch.as_tensor(mask).cpu().numpy().astype(float)
    overlay = torch.zeros((*mask_img.shape, 4), dtype=torch.float32).numpy()
    overlay[..., :3] = color
    overlay[..., 3] = mask_img * alpha
    ax.imshow(overlay)


def plot_bbox(
    img_height: int,
    img_width: int,
    box: Sequence[float],
    text: str,
    color: tuple[float, float, float],
    ax: Any,
) -> None:
    ensure_matplotlib_cache_dir()
    from matplotlib import patches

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


def render_multiclass_visualization(
    serialized_response: Mapping[str, Any],
    output_image_path: Path | str,
) -> Path:
    ensure_matplotlib_cache_dir()
    import matplotlib.pyplot as plt

    image = Image.open(serialized_response["original_image_path"]).convert("RGB")
    image_width, image_height = image.size
    fig, ax = plt.subplots(
        figsize=(max(8, image_width / 120), max(6, image_height / 120))
    )
    ax.imshow(image)

    for index, (box, mask_rle, score, label) in enumerate(
        zip(
            serialized_response["pred_boxes"],
            serialized_response["pred_masks"],
            serialized_response["pred_scores"],
            serialized_response["pred_labels"],
        )
    ):
        color = get_color(index)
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
    target_path = Path(output_image_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return target_path


def sam3_serialized_to_detections(
    serialized_response: Mapping[str, Any],
) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    for label, score, box in zip(
        serialized_response["pred_labels"],
        serialized_response["pred_scores"],
        serialized_response["pred_boxes"],
    ):
        x, y, w, h = [float(value) for value in box]
        xmax = x + w
        ymax = y + h
        detections.append(
            {
                "label": str(label),
                "confidence": float(score),
                "box_2d": {
                    "xmin": max(0.0, min(1000.0, x * 1000.0)),
                    "ymin": max(0.0, min(1000.0, y * 1000.0)),
                    "xmax": max(0.0, min(1000.0, xmax * 1000.0)),
                    "ymax": max(0.0, min(1000.0, ymax * 1000.0)),
                },
            }
        )
    return detections
