"""Lazy SAM3 runtime and native multiclass inference.

Only the runtime adapter lives here; the upstream SAM3 source remains an
external dependency and is never copied into the first-party package.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from PIL import Image


@dataclass
class Sam3Runtime:
    model: Any
    device: Any
    checkpoint_path: Optional[str]
    threshold: float


def load_sam3_runtime(
    checkpoint_path: Optional[str | Path] = None,
    threshold: float = 0.5,
    device: Optional[str] = None,
) -> Sam3Runtime:
    try:
        import torch
        from sam3.model_builder import build_sam3_image_model
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing SAM3 runtime dependencies. Install the pinned SAM3 backend and Torch."
        ) from exc

    resolved_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    resolved_checkpoint = (
        str(Path(checkpoint_path).expanduser().resolve())
        if checkpoint_path is not None
        else None
    )
    model = build_sam3_image_model(
        checkpoint_path=resolved_checkpoint,
        device=str(resolved_device),
    )
    return Sam3Runtime(
        model=model,
        device=resolved_device,
        checkpoint_path=resolved_checkpoint,
        threshold=float(threshold),
    )


def _build_inference_transform() -> Any:
    from sam3.train.transforms.basic_for_api import (
        ComposeAPI,
        NormalizeAPI,
        RandomResizeAPI,
        ToTensorAPI,
    )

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


def _build_postprocessor(threshold: float, device: Any) -> Any:
    from sam3.eval.postprocessors import PostProcessImage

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


def _create_multiclass_datapoint(image: Image.Image, class_names: Sequence[str]) -> Any:
    from sam3.train.data.sam3_image_dataset import (
        Datapoint,
        FindQueryLoaded,
        Image as Sam3Image,
        InferenceMetadata as Sam3InferenceMetadata,
    )

    height, width = image.height, image.width
    queries = [
        FindQueryLoaded(
            query_text=class_name,
            image_id=0,
            object_ids_output=[],
            is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=Sam3InferenceMetadata(
                coco_image_id=query_id,
                original_image_id=query_id,
                original_category_id=1,
                original_size=(height, width),
                object_id=0,
                frame_index=0,
            ),
        )
        for query_id, class_name in enumerate(class_names, start=1)
    ]
    return Datapoint(
        find_queries=queries,
        images=[Sam3Image(data=image, objects=[], size=(height, width))],
    )


def _merge_processed_results(
    processed_results: Mapping[int, Mapping[str, Any]],
    class_names: Sequence[str],
) -> tuple[Optional[dict[str, Any]], list[str]]:
    import torch

    merged: dict[str, list[Any]] = {"scores": [], "boxes": [], "masks": []}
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


def _sort_serialized_predictions(serialized: dict[str, Any]) -> dict[str, Any]:
    scores = serialized["pred_scores"]
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    for key in ("pred_scores", "pred_boxes", "pred_masks", "pred_labels"):
        serialized[key] = [serialized[key][index] for index in order]
    return serialized


def _serialize_multiclass_results(
    image_size_wh: tuple[int, int],
    merged_results: Optional[Mapping[str, Any]],
    instance_labels: Sequence[str],
) -> dict[str, Any]:
    from sam3.agent.helpers.mask_overlap_removal import remove_overlapping_masks
    from sam3.model.box_ops import box_xyxy_to_xywh
    from sam3.train.masks_ops import rle_encode

    width, height = image_size_wh
    if merged_results is None:
        return {
            "orig_img_h": height,
            "orig_img_w": width,
            "pred_boxes": [],
            "pred_masks": [],
            "pred_scores": [],
            "pred_labels": [],
        }

    boxes_xywh = box_xyxy_to_xywh(merged_results["boxes"].detach().cpu().clone())
    boxes_xywh[:, 0] /= width
    boxes_xywh[:, 1] /= height
    boxes_xywh[:, 2] /= width
    boxes_xywh[:, 3] /= height
    encoded_masks = rle_encode(merged_results["masks"].detach().cpu().squeeze(1))
    serialized = _sort_serialized_predictions(
        {
            "orig_img_h": height,
            "orig_img_w": width,
            "pred_boxes": boxes_xywh.tolist(),
            "pred_masks": [mask["counts"] for mask in encoded_masks],
            "pred_scores": merged_results["scores"].detach().cpu().tolist(),
            "pred_labels": list(instance_labels),
        }
    )
    serialized = remove_overlapping_masks(serialized)
    if "kept_indices" in serialized:
        serialized["pred_labels"] = [
            serialized["pred_labels"][index]
            for index in serialized["kept_indices"]
        ]
    return serialized


def run_sam3_multiclass_inference(
    image: Image.Image,
    class_names: Sequence[str],
    runtime: Sam3Runtime,
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    try:
        import torch
        from sam3.model.utils.misc import copy_data_to_device
        from sam3.train.data.collator import collate_fn_api
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing SAM3 runtime dependencies. Install the pinned SAM3 backend and Torch."
        ) from exc

    rgb_image = image.convert("RGB")
    effective_threshold = runtime.threshold if threshold is None else float(threshold)
    datapoint = _build_inference_transform()(
        _create_multiclass_datapoint(rgb_image, class_names)
    )
    batch = collate_fn_api([datapoint], dict_key="classes")["classes"]
    batch = copy_data_to_device(batch, runtime.device, non_blocking=True)
    with torch.inference_mode():
        output = runtime.model(batch)
    processed = _build_postprocessor(
        effective_threshold, runtime.device
    ).process_results(output, batch.find_metadatas)
    merged, instance_labels = _merge_processed_results(processed, class_names)
    return _serialize_multiclass_results(rgb_image.size, merged, instance_labels)
