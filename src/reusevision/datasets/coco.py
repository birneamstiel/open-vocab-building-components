"""COCO-like dataset access shared by detection and counting.

The class-selection modes intentionally preserve the benchmark's established
semantics. ``present_only`` uses the ground-truth labels of each image (and
falls back to all catalog labels for an empty image). ``evaluated_images``
uses the union of ground-truth labels in the complete selected image subset.
Both modes therefore use ground-truth information to choose inference prompts.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from PIL import Image

VALID_CLASSES_MODES = ("present_only", "all", "evaluated_images")


def normalize_classes_mode(classes_mode: str) -> str:
    """Normalize legacy aliases to one of the three public class modes."""

    normalized = classes_mode.strip().lower()
    if normalized in {"all", "all_classes", "full"}:
        return "all"
    if normalized in {
        "evaluated_images",
        "evaluated",
        "eval_images",
        "selected_images",
        "subset",
    }:
        return "evaluated_images"
    if normalized in {"present_only", "present", "gt_only"}:
        return "present_only"
    raise ValueError(
        f"Unsupported classes mode '{classes_mode}'. "
        f"Choose from: {', '.join(VALID_CLASSES_MODES)}."
    )


@dataclass
class CocoDataset:
    """A lightweight index over the COCO fields used by this project."""

    coco_json_path: Path
    dataset_root: Path
    coco: dict[str, Any]
    cat_id_to_name: dict[int, str]
    images_by_id: dict[int, dict[str, Any]]
    images_by_name: dict[str, dict[str, Any]]
    ann_by_image_id: dict[int, list[dict[str, Any]]]
    all_classes: list[str]

    @classmethod
    def from_path(cls, coco_json_path: Path | str) -> "CocoDataset":
        resolved_path = Path(coco_json_path).expanduser().resolve()
        with resolved_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        if not isinstance(payload, dict):
            raise ValueError("COCO JSON must contain a top-level object.")

        categories = payload.get("categories", [])
        images = payload.get("images", [])
        annotations = payload.get("annotations", [])
        if not isinstance(categories, list):
            raise ValueError("COCO 'categories' must be a list.")
        if not isinstance(images, list):
            raise ValueError("COCO 'images' must be a list.")
        if not isinstance(annotations, list):
            raise ValueError("COCO 'annotations' must be a list.")

        cat_id_to_name: dict[int, str] = {}
        category_names: set[str] = set()
        for category in categories:
            if not isinstance(category, Mapping):
                raise ValueError("Each COCO category must be an object.")
            try:
                category_id = int(category["id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Each COCO category must have an integer 'id'."
                ) from exc
            category_name = str(category.get("name", "")).strip()
            if not category_name:
                raise ValueError("Each COCO category must have a non-empty 'name'.")
            if category_id in cat_id_to_name:
                raise ValueError(f"Duplicate COCO category id: {category_id}")
            if category_name in category_names:
                raise ValueError(f"Duplicate COCO category name: {category_name}")
            cat_id_to_name[category_id] = category_name
            category_names.add(category_name)

        all_classes = [cat_id_to_name[key] for key in sorted(cat_id_to_name)]
        images_by_id: dict[int, dict[str, Any]] = {}
        images_by_name: dict[str, dict[str, Any]] = {}
        for image in images:
            if not isinstance(image, Mapping):
                raise ValueError("Each COCO image must be an object.")
            try:
                image_id = int(image["id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Each COCO image must have an integer 'id'.") from exc
            file_name = str(image.get("file_name", "")).strip()
            if not file_name:
                raise ValueError("Each COCO image must have a non-empty 'file_name'.")
            try:
                width = int(image["width"])
                height = int(image["height"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"COCO image {image_id} must have integer width and height."
                ) from exc
            if width <= 0 or height <= 0:
                raise ValueError(
                    f"COCO image {image_id} dimensions must be positive."
                )
            if image_id in images_by_id:
                raise ValueError(f"Duplicate COCO image id: {image_id}")
            if file_name in images_by_name:
                raise ValueError(f"Duplicate COCO image file_name: {file_name}")
            normalized_image = dict(image)
            normalized_image.update(
                {
                    "id": image_id,
                    "file_name": file_name,
                    "width": width,
                    "height": height,
                }
            )
            images_by_id[image_id] = normalized_image
            images_by_name[file_name] = normalized_image

        ann_by_image_id: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
        annotation_ids: set[int] = set()
        normalized_annotations: list[dict[str, Any]] = []
        for annotation in annotations:
            if not isinstance(annotation, Mapping):
                raise ValueError("Each COCO annotation must be an object.")
            try:
                annotation_id = int(annotation["id"])
                image_id = int(annotation["image_id"])
                category_id = int(annotation["category_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Each COCO annotation must have integer 'id', 'image_id', "
                    "and 'category_id' fields."
                ) from exc
            if annotation_id in annotation_ids:
                raise ValueError(f"Duplicate COCO annotation id: {annotation_id}")
            if image_id not in images_by_id:
                raise ValueError(
                    f"COCO annotation {annotation_id} references unknown "
                    f"image_id: {image_id}"
                )
            if category_id not in cat_id_to_name:
                raise ValueError(
                    "COCO annotation "
                    f"{annotation_id} references unknown category_id: {category_id}"
                )
            annotation_ids.add(annotation_id)
            normalized_annotation = dict(annotation)
            normalized_annotation.update(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                }
            )
            raw_bbox = annotation.get("bbox")
            if raw_bbox is not None:
                if (
                    isinstance(raw_bbox, (str, bytes))
                    or not isinstance(raw_bbox, Sequence)
                    or len(raw_bbox) != 4
                ):
                    raise ValueError(
                        f"COCO annotation {annotation_id} bbox must contain "
                        "4 numeric values."
                    )
                try:
                    bbox = [float(value) for value in raw_bbox]
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"COCO annotation {annotation_id} bbox must contain "
                        "4 numeric values."
                    ) from exc
                if not all(math.isfinite(value) for value in bbox):
                    raise ValueError(
                        f"COCO annotation {annotation_id} bbox values must be finite."
                    )
                if bbox[2] < 0 or bbox[3] < 0:
                    raise ValueError(
                        f"COCO annotation {annotation_id} bbox dimensions must be "
                        "non-negative."
                    )
                normalized_annotation["bbox"] = bbox
                normalized_annotation.setdefault("area", bbox[2] * bbox[3])
            normalized_annotation.setdefault("iscrowd", 0)
            ann_by_image_id[image_id].append(normalized_annotation)
            normalized_annotations.append(normalized_annotation)

        normalized_payload = dict(payload)
        normalized_payload["categories"] = [
            {
                **dict(category),
                "id": int(category["id"]),
                "name": str(category["name"]).strip(),
            }
            for category in categories
        ]
        normalized_payload["images"] = list(images_by_id.values())
        normalized_payload["annotations"] = normalized_annotations

        return cls(
            coco_json_path=resolved_path,
            dataset_root=resolved_path.parent,
            coco=normalized_payload,
            cat_id_to_name=cat_id_to_name,
            images_by_id=images_by_id,
            images_by_name=images_by_name,
            ann_by_image_id=dict(ann_by_image_id),
            all_classes=all_classes,
        )

    @property
    def num_images(self) -> int:
        return len(self.coco.get("images", []))

    @property
    def num_annotations(self) -> int:
        return len(self.coco.get("annotations", []))

    def get_image_record(
        self,
        image_id: Optional[int] = None,
        file_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return a selected record, defaulting to the first dataset image."""

        if file_name is not None:
            try:
                return self.images_by_name[file_name]
            except KeyError as exc:
                raise KeyError(f"Unknown image file name: {file_name}") from exc

        if image_id is not None:
            try:
                return self.images_by_id[int(image_id)]
            except KeyError as exc:
                raise KeyError(f"Unknown image id: {image_id}") from exc

        images = self.coco.get("images", [])
        if not images:
            raise ValueError("The dataset does not contain any images.")
        return images[0]

    def iter_images(self, max_images: Optional[int] = None) -> list[dict[str, Any]]:
        """Materialize records in their manifest order, optionally sliced."""

        images = list(self.coco.get("images", []))
        if max_images is not None:
            return images[:max_images]
        return images

    def resolve_image_path(self, image_record: Mapping[str, Any]) -> Path:
        """Resolve project-supported COCO path layouts in stable priority order."""

        candidates: list[Path] = []
        raw_path = image_record.get("path")
        file_name = image_record.get("file_name")

        if raw_path:
            path_candidate = Path(str(raw_path)).expanduser()
            if path_candidate.is_absolute():
                candidates.append(path_candidate)
            else:
                candidates.append((self.dataset_root / path_candidate).resolve())

        if file_name:
            candidates.append((self.dataset_root / str(file_name)).resolve())
            candidates.append(
                (self.dataset_root / Path(str(file_name)).name).resolve()
            )

        if raw_path:
            candidates.append((self.dataset_root / Path(str(raw_path)).name).resolve())

        if file_name:
            candidates.append((self.dataset_root / "images" / str(file_name)).resolve())

        seen: set[Path] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.exists():
                return candidate

        tried = "\n".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(f"Could not resolve image path. Tried:\n{tried}")

    def load_pil_image(
        self,
        image_record: Mapping[str, Any],
    ) -> tuple[Image.Image, Path]:
        image_path = self.resolve_image_path(image_record)
        with Image.open(image_path) as image:
            return image.convert("RGB"), image_path

    def classes_present_in_image(self, image_id: int) -> list[str]:
        present_cat_ids = sorted(
            {
                int(annotation["category_id"])
                for annotation in self.ann_by_image_id.get(int(image_id), [])
            }
        )
        return [
            self.cat_id_to_name[cat_id]
            for cat_id in present_cat_ids
            if cat_id in self.cat_id_to_name
        ]

    def classes_present_in_images(self, image_ids: Sequence[int]) -> list[str]:
        selected_image_ids = {int(image_id) for image_id in image_ids}
        present_cat_ids = sorted(
            {
                int(annotation["category_id"])
                for image_id in selected_image_ids
                for annotation in self.ann_by_image_id.get(image_id, [])
            }
        )
        return [
            self.cat_id_to_name[cat_id]
            for cat_id in present_cat_ids
            if cat_id in self.cat_id_to_name
        ]

    def gt_counts_for_image(self, image_id: int) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for annotation in self.ann_by_image_id.get(int(image_id), []):
            category_name = self.cat_id_to_name.get(
                int(annotation["category_id"]),
                f"unknown_{annotation['category_id']}",
            )
            counts[category_name] += 1
        return dict(counts)

    def select_classes_for_image(
        self,
        image_id: int,
        classes_mode: str,
        *,
        evaluated_classes: Optional[Sequence[str]] = None,
    ) -> tuple[list[str], list[str]]:
        """Return ``(prompt classes, metric classes)`` for one selected image."""

        normalized_mode = normalize_classes_mode(classes_mode)
        if normalized_mode == "all":
            return list(self.all_classes), list(self.all_classes)
        if normalized_mode == "evaluated_images":
            if evaluated_classes is None:
                resolved_classes = self.classes_present_in_images([image_id])
            else:
                resolved_classes = [str(class_name) for class_name in evaluated_classes]
            return resolved_classes, resolved_classes

        prompt_classes = self.classes_present_in_image(image_id)
        if not prompt_classes:
            prompt_classes = list(self.all_classes)
        return prompt_classes, prompt_classes
