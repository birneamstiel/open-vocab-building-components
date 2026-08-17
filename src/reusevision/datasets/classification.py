"""Class catalog and image-manifest types for classification evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional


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
        seen_candidates: set[str] = set()
        seen_canonical: set[str] = set()

        for entry in payload:
            if isinstance(entry, str):
                candidate_label = entry.strip()
                canonical_label = entry.strip()
                display_label = entry.strip()
                german_label = entry.strip()
            elif isinstance(entry, Mapping):
                candidate_label = str(entry.get(label_key, "")).strip()
                canonical_label = str(entry.get("name_en", "")).strip()
                display_label = (
                    str(entry.get(display_key, "")).strip() or canonical_label
                )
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
            if image_name in images_by_name:
                raise ValueError(f"Duplicate image_name in images JSON: {image_name}")

            raw_path = Path(image_path_raw).expanduser()
            resolved_image_path = (
                raw_path.resolve()
                if raw_path.is_absolute()
                else (images_root / raw_path).resolve()
            )
            record = ClassificationImageRecord(
                image_name=image_name,
                image_path=resolved_image_path,
                image_path_raw=image_path_raw,
                gt_class=gt_class,
                gt_class_de=gt_class_de or catalog.german_for_canonical(gt_class),
            )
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

    def iter_images(
        self,
        max_images: Optional[int] = None,
    ) -> list[ClassificationImageRecord]:
        if max_images is None:
            return list(self.images)
        return list(self.images[:max_images])
