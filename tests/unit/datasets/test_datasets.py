from __future__ import annotations

import json
from pathlib import Path

import pytest

from reusevision.datasets import (
    ClassificationDataset,
    CocoDataset,
    normalize_classes_mode,
)


def test_coco_dataset_indexes_images_annotations_and_class_modes(
    evaluation_files,
) -> None:
    dataset = CocoDataset.from_path(evaluation_files.coco_json)

    assert dataset.num_images == 2
    assert dataset.num_annotations == 2
    assert dataset.all_classes == ["window", "facade panel", "roof tile"]
    assert dataset.get_image_record(image_id=1)["file_name"].endswith(
        evaluation_files.first_image_name
    )
    assert dataset.get_image_record(
        file_name=f"images/{evaluation_files.second_image_name}"
    )["id"] == 2
    assert dataset.gt_counts_for_image(1) == {"window": 1}
    assert dataset.classes_present_in_images([2, 1]) == ["window", "facade panel"]

    prompt, metric = dataset.select_classes_for_image(1, "present_only")
    assert prompt == metric == ["window"]
    prompt, metric = dataset.select_classes_for_image(1, "all")
    assert prompt == metric == dataset.all_classes
    prompt, metric = dataset.select_classes_for_image(
        1,
        "evaluated_images",
        evaluated_classes=["window", "facade panel"],
    )
    assert prompt == metric == ["window", "facade panel"]


def test_coco_dataset_resolves_and_loads_images(evaluation_files) -> None:
    dataset = CocoDataset.from_path(evaluation_files.coco_json)
    record = dataset.get_image_record(image_id=1)

    image_path = dataset.resolve_image_path(record)
    image, loaded_path = dataset.load_pil_image(record)

    assert image_path == loaded_path
    assert image_path.name == evaluation_files.first_image_name
    assert image.mode == "RGB"
    assert image.size == (20, 12)


def test_coco_dataset_resolves_file_name_basename_from_dataset_root(
    evaluation_files,
    tmp_path: Path,
) -> None:
    payload = json.loads(evaluation_files.coco_json.read_text(encoding="utf-8"))
    payload["images"][0]["file_name"] = "stale/export/path/example.png"
    coco_json = tmp_path / "coco.json"
    coco_json.write_text(json.dumps(payload), encoding="utf-8")
    expected = tmp_path / "example.png"
    expected.write_bytes(b"fixture")

    dataset = CocoDataset.from_path(coco_json)

    assert dataset.resolve_image_path(dataset.get_image_record(image_id=1)) == expected


def _write_coco_variant(
    evaluation_files,
    tmp_path: Path,
    mutate,
) -> Path:
    payload = json.loads(evaluation_files.coco_json.read_text(encoding="utf-8"))
    mutate(payload)
    target = tmp_path / "invalid-coco.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda payload: payload["images"].append(
                {
                    **payload["images"][0],
                    "file_name": "images/duplicate-id.png",
                }
            ),
            "Duplicate COCO image id",
        ),
        (
            lambda payload: payload["images"].append(
                {
                    **payload["images"][0],
                    "id": 99,
                }
            ),
            "Duplicate COCO image file_name",
        ),
        (
            lambda payload: payload["categories"].append(
                {**payload["categories"][0], "name": "duplicate id"}
            ),
            "Duplicate COCO category id",
        ),
        (
            lambda payload: payload["categories"].append(
                {**payload["categories"][0], "id": 99}
            ),
            "Duplicate COCO category name",
        ),
        (
            lambda payload: payload["annotations"].append(
                {**payload["annotations"][0], "id": 99, "image_id": 999}
            ),
            "unknown image_id",
        ),
        (
            lambda payload: payload["annotations"].append(
                {**payload["annotations"][0], "id": 99, "category_id": 999}
            ),
            "unknown category_id",
        ),
        (
            lambda payload: payload["annotations"][0].update(
                {"bbox": [0, 0, -1, 1]}
            ),
            "bbox dimensions must be non-negative",
        ),
        (
            lambda payload: payload["annotations"][0].update(
                {"bbox": [0, 0, "wide", 1]}
            ),
            "bbox must contain 4 numeric values",
        ),
    ],
    ids=(
        "duplicate-image-id",
        "duplicate-image-name",
        "duplicate-category-id",
        "duplicate-category-name",
        "dangling-image-reference",
        "dangling-category-reference",
        "negative-bbox-dimension",
        "non-numeric-bbox",
    ),
)
def test_coco_dataset_rejects_ambiguous_ids_names_and_dangling_references(
    evaluation_files,
    tmp_path: Path,
    mutate,
    message: str,
) -> None:
    invalid_path = _write_coco_variant(evaluation_files, tmp_path, mutate)

    with pytest.raises(ValueError, match=message):
        CocoDataset.from_path(invalid_path)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("present", "present_only"),
        ("all_classes", "all"),
        ("selected_images", "evaluated_images"),
    ],
)
def test_normalize_classes_mode_aliases(value: str, expected: str) -> None:
    assert normalize_classes_mode(value) == expected


def test_classification_dataset_maps_candidate_and_display_labels(
    evaluation_files,
) -> None:
    dataset = ClassificationDataset.from_paths(
        classes_json_path=evaluation_files.classes_json,
        images_json_path=evaluation_files.images_json,
        label_key="name",
        display_key="name",
    )

    assert dataset.num_images == 2
    assert dataset.num_classes == 3
    assert dataset.catalog.candidate_labels == [
        "Fenster",
        "Fassadenplatte",
        "Dachziegel",
    ]
    assert dataset.catalog.canonical_for_candidate("Fenster") == "window"
    assert dataset.catalog.display_for_canonical("facade panel") == "Fassadenplatte"
    record = dataset.get_image(evaluation_files.first_image_name)
    assert record.gt_class == "window"
    assert record.image_path.exists()
    assert dataset.iter_images(max_images=1) == [record]


def test_classification_dataset_rejects_unknown_ground_truth(
    evaluation_files,
    tmp_path: Path,
) -> None:
    images = json.loads(evaluation_files.images_json.read_text(encoding="utf-8"))
    images[0]["gt_class"] = "not-in-catalog"
    invalid_manifest = tmp_path / "invalid-images.json"
    invalid_manifest.write_text(json.dumps(images), encoding="utf-8")

    with pytest.raises(ValueError, match="not present in the class catalog"):
        ClassificationDataset.from_paths(
            classes_json_path=evaluation_files.classes_json,
            images_json_path=invalid_manifest,
            label_key="name_en",
            display_key="name",
        )
