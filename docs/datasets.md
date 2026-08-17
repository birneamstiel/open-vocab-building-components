# Dataset formats

The evaluation package currently reads two input formats. Datasets and images
remain external to the repository and are selected through CLI paths.

## Detection and counting: COCO

Detection and counting accept `--coco-json`. The JSON uses the usual COCO
top-level collections:

```json
{
  "images": [
    {"id": 1, "file_name": "images/example.jpg", "width": 1920, "height": 1080}
  ],
  "categories": [
    {"id": 1, "name": "window"}
  ],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 100, 80]}
  ]
}
```

Image paths are resolved relative to the annotation file's directory. The
loader accepts a record-level `path`, the complete `file_name`, its basename,
and an `images/<file_name>` fallback for compatibility with existing datasets.

Class prompting modes are scientifically meaningful:

- `present_only`: prompt with ground-truth classes present in each image.
- `evaluated_images`: prompt every selected image with the union of ground-truth
  classes present in the selected subset.
- `all`: prompt with every category declared in the dataset.

The first two modes use ground-truth information and must be reported with a
run; they should not be interpreted as unconstrained deployment performance.

## Classification manifests

Classification accepts `--classes-json` and `--images-json`.

A class catalog is a list of strings or objects. The established object format
is:

```json
[
  {"name": "Fenster", "name_en": "window"},
  {"name": "Dachziegel", "name_en": "roof tile"}
]
```

`--label-key` selects the candidate label sent to the provider and
`--display-key` selects the human-readable output label.

The image manifest is a list such as:

```json
[
  {
    "image_name": "example.jpg",
    "image_path": "images/example.jpg",
    "gt_class": "window",
    "gt_class_de": "Fenster"
  }
]
```

Relative image paths are resolved from the image manifest's directory. Ground
truth labels must resolve to a canonical class in the catalog.

## Dataset creation

The repository does not yet define a single raw-audit input format. Add
converters under `scripts/datasets/` only when a conversion workflow has a
documented source schema, deterministic output, and fixture-backed tests. Do not
commit private datasets, site imagery, or generated COCO exports.

