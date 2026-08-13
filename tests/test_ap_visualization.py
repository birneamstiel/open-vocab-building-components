from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from openrouter_ap_utils import (
    decode_prediction_mask,
    openrouter_response_to_coco_predictions,
    render_and_save_ap_viz,
    segmentation_to_coco_rle,
)
from tests.conftest import assert_matches_expected_json


def test_normalized_bbox_and_polygon_mask_are_parsed_and_rendered(tmp_path: Path) -> None:
    source_image = Image.new("RGB", (20, 12), "white")
    response_json = {
        "detections": [
            {
                "label": "window",
                "confidence": 0.9,
                "box_2d": {"xmin": 250, "ymin": 250, "xmax": 750, "ymax": 750},
                "segmentation": {
                    "polygons": [[250, 250, 750, 250, 750, 750, 250, 750]]
                },
            }
        ]
    }

    predictions, parse_issues = openrouter_response_to_coco_predictions(
        response_json=response_json,
        image_id=7,
        image_size_wh=source_image.size,
        cat_name_to_id={"window": 4},
        include_segmentation=True,
    )
    output_path, visualization_issues = render_and_save_ap_viz(
        pil_image=source_image,
        predictions=predictions,
        category_id_to_name={4: "window"},
        out_path=tmp_path / "visualizations" / "bbox-and-mask.png",
        draw_labels=False,
    )

    decoded_mask = decode_prediction_mask(predictions[0])
    assert decoded_mask is not None
    with Image.open(output_path) as rendered:
        actual = {
            "parsed_prediction": {
                "image_id": predictions[0]["image_id"],
                "category_id": predictions[0]["category_id"],
                "score": predictions[0]["score"],
                "bbox": predictions[0]["bbox"],
                "segmentation_size": predictions[0]["segmentation"]["size"],
            },
            "parse_issues": parse_issues,
            "decoded_mask": {
                "shape": list(decoded_mask.shape),
                "foreground_pixels": int(np.count_nonzero(decoded_mask)),
                "center_is_foreground": bool(decoded_mask[6, 10]),
                "corner_is_foreground": bool(decoded_mask[0, 0]),
            },
            "visualization_issues": visualization_issues,
            "rendered_image": {
                "size": list(rendered.size),
                "outside_pixel": list(rendered.getpixel((0, 0))),
                "bbox_outline_pixel": list(rendered.getpixel((5, 3))),
                "mask_interior_pixel": list(rendered.getpixel((10, 6))),
            },
        }

    assert_matches_expected_json(
        actual,
        "ap_visualization/normalized_bbox_and_polygon_mask.json",
    )


def test_render_reports_mask_with_wrong_image_size_but_still_draws_bbox(tmp_path: Path) -> None:
    source_image = Image.new("RGB", (20, 12), "white")
    wrong_sized_segmentation = segmentation_to_coco_rle(
        [[1, 1, 9, 1, 9, 5, 1, 5]],
        image_height=6,
        image_width=10,
    )
    prediction = {
        "image_id": 3,
        "category_id": 2,
        "score": 0.75,
        "bbox": [2.0, 2.0, 14.0, 8.0],
        "segmentation": wrong_sized_segmentation,
    }

    output_path, visualization_issues = render_and_save_ap_viz(
        pil_image=source_image,
        predictions=[prediction],
        category_id_to_name={2: "facade panel"},
        out_path=tmp_path / "visualizations" / "invalid-mask.png",
        draw_labels=False,
    )

    with Image.open(output_path) as rendered:
        actual = {
            "visualization_issues": visualization_issues,
            "rendered_image": {
                "size": list(rendered.size),
                "outside_pixel": list(rendered.getpixel((0, 0))),
                "bbox_outline_pixel": list(rendered.getpixel((2, 2))),
                "bbox_interior_pixel": list(rendered.getpixel((9, 6))),
            },
        }

    assert_matches_expected_json(
        actual,
        "ap_visualization/invalid_mask_size.json",
    )
