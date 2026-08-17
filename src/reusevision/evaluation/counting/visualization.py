"""Provider-independent visualization for detect-then-count predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from PIL import Image

from reusevision.domain import DetectionPrediction


def detections_from_predictions(
    predictions: Iterable[DetectionPrediction],
    *,
    classes: Optional[Sequence[str]] = None,
    conf_threshold: Optional[float] = None,
) -> Any:
    """Convert canonical detections into a Supervision ``Detections`` value."""

    import numpy as np
    import supervision as sv

    selected = [
        prediction
        for prediction in predictions
        if conf_threshold is None or prediction.confidence >= conf_threshold
    ]
    if not selected:
        empty_detections = sv.Detections.empty()
        empty_detections.data = {"class_name": np.empty(0, dtype=object)}
        return empty_detections

    labels = [prediction.label for prediction in selected]
    if classes:
        class_to_id = {class_name: index for index, class_name in enumerate(classes)}
        class_ids = np.array(
            [class_to_id.get(label, -1) for label in labels],
            dtype=int,
        )
    else:
        unique_labels = {
            class_name: index for index, class_name in enumerate(sorted(set(labels)))
        }
        class_ids = np.array(
            [unique_labels[label] for label in labels],
            dtype=int,
        )

    return sv.Detections(
        xyxy=np.asarray(
            [prediction.bbox_xyxy for prediction in selected],
            dtype=np.float32,
        ),
        confidence=np.asarray(
            [prediction.confidence for prediction in selected],
            dtype=np.float32,
        ),
        class_id=class_ids,
        data={"class_name": np.asarray(labels, dtype=object)},
    )


def render_and_save_visualization(
    image: Image.Image,
    predictions: Iterable[DetectionPrediction],
    out_path: Path | str,
    *,
    classes: Optional[Sequence[str]] = None,
    conf_threshold: Optional[float] = None,
    draw_labels: bool = False,
) -> Path:
    """Draw canonical boxes and optionally class/confidence labels."""

    import numpy as np
    import supervision as sv

    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    detections = detections_from_predictions(
        predictions,
        classes=classes,
        conf_threshold=conf_threshold,
    )

    line_thickness = sv.calculate_optimal_line_thickness(resolution_wh=image.size)
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=image.size)
    box_annotator = sv.BoxAnnotator(thickness=line_thickness)
    label_annotator = sv.LabelAnnotator(
        smart_position=True,
        text_color=sv.Color.BLACK,
        text_scale=text_scale,
        text_position=sv.Position.CENTER,
    )

    scene = box_annotator.annotate(
        scene=np.asarray(image).copy(),
        detections=detections,
    )
    if draw_labels and len(detections) > 0:
        labels = [
            f"{class_name} {confidence:.2f}"
            for class_name, confidence in zip(
                detections.data["class_name"].tolist(),
                detections.confidence.tolist(),
            )
        ]
        scene = label_annotator.annotate(
            scene=scene,
            detections=detections,
            labels=labels,
        )

    Image.fromarray(scene).save(target_path)
    return target_path


# Compatibility name for the previous helper.
render_and_save_viz = render_and_save_visualization
