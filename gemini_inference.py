from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Sequence

from google import genai
from google.genai import types
from PIL import Image

from openrouter_counting_utils import (
    DEFAULT_REASONING_EFFORT,
    extract_json_text,
    normalize_reasoning_effort,
    resize_preserving_aspect,
)

DEFAULT_GEMINI_LONG_EDGE = 1000
DEFAULT_GEMINI_TEMPERATURE = 0.0


def normalize_gemini_model_name(model_name: str) -> str:
    normalized = model_name.strip()
    if not normalized:
        raise ValueError("Gemini model name must not be empty.")
    if "/" in normalized:
        return normalized.rsplit("/", 1)[-1]
    if normalized.lower() == "gemini":
        return "gemini-2.5-pro"
    return normalized


def _lowered_gemini_model_name(model_name: str) -> str:
    return normalize_gemini_model_name(model_name).lower()


def is_gemini_3_model(model_name: str) -> bool:
    lowered_model_name = _lowered_gemini_model_name(model_name)
    return "gemini-3" in lowered_model_name


def is_gemini_25_model(model_name: str) -> bool:
    lowered_model_name = _lowered_gemini_model_name(model_name)
    return "2.5" in lowered_model_name


def is_gemini_25_flash_model(model_name: str) -> bool:
    lowered_model_name = _lowered_gemini_model_name(model_name)
    return (
        "2.5" in lowered_model_name
        and "flash" in lowered_model_name
        and "lite" not in lowered_model_name
    )


def is_gemini_3_pro_model(model_name: str) -> bool:
    lowered_model_name = _lowered_gemini_model_name(model_name)
    return "gemini-3" in lowered_model_name and "pro" in lowered_model_name


def resolve_gemini_reasoning_effort(
    model_name: str,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
) -> Optional[str]:
    normalized = normalize_reasoning_effort(reasoning_effort)
    if is_gemini_3_model(model_name):
        if normalized in {"xhigh", "high"}:
            return "high"
        if normalized == "medium":
            return "medium"
        if normalized == "low":
            return "low"
        if normalized in {"minimal", "none"}:
            if is_gemini_3_pro_model(model_name):
                return "low"
            return "minimal"
        return normalized

    if normalized in {"xhigh", "high"}:
        return "high"
    if normalized == "medium":
        return "medium"
    if normalized in {"low", "minimal"}:
        return "low"
    if normalized == "none":
        if is_gemini_25_flash_model(model_name):
            return "none"
        return "low"
    return normalized


def create_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def build_gemini_detection_prompt(
    classes: Sequence[str],
    *,
    include_segmentation: bool,
) -> str:
    class_list = ", ".join(classes)
    
    prompt = """
        Give the segmentation masks for following object classes only: {}.
        Output a JSON list of segmentation masks where each entry contains the 2D
        bounding box in the key "box_2d", the segmentation mask in key "mask", confidence between 0 and 1 and
        the original class label in the key "label". Only use the exactly the original labels. 
        """.format(class_list)

    
    # prompt = (
    #     f"Give the detection results for the following allowed classes only: {class_list}.\n"
    #     "Output JSON only.\n"
    #     "Return either a JSON list of detection objects or an object with a \"detections\" list.\n"
    #     "Each detection must include:\n"
    #     "- \"label\": exact class name from the allowed class list\n"
    #     "- \"confidence\": number from 0 to 1\n"
    #     "- \"box_2d\": either [ymin, xmin, ymax, xmax] or an object with xmin, ymin, xmax, ymax in normalized 0-1000 coordinates\n"
    # )
    # if include_segmentation:
    #     prompt += (
    #         "- \"mask\": base64-encoded PNG mask for the object inside the box only\n"
    #     )
    # prompt += "Do not return markdown or explanations.\n"
    return prompt


def normalize_gemini_box(box: Any) -> Dict[str, float]:
    if isinstance(box, Mapping):
        return {
            "xmin": float(box["xmin"]),
            "ymin": float(box["ymin"]),
            "xmax": float(box["xmax"]),
            "ymax": float(box["ymax"]),
        }

    if isinstance(box, Sequence) and not isinstance(box, (str, bytes, bytearray)):
        values = list(box)
        if len(values) != 4:
            raise ValueError("Gemini box_2d list must contain exactly 4 values.")
        ymin, xmin, ymax, xmax = [float(value) for value in values]
        return {
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
        }

    raise ValueError("Gemini box_2d must be an object or a 4-item list.")


def normalize_gemini_detection(detection: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = dict(detection)
    if "box_2d" in normalized:
        normalized["box_2d"] = normalize_gemini_box(normalized["box_2d"])
    return normalized


def parse_gemini_detection_response(response_text: str) -> Dict[str, Any]:
    parsed = json.loads(extract_json_text(response_text))
    if isinstance(parsed, list):
        detections = parsed
        parsed = {"detections": detections}
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object response, got {type(parsed).__name__}.")
    detections = parsed.get("detections")
    if not isinstance(detections, list):
        raise ValueError("Gemini response is missing a 'detections' list.")
    normalized_detections: List[Mapping[str, Any]] = []
    for detection in detections:
        if not isinstance(detection, Mapping):
            raise ValueError("Each Gemini detection must be an object.")
        normalized_detections.append(normalize_gemini_detection(detection))
    return {
        **parsed,
        "detections": list(normalized_detections),
    }


def resolve_gemini_thinking_budget(
    model_name: str,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
) -> Optional[int]:
    effective_reasoning_effort = resolve_gemini_reasoning_effort(
        model_name,
        reasoning_effort,
    )
    if not is_gemini_25_model(model_name):
        return None

    if effective_reasoning_effort == "none":
        return 0
    if effective_reasoning_effort == "low":
        if "pro" in _lowered_gemini_model_name(model_name):
            return 128
        if "lite" in _lowered_gemini_model_name(model_name):
            return 512
        return 1024
    if effective_reasoning_effort == "medium":
        if "pro" in _lowered_gemini_model_name(model_name):
            return 4096
        if "lite" in _lowered_gemini_model_name(model_name):
            return 2048
        return 4096
    if effective_reasoning_effort == "high":
        if "pro" in _lowered_gemini_model_name(model_name):
            return 16384
        return 8192
    return None


def resolve_gemini_thinking_level(
    model_name: str,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
) -> Optional[str]:
    if not is_gemini_3_model(model_name):
        return None
    effective_reasoning_effort = resolve_gemini_reasoning_effort(
        model_name,
        reasoning_effort,
    )
    if effective_reasoning_effort in {"minimal", "low", "medium", "high"}:
        return effective_reasoning_effort
    return None


def build_gemini_generation_config(
    *,
    model_name: str,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
) -> types.GenerateContentConfig:
    config_kwargs: Dict[str, Any] = {
        "temperature": DEFAULT_GEMINI_TEMPERATURE,
    }
    thinking_level = resolve_gemini_thinking_level(
        model_name,
        reasoning_effort,
    )
    thinking_budget = resolve_gemini_thinking_budget(
        model_name,
        reasoning_effort,
    )
    if thinking_level is not None:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=thinking_level
        )
    elif thinking_budget is not None:
        config_kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_budget=thinking_budget
        )
    return types.GenerateContentConfig(**config_kwargs)


def run_gemini_inference_on_image(
    *,
    pil_image: Image.Image,
    classes: Sequence[str],
    model_name: str,
    include_segmentation: bool,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    client: Optional[genai.Client] = None,
) -> Dict[str, Any]:
    resolved_model_name = normalize_gemini_model_name(model_name)
    resized_image = resize_preserving_aspect(pil_image, DEFAULT_GEMINI_LONG_EDGE)
    prompt = build_gemini_detection_prompt(
        classes,
        include_segmentation=include_segmentation,
    )
    effective_reasoning_effort = resolve_gemini_reasoning_effort(
        resolved_model_name,
        reasoning_effort,
    )

    if client is None:
        raise RuntimeError("Gemini inference requested without an initialized Gemini client.")
    response = client.models.generate_content(
        model=resolved_model_name,
        contents=[prompt, resized_image],
        config=build_gemini_generation_config(
            model_name=resolved_model_name,
            reasoning_effort=reasoning_effort,
        ),
    )
    content = (response.text or "").strip()
    if not content:
        raise ValueError("Native Gemini response did not contain text output.")
    response_json = parse_gemini_detection_response(content)
    return {
        "response_text": content,
        "response_json": response_json,
        "detections": response_json["detections"],
        "input_image_size_wh": resized_image.size,
        "effective_reasoning_effort": effective_reasoning_effort,
    }
