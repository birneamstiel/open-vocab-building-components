#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
from typing import Any, List

import numpy as np
from openai import OpenAI
from PIL import Image, ImageDraw


# There seems to be an issue with the openrouter API not delivering segmentation masks for gemini
# while the native gemini API does. This file compares both backends while keeping every other
# parameter the same to find the source of this.

OPENROUTER_MODEL_NAME = "google/gemini-2.5-pro"
NATIVE_GEMINI_MODEL_NAME = "gemini-2.5-pro"
IMAGE_PATH = Path(
    ""
    "evaluation_dataset/UC2/dataset/"
    "JPEGImages/door_08.jpg"
)
OUTPUT_DIR = Path("test_outputs")
TARGET_CLASSES = [
    "door handle",
    "door frame",
    "door hinge",
    "door closer",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe Gemini mask outputs through OpenRouter or the native Gemini API.",
    )
    parser.add_argument(
        "--backend",
        choices=("openrouter", "gemini-native"),
        default="openrouter",
        help="Which API surface to test.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file. If omitted, the script tries .env.local and .env.",
    )
    parser.add_argument(
        "--openrouter-model",
        default=OPENROUTER_MODEL_NAME,
        help="OpenRouter model id to use when --backend openrouter.",
    )
    parser.add_argument(
        "--native-model",
        default=NATIVE_GEMINI_MODEL_NAME,
        help="Native Gemini model id to use when --backend gemini-native.",
    )
    return parser


def load_env_file_if_present(env_file: Path | None = None) -> None:
    candidates: list[Path] = []
    if env_file is not None:
        candidates.append(env_file)
    else:
        candidates.extend([Path(".env.local"), Path(".env")])

    for candidate in candidates:
        if not candidate.exists():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            os.environ.setdefault(key, value)


def pil_to_data_url(pil_image: Image.Image, image_format: str = "PNG") -> str:
    buffer = io.BytesIO()
    pil_image.save(buffer, format=image_format)
    mime_type = "image/png" if image_format.upper() == "PNG" else "image/jpeg"
    payload = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:{mime_type};base64,{payload}"


def extract_json_text(response_text: str) -> str:
    stripped = response_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_detection_list(response_text: str) -> List[dict[str, Any]]:
    payload = json.loads(extract_json_text(response_text))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list, got {type(payload).__name__}.")
    return payload


def decode_mask(mask_payload: str) -> Image.Image:
    normalized = mask_payload.strip()
    if normalized.startswith("data:"):
        normalized = normalized.split(",", 1)[1]
    mask_bytes = base64.b64decode(normalized)
    with Image.open(io.BytesIO(mask_bytes)) as mask_image:
        return mask_image.convert("L")


def render_detections(
    base_image: Image.Image,
    detections: List[dict[str, Any]],
    output_path: Path,
) -> None:
    width, height = base_image.size
    composited = base_image.convert("RGBA")
    overlay = Image.new("RGBA", base_image.size, (0, 0, 0, 0))
    overlay_pixels = np.array(overlay, dtype=np.uint8)
    draw = ImageDraw.Draw(composited)
    palette = [
        (230, 57, 70),
        (42, 157, 143),
        (233, 196, 106),
        (69, 123, 157),
        (244, 162, 97),
    ]

    for index, detection in enumerate(detections):
        color = palette[index % len(palette)]
        box = detection["box_2d"]
        if not isinstance(box, list) or len(box) != 4:
            print(f"Skipping detection with invalid box: {detection}")
            continue

        y0 = max(0, min(height, int(round(float(box[0]) / 1000.0 * height))))
        x0 = max(0, min(width, int(round(float(box[1]) / 1000.0 * width))))
        y1 = max(0, min(height, int(round(float(box[2]) / 1000.0 * height))))
        x1 = max(0, min(width, int(round(float(box[3]) / 1000.0 * width))))
        if x1 <= x0 or y1 <= y0:
            print(f"Skipping detection with empty box: {detection}")
            continue

        try:
            mask_image = decode_mask(str(detection["mask"]))
            mask_image = mask_image.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
            mask_array = np.asarray(mask_image, dtype=np.uint8) > 127
            if np.any(mask_array):
                overlay_pixels[y0:y1, x0:x1][mask_array] = np.array(
                    [color[0], color[1], color[2], 110],
                    dtype=np.uint8,
                )
            else:
                print(f"Mask thresholded to empty for {detection.get('label')}")
        except Exception as exc:
            print(f"Mask decode failed for {detection.get('label')}: {exc}")

        draw.rectangle([x0, y0, x1, y1], outline=color + (255,), width=3)
        label = f"{detection.get('label', 'unknown')} {float(detection.get('confidence', 0.0)):.2f}"
        draw.text((x0 + 2, max(0, y0 - 14)), label, fill=color + (255,))

    composited = Image.alpha_composite(composited, Image.fromarray(overlay_pixels, mode="RGBA"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composited.convert("RGB").save(output_path)


def build_prompt() -> str:
    return (
        "Detect only these object classes in the image: door handle, door hinge, door closer.\n"
        "Return a JSON list only, with one object per detection.\n"
        "Each object must contain:\n"
        '- "label": one of the allowed class names\n'
        '- "confidence": a number from 0 to 1\n'
        '- "box_2d": [y0, x0, y1, x1] with normalized coordinates from 0 to 1000\n'
        '- "mask": a base64-encoded PNG segmentation probability mask for the object inside the bounding box only\n'
        "Use tight boxes and segmentation masks that follow the visible object instance.\n"
        "The mask should be a probability map for the object inside the box only.\n"
        "If none of these classes are present, return an empty JSON list.\n"
        "Do not return markdown or any explanation."
    )


def query_openrouter(image: Image.Image, *, model_name: str, prompt: str) -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required in the selected env file or environment.")

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": os.environ.get("OPENROUTER_APP_URL", "http://localhost"),
            "X-Title": os.environ.get("OPENROUTER_APP_NAME", "openrouter-gemini-mask-test"),
        },
    )
    stream = client.chat.completions.create(
        model=model_name,
        temperature=0,
        stream=True,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": pil_to_data_url(image)}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        extra_body={
            "debug": {
                "echo_upstream_body": True,
            },
            "reasoning": {
                "effort": "low",
            },
            "provider": {
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        },
    )

    parts: list[str] = []
    saw_debug_payload = False
    for chunk in stream:
        chunk_dict = chunk.model_dump()

        debug_payload = chunk_dict.get("debug", {}).get("echo_upstream_body")
        if debug_payload is not None and not saw_debug_payload:
            saw_debug_payload = True
            print("=== OPENROUTER UPSTREAM BODY ===")
            print(json.dumps(debug_payload, indent=2))

        choices = chunk_dict.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            continue
        delta = first_choice.get("delta", {})
        text = delta.get("content")
        if not text:
            continue
        if isinstance(text, list):
            for item in text:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
        else:
            parts.append(str(text))

    content = "".join(parts).strip()
    if not content:
        raise ValueError("OpenRouter response did not contain text content.")
    return content


def query_native_gemini(image_path: Path, *, model_name: str, prompt: str) -> str:
    api_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY or GOOGLE_API_KEY is required in the selected env file or environment."
        )

    image = Image.open(image_path).convert("RGB")
    client = OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    request_kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": pil_to_data_url(image)}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }

    # Gemini's OpenAI compatibility layer accepts OpenAI-style reasoning_effort,
    # but "none" is not valid for Gemini 2.5 Pro or Gemini 3 models.
    lowered_model_name = model_name.strip().lower()
    if "2.5" in lowered_model_name and "pro" not in lowered_model_name:
        request_kwargs["reasoning_effort"] = "none"
    elif "3" in lowered_model_name:
        request_kwargs["reasoning_effort"] = "low"

    response = client.chat.completions.create(**request_kwargs)
    content = response.choices[0].message.content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        content = "".join(parts)
    if not isinstance(content, str):
        content = str(content)
    content = content.strip()
    if not content:
        raise ValueError("Native Gemini response did not contain text output.")
    return content


def main() -> None:
    args = build_parser().parse_args()
    load_env_file_if_present(args.env_file)
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image does not exist: {IMAGE_PATH}")

    image = Image.open(IMAGE_PATH).convert("RGB")
    prompt = build_prompt()
    backend_slug = args.backend.replace("-", "_")
    output_image_path = OUTPUT_DIR / f"door_08_{backend_slug}_overlay.png"
    output_json_path = OUTPUT_DIR / f"door_08_{backend_slug}_response.json"
    output_text_path = OUTPUT_DIR / f"door_08_{backend_slug}_response.txt"

    if args.backend == "openrouter":
        content = query_openrouter(
            image,
            model_name=args.openrouter_model,
            prompt=prompt,
        )
    else:
        content = query_native_gemini(
            IMAGE_PATH,
            model_name=args.native_model,
            prompt=prompt,
        )
        
    print(content)

    detections = parse_detection_list(content)
    filtered = [
        detection
        for detection in detections
        if str(detection.get("label")) in TARGET_CLASSES
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_text_path.write_text(content, encoding="utf-8")
    output_json_path.write_text(json.dumps(filtered, indent=2, ensure_ascii=False), encoding="utf-8")
    render_detections(image, filtered, output_image_path)

    print(f"Backend: {args.backend}")
    print(f"Saved raw response text to {output_text_path}")
    print(f"Saved filtered detections JSON to {output_json_path}")
    print(f"Saved overlay image to {output_image_path}")


if __name__ == "__main__":
    main()
