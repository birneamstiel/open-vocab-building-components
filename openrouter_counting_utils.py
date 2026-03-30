from __future__ import annotations

import base64
import io
import json
import math
import os
from typing import TYPE_CHECKING
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd
import wandb
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

if TYPE_CHECKING:
    from sam3_inference import Sam3Runtime
    from yoloe_inference import YoloeRuntime

SYNCED_DATASET_ROOT = Path(
    ""
    "evaluation_dataset/UC3/"
    "labelme-test/dataset_coco"
)
SYNCED_DATASET_JSON_HINT = SYNCED_DATASET_ROOT / "annotations.json"
VALID_CLASSES_MODES = ("present_only", "all", "evaluated_images")
VALID_PROVIDERS = ("openrouter", "gemini", "sam3", "yoloe")
VALID_COUNTING_MODES = ("detect_then_count", "direct_count")
VALID_REASONING_EFFORTS = ("xhigh", "high", "medium", "low", "minimal", "none")
DEFAULT_COUNTING_MODE = "detect_then_count"
DEFAULT_REASONING_EFFORT = "low"
WANDB_REQUIRED_ENV_VARS = ("WANDB_API_KEY",)


@dataclass(frozen=True)
class ModelConfig:
    family: str
    openrouter_model: str
    resize_long_edge: Optional[int] = 1024
    temperature: float = 0.1


@dataclass
class CocoDataset:
    coco_json_path: Path
    dataset_root: Path
    coco: Dict[str, Any]
    cat_id_to_name: Dict[int, str]
    images_by_id: Dict[int, Dict[str, Any]]
    images_by_name: Dict[str, Dict[str, Any]]
    ann_by_image_id: Dict[int, List[Dict[str, Any]]]
    all_classes: List[str]

    @classmethod
    def from_path(cls, coco_json_path: Union[Path, str]) -> "CocoDataset":
        resolved_path = Path(coco_json_path).expanduser().resolve()
        with resolved_path.open("r", encoding="utf-8") as handle:
            coco = json.load(handle)

        cat_id_to_name = {
            int(category["id"]): str(category["name"])
            for category in coco.get("categories", [])
        }
        all_classes = [cat_id_to_name[key] for key in sorted(cat_id_to_name)]

        images_by_id = {
            int(image["id"]): image
            for image in coco.get("images", [])
        }
        images_by_name = {
            str(image["file_name"]): image
            for image in coco.get("images", [])
            if image.get("file_name")
        }

        ann_by_image_id: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for annotation in coco.get("annotations", []):
            ann_by_image_id[int(annotation["image_id"])].append(annotation)

        return cls(
            coco_json_path=resolved_path,
            dataset_root=resolved_path.parent,
            coco=coco,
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
    ) -> Dict[str, Any]:
        if file_name is not None:
            try:
                return self.images_by_name[file_name]
            except KeyError as exc:
                raise KeyError(f"Unknown image file name: {file_name}") from exc

        if image_id is not None:
            try:
                return self.images_by_id[image_id]
            except KeyError as exc:
                raise KeyError(f"Unknown image id: {image_id}") from exc

        if not self.coco.get("images"):
            raise ValueError("The dataset does not contain any images.")

        return self.coco["images"][0]

    def iter_images(self, max_images: Optional[int] = None) -> List[Dict[str, Any]]:
        images = list(self.coco.get("images", []))
        if max_images is not None:
            return images[:max_images]
        return images

    def resolve_image_path(self, image_record: Mapping[str, Any]) -> Path:
        candidates: List[Path] = []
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

        if raw_path:
            candidates.append((self.dataset_root / Path(str(raw_path)).name).resolve())

        if file_name:
            candidates.append((self.dataset_root / "images" / str(file_name)).resolve())

        seen = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.exists():
                return candidate

        tried = "\n".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(f"Could not resolve image path. Tried:\n{tried}")

    def load_pil_image(self, image_record: Mapping[str, Any]) -> Tuple[Image.Image, Path]:
        image_path = self.resolve_image_path(image_record)
        return Image.open(image_path).convert("RGB"), image_path

    def classes_present_in_image(self, image_id: int) -> List[str]:
        present_cat_ids = sorted(
            {int(annotation["category_id"]) for annotation in self.ann_by_image_id.get(image_id, [])}
        )
        return [self.cat_id_to_name[cat_id] for cat_id in present_cat_ids if cat_id in self.cat_id_to_name]

    def classes_present_in_images(self, image_ids: Sequence[int]) -> List[str]:
        selected_image_ids = {int(image_id) for image_id in image_ids}
        present_cat_ids = sorted(
            {
                int(annotation["category_id"])
                for image_id in selected_image_ids
                for annotation in self.ann_by_image_id.get(image_id, [])
            }
        )
        return [self.cat_id_to_name[cat_id] for cat_id in present_cat_ids if cat_id in self.cat_id_to_name]

    def gt_counts_for_image(self, image_id: int) -> Dict[str, int]:
        counts: Counter[str] = Counter()
        for annotation in self.ann_by_image_id.get(image_id, []):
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
    ) -> Tuple[List[str], List[str]]:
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


@dataclass(frozen=True)
class EnvLoadResult:
    path: Path
    loaded_keys: frozenset[str]


def normalize_classes_mode(classes_mode: str) -> str:
    normalized = classes_mode.strip().lower()
    if normalized in {"all", "all_classes", "full"}:
        return "all"
    if normalized in {"evaluated_images", "evaluated", "eval_images", "selected_images", "subset"}:
        return "evaluated_images"
    if normalized in {"present_only", "present", "gt_only"}:
        return "present_only"
    raise ValueError(
        f"Unsupported classes mode '{classes_mode}'. Choose from: {', '.join(VALID_CLASSES_MODES)}."
    )


def normalize_provider(provider: str) -> str:
    normalized = provider.strip().lower()
    aliases = {
        "or": "openrouter",
        "open-router": "openrouter",
        "local": "sam3",
        "sam": "sam3",
        "yolo-e": "yoloe",
    }
    resolved = aliases.get(normalized, normalized)
    if resolved in VALID_PROVIDERS:
        return resolved
    raise ValueError(
        f"Unsupported provider '{provider}'. Choose from: {', '.join(VALID_PROVIDERS)}."
    )


def normalize_counting_mode(counting_mode: Optional[str] = None) -> str:
    if counting_mode is None:
        return DEFAULT_COUNTING_MODE
    normalized = counting_mode.strip().lower()
    aliases = {
        "detect": "detect_then_count",
        "detection": "detect_then_count",
        "boxes": "detect_then_count",
        "direct": "direct_count",
        "count": "direct_count",
        "counts": "direct_count",
    }
    resolved = aliases.get(normalized, normalized)
    if resolved in VALID_COUNTING_MODES:
        return resolved
    raise ValueError(
        "Unsupported counting mode "
        f"'{counting_mode}'. Choose from: {', '.join(VALID_COUNTING_MODES)}."
    )


def validate_counting_mode_support(
    *,
    normalized_provider: str,
    counting_mode: Optional[str] = None,
) -> None:
    resolved_provider = normalize_provider(normalized_provider)
    resolved_mode = normalize_counting_mode(counting_mode)
    if resolved_mode == "direct_count" and resolved_provider != "openrouter":
        raise ValueError(
            "Counting mode 'direct_count' is currently supported only for provider "
            f"'openrouter', not '{resolved_provider}'."
        )


def counting_mode_supports_spatial_output(counting_mode: Optional[str] = None) -> bool:
    return normalize_counting_mode(counting_mode) == "detect_then_count"


def normalize_reasoning_effort(reasoning_effort: Optional[str] = None) -> str:
    if reasoning_effort is None:
        return DEFAULT_REASONING_EFFORT
    normalized = reasoning_effort.strip().lower()
    if normalized in VALID_REASONING_EFFORTS:
        return normalized
    raise ValueError(
        "Unsupported reasoning effort "
        f"'{reasoning_effort}'. Choose from: {', '.join(VALID_REASONING_EFFORTS)}."
    )


def resolve_effective_reasoning_effort(
    normalized_provider: str,
    reasoning_effort: Optional[str] = None,
) -> Optional[str]:
    normalized_effort = normalize_reasoning_effort(reasoning_effort)
    if normalized_provider != "openrouter":
        return None
    return normalized_effort


def load_env_file(env_path: Optional[Union[Path, str]] = None) -> Optional[EnvLoadResult]:
    candidates: List[Path] = []
    if env_path is not None:
        candidates.append(Path(env_path).expanduser())
        if not candidates[0].exists():
            raise FileNotFoundError(f"Environment file does not exist: {candidates[0]}")
    else:
        candidates.append(Path.cwd() / ".env")
        candidates.append(Path(__file__).resolve().parent / ".env")

    seen = set()
    for candidate in candidates:
        resolved_candidate = candidate.resolve() if candidate.exists() else candidate
        if resolved_candidate in seen:
            continue
        seen.add(resolved_candidate)
        if not candidate.exists():
            continue
        loaded_keys = set()
        with candidate.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):]
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                    value = value[1:-1]
                os.environ[key] = value
                loaded_keys.add(key)
        return EnvLoadResult(
            path=candidate.resolve(),
            loaded_keys=frozenset(loaded_keys),
        )
    return None


def require_env_var(var_name: str, env_load: Optional[EnvLoadResult] = None) -> str:
    api_key = os.environ.get(var_name, "").strip()
    if api_key:
        if env_load is not None and var_name not in env_load.loaded_keys:
            raise RuntimeError(
                f"{var_name} must be defined in the provided .env file: {env_load.path}"
            )
        return api_key
    raise RuntimeError(
        f"{var_name} is not set. Add it to the provided .env file."
    )


def require_any_env_var(
    var_names: Sequence[str],
    env_load: Optional[EnvLoadResult] = None,
) -> str:
    for var_name in var_names:
        value = os.environ.get(var_name, "").strip()
        if not value:
            continue
        if env_load is not None and var_name not in env_load.loaded_keys:
            continue
        return value
    joined_names = " or ".join(var_names)
    if env_load is not None:
        raise RuntimeError(
            f"{joined_names} must be defined in the provided .env file: {env_load.path}"
        )
    raise RuntimeError(f"{joined_names} is not set. Add one of them to the provided .env file.")


def require_openrouter_api_key() -> str:
    return require_env_var("OPENROUTER_API_KEY")


def require_gemini_api_key(env_load: Optional[EnvLoadResult] = None) -> str:
    return require_any_env_var(("GEMINI_API_KEY", "GOOGLE_API_KEY"), env_load=env_load)


def require_wandb_api_key() -> str:
    return require_env_var("WANDB_API_KEY")


def validate_required_env_vars(
    normalized_provider: str,
    env_load: Optional[EnvLoadResult],
) -> Dict[str, str]:
    if env_load is None:
        raise RuntimeError("A valid .env file is required.")

    validated = {
        key: require_env_var(key, env_load=env_load)
        for key in WANDB_REQUIRED_ENV_VARS
    }
    if normalized_provider == "openrouter":
        validated["OPENROUTER_API_KEY"] = require_env_var(
            "OPENROUTER_API_KEY",
            env_load=env_load,
        )
    if normalized_provider == "gemini":
        validated["GEMINI_API_KEY"] = require_gemini_api_key(env_load=env_load)
    return validated


def create_openrouter_client() -> OpenAI:
    return OpenAI(
        api_key=require_openrouter_api_key(),
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": os.environ.get("OPENROUTER_APP_URL", "http://localhost"),
            "X-Title": os.environ.get("OPENROUTER_APP_NAME", "object-count-eval"),
        },
    )


def initialize_provider_resources(
    provider: str,
    model_name: Optional[str] = None,
    conf_threshold: Optional[float] = None,
    sam3_checkpoint: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    normalized_provider = normalize_provider(provider)
    resources: Dict[str, Any] = {
        "provider": normalized_provider,
        "client": None,
        "sam3_runtime": None,
        "yoloe_runtime": None,
    }
    if normalized_provider == "openrouter":
        resources["client"] = create_openrouter_client()
        return resources
    if normalized_provider == "gemini":
        from gemini_inference import create_gemini_client

        resources["client"] = create_gemini_client(
            api_key=require_gemini_api_key(),
        )
        return resources

    if normalized_provider == "sam3":
        from sam3_inference import load_sam3_runtime

        resources["sam3_runtime"] = load_sam3_runtime(
            checkpoint_path=str(Path(sam3_checkpoint).expanduser().resolve())
            if sam3_checkpoint is not None
            else None,
            threshold=conf_threshold if conf_threshold is not None else 0.3,
        )
        return resources

    from yoloe_inference import load_yoloe_runtime

    resources["yoloe_runtime"] = load_yoloe_runtime(
        model_name=model_name,
        threshold=conf_threshold if conf_threshold is not None else 0.1,
    )
    return resources


def run_yoloe_inference_on_image(
    image_path: Union[Path, str],
    classes: Sequence[str],
    yoloe_runtime: YoloeRuntime,
    conf_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    from yoloe_inference import run_yoloe_inference

    inference = run_yoloe_inference(
        image_path=image_path,
        class_names=classes,
        runtime=yoloe_runtime,
        threshold=conf_threshold if conf_threshold is not None else yoloe_runtime.threshold,
    )
    response_json = {"detections": inference["detections"]}
    return {
        "response_text": json.dumps(response_json, ensure_ascii=False),
        "response_json": response_json,
        "detections": inference["detections"],
        "input_image_size_wh": inference["input_image_size_wh"],
        "yoloe_serialized_response": inference["serialized_response"],
    }


def run_sam3_inference_on_image(
    image_path: Union[Path, str],
    classes: Sequence[str],
    sam3_runtime: Sam3Runtime,
    conf_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    from sam3_inference import run_sam3_multiclass_inference

    inference = run_sam3_multiclass_inference(
        image_path=image_path,
        class_names=classes,
        runtime=sam3_runtime,
        threshold=conf_threshold if conf_threshold is not None else sam3_runtime.threshold,
    )
    response_json = {"detections": inference["detections"]}
    return {
        "response_text": json.dumps(response_json, ensure_ascii=False),
        "response_json": response_json,
        "detections": inference["detections"],
        "input_image_size_wh": inference["input_image_size_wh"],
        "sam3_serialized_response": inference["serialized_response"],
    }


def run_inference_on_image(
    provider: str,
    pil_image: Image.Image,
    image_path: Union[Path, str],
    classes: Sequence[str],
    model_name: str,
    counting_mode: Optional[str] = DEFAULT_COUNTING_MODE,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    client: Optional[OpenAI] = None,
    sam3_runtime: Optional[Sam3Runtime] = None,
    yoloe_runtime: Optional[YoloeRuntime] = None,
    conf_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    normalized_provider = normalize_provider(provider)
    normalized_counting_mode = normalize_counting_mode(counting_mode)
    validate_counting_mode_support(
        normalized_provider=normalized_provider,
        counting_mode=normalized_counting_mode,
    )
    if normalized_provider == "openrouter":
        if normalized_counting_mode == "direct_count":
            return run_openrouter_direct_count_inference_on_image(
                pil_image=pil_image,
                classes=classes,
                model_name=model_name,
                reasoning_effort=normalize_reasoning_effort(reasoning_effort),
                client=client,
            )
        detection_inference = run_openrouter_inference_on_image(
            pil_image=pil_image,
            classes=classes,
            model_name=model_name,
            reasoning_effort=normalize_reasoning_effort(reasoning_effort),
            client=client,
        )
        return {
            **detection_inference,
            "pred_counts": pred_counts_from_detection_json(
                detection_inference["detections"],
                conf_threshold=conf_threshold,
            ),
            "inference_mode": normalized_counting_mode,
            "supports_spatial_output": True,
        }

    if normalized_provider == "sam3":
        if sam3_runtime is None:
            raise RuntimeError("SAM3 inference requested without an initialized SAM3 runtime.")
        sam3_inference = run_sam3_inference_on_image(
            image_path=image_path,
            classes=classes,
            sam3_runtime=sam3_runtime,
            conf_threshold=conf_threshold,
        )
        return {
            **sam3_inference,
            "pred_counts": pred_counts_from_detection_json(
                sam3_inference["detections"],
                conf_threshold=conf_threshold,
            ),
            "inference_mode": normalized_counting_mode,
            "supports_spatial_output": True,
        }

    if normalized_provider != "yoloe":
        raise RuntimeError(f"Unsupported inference provider for counting: {normalized_provider}")

    if yoloe_runtime is None:
        raise RuntimeError("YOLOE inference requested without an initialized YOLOE runtime.")

    yoloe_inference = run_yoloe_inference_on_image(
        image_path=image_path,
        classes=classes,
        yoloe_runtime=yoloe_runtime,
        conf_threshold=conf_threshold,
    )
    return {
        **yoloe_inference,
        "pred_counts": pred_counts_from_detection_json(
            yoloe_inference["detections"],
            conf_threshold=conf_threshold,
        ),
        "inference_mode": normalized_counting_mode,
        "supports_spatial_output": True,
    }


def build_empty_inference(
    image_size_wh: Tuple[int, int],
    *,
    counting_mode: Optional[str] = DEFAULT_COUNTING_MODE,
    classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    normalized_counting_mode = normalize_counting_mode(counting_mode)
    if normalized_counting_mode == "direct_count":
        pred_counts = {str(class_name): 0 for class_name in (classes or [])}
        response_json = {"counts": pred_counts}
        return {
            "response_text": json.dumps(response_json, ensure_ascii=False),
            "response_json": response_json,
            "pred_counts": pred_counts,
            "input_image_size_wh": image_size_wh,
            "inference_mode": normalized_counting_mode,
            "supports_spatial_output": False,
        }

    response_json = {"detections": []}
    return {
        "response_text": json.dumps(response_json, ensure_ascii=False),
        "response_json": response_json,
        "detections": [],
        "pred_counts": {},
        "input_image_size_wh": image_size_wh,
        "inference_mode": normalized_counting_mode,
        "supports_spatial_output": True,
    }


def infer_model_config(model_name: str) -> ModelConfig:
    normalized = model_name.strip().lower()
    aliases = {
        "gemini": "google/gemini-2.5-pro",
        "gpt": "openai/gpt-4o",
        "qwen": "qwen/qwen2.5-vl-72b-instruct",
        "qwen2.5": "qwen/qwen2.5-vl-72b-instruct",
        "qwen3": "qwen/qwen3-vl-plus",
    }
    resolved_name = aliases.get(normalized, model_name)
    lowered_name = resolved_name.lower()

    if "gemini" in lowered_name:
        return ModelConfig(
            family="gemini",
            openrouter_model=resolved_name,
        )

    if "qwen2.5" in lowered_name or "qwen-2.5" in lowered_name:
        return ModelConfig(
            family="qwen25",
            openrouter_model=resolved_name,
        )

    if "qwen3" in lowered_name or "qwen-3" in lowered_name:
        return ModelConfig(
            family="qwen3",
            openrouter_model=resolved_name,
        )

    return ModelConfig(
        family="generic_json",
        openrouter_model=resolved_name,
    )


def build_detection_response_format(classes: Sequence[str]) -> Dict[str, Any]:
    class_list = list(classes)
    detection_item_schema = {
        "type": "object",
        "properties": {
            "label": {
                "type": "string",
                "enum": class_list,
                "description": "Exact class name from the allowed class list.",
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "box_2d": {
                "type": "object",
                "properties": {
                    "xmin": {"type": "number", "minimum": 0, "maximum": 1000},
                    "ymin": {"type": "number", "minimum": 0, "maximum": 1000},
                    "xmax": {"type": "number", "minimum": 0, "maximum": 1000},
                    "ymax": {"type": "number", "minimum": 0, "maximum": 1000},
                },
                "required": ["xmin", "ymin", "xmax", "ymax"],
                "additionalProperties": False,
            }
        },
        "required": ["label", "confidence", "box_2d"],
        "additionalProperties": False,
    }

    return {
        "type": "json_schema",
        "json_schema": {
            "name": "object_detections",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "detections": {
                        "type": "array",
                        "items": detection_item_schema,
                    }
                },
                "required": ["detections"],
                "additionalProperties": False,
            },
        },
    }


def build_direct_count_response_format(classes: Sequence[str]) -> Dict[str, Any]:
    normalized_classes = [str(class_name) for class_name in classes]
    class_properties = {
        class_name: {
            "type": "integer",
            "minimum": 0,
        }
        for class_name in normalized_classes
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "object_class_counts",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "counts": {
                        "type": "object",
                        "properties": class_properties,
                        "required": normalized_classes,
                        "additionalProperties": False,
                    }
                },
                "required": ["counts"],
                "additionalProperties": False,
            },
        },
    }


def build_detection_prompt(classes: Sequence[str]) -> str:
    class_list = ", ".join(classes)
    return (
        "You are assisting in counting building construction products. Carefully examine this image and detect all visible object instances, including small, "
        "distant, or partially visible ones.\n\n"
        "Requirements:\n"
        "- Use only the valid object classes listed below.\n"
        "- Bounding boxes must be as tight as possible.\n"
        "- Bounding boxes must be normalized to 0-1000.\n"
        "- If no objects are visible, return an empty detections list.\n\n"
        f"Valid object classes: {class_list}\n"
    )


def build_direct_count_prompt(classes: Sequence[str]) -> str:
    allowed_classes_json = json.dumps(list(classes), ensure_ascii=False)
    return (
        "You are assisting in counting building construction products. Carefully examine the image "
        "and estimate how many visible instances of each allowed object class appear.\n\n"
        "Requirements:\n"
        "- Return JSON only.\n"
        "- Use only the allowed class names exactly as given.\n"
        "- Return integer counts.\n"
        "- Use 0 when a class is not visible.\n"
        "- Do not return boxes, coordinates, or prose.\n\n"
        f"Allowed object classes: {allowed_classes_json}\n"
    )


def resize_preserving_aspect(pil_image: Image.Image, long_edge: Optional[int]) -> Image.Image:
    if long_edge is None:
        return pil_image

    width, height = pil_image.size
    scale = float(long_edge) / float(max(width, height))
    if scale >= 1.0:
        return pil_image

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))
    return pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def pil_to_data_url(pil_image: Image.Image, image_format: str = "PNG") -> str:
    buffer = io.BytesIO()
    pil_image.save(buffer, format=image_format)
    base64_payload = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime_type = "image/png" if image_format.upper() == "PNG" else "image/jpeg"
    return f"data:{mime_type};base64,{base64_payload}"


def extract_json_text(response_text: str) -> str:
    stripped = response_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_structured_detection_response(response_text: str) -> Dict[str, Any]:
    data = json.loads(extract_json_text(response_text))
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object response, got {type(data).__name__}."
        )
    detections = data.get("detections")
    if not isinstance(detections, list):
        raise ValueError("Structured output is missing a 'detections' list.")
    return data


def parse_direct_count_response(
    response_text: str,
    *,
    classes: Sequence[str],
) -> Dict[str, Any]:
    data = json.loads(extract_json_text(response_text))
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object response, got {type(data).__name__}."
        )

    counts_payload = data.get("counts")
    if not isinstance(counts_payload, Mapping):
        raise ValueError("Structured output is missing a 'counts' object.")

    normalized_classes = [str(class_name) for class_name in classes]
    allowed_labels = set(normalized_classes)
    normalized_counts = {class_name: 0 for class_name in normalized_classes}

    for raw_label, raw_value in counts_payload.items():
        label = str(raw_label)
        if label not in allowed_labels:
            raise ValueError(f"Count label is not in the allowed class set: {label}")
        if isinstance(raw_value, bool):
            raise ValueError(f"Count value must be an integer for label: {label}")
        try:
            numeric_value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Count value must be numeric for label: {label}") from exc
        if not math.isfinite(numeric_value) or numeric_value < 0.0:
            raise ValueError(f"Count value must be finite and non-negative for label: {label}")
        if not numeric_value.is_integer():
            raise ValueError(f"Count value must be an integer for label: {label}")
        normalized_counts[label] = int(numeric_value)

    return {"counts": normalized_counts}


def response_content_to_text(content: Any) -> str:
    if isinstance(content, list):
        joined_parts: List[str] = []
        for part in content:
            if isinstance(part, Mapping):
                joined_parts.append(str(part.get("text", "")))
            else:
                joined_parts.append(str(part))
        content = "".join(joined_parts)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The OpenRouter response did not contain a JSON text payload.")
    return content


def run_openrouter_inference_on_image(
    pil_image: Image.Image,
    classes: Sequence[str],
    model_name: str,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    client: Optional[OpenAI] = None,
) -> Dict[str, Any]:
    model_config = infer_model_config(model_name)
    resized_image = pil_image
    # resized_image = resize_preserving_aspect(pil_image, model_config.resize_long_edge)
    prompt = build_detection_prompt(classes)
    response_format = build_detection_response_format(classes)
    image_data_url = pil_to_data_url(resized_image)
    openrouter_client = client or create_openrouter_client()
    normalized_reasoning_effort = normalize_reasoning_effort(reasoning_effort)

    response = openrouter_client.chat.completions.create(
        model=model_config.openrouter_model,
        temperature=model_config.temperature,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        response_format=response_format,
        extra_body={
            "reasoning": {
                "effort": normalized_reasoning_effort,
            }
        },
    )

    content = response_content_to_text(response.choices[0].message.content)
    response_json = parse_structured_detection_response(content)
    return {
        "response_text": content,
        "response_json": response_json,
        "detections": response_json["detections"],
        "model_config": model_config,
        "input_image_size_wh": resized_image.size,
    }


def run_openrouter_direct_count_inference_on_image(
    pil_image: Image.Image,
    classes: Sequence[str],
    model_name: str,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    client: Optional[OpenAI] = None,
) -> Dict[str, Any]:
    model_config = infer_model_config(model_name)
    resized_image = pil_image
    prompt = build_direct_count_prompt(classes)
    response_format = build_direct_count_response_format(classes)
    image_data_url = pil_to_data_url(resized_image)
    openrouter_client = client or create_openrouter_client()
    normalized_reasoning_effort = normalize_reasoning_effort(reasoning_effort)

    response = openrouter_client.chat.completions.create(
        model=model_config.openrouter_model,
        temperature=model_config.temperature,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        response_format=response_format,
        extra_body={
            "reasoning": {
                "effort": normalized_reasoning_effort,
            }
        },
    )

    content = response_content_to_text(response.choices[0].message.content)
    response_json = parse_direct_count_response(content, classes=classes)
    return {
        "response_text": content,
        "response_json": response_json,
        "pred_counts": dict(response_json["counts"]),
        "model_config": model_config,
        "input_image_size_wh": resized_image.size,
        "inference_mode": "direct_count",
        "supports_spatial_output": False,
    }


def pred_counts_from_detection_json(
    detections: Iterable[Mapping[str, Any]],
    conf_threshold: Optional[float] = None,
) -> Dict[str, int]:
    pred_counts: Counter[str] = Counter()
    for detection in detections:
        label = detection.get("label")
        confidence = float(detection.get("confidence", 1.0))
        if label is None:
            continue
        if conf_threshold is not None and confidence < conf_threshold:
            continue
        pred_counts[str(label)] += 1
    return dict(pred_counts)


def evaluate_counts(
    gt_counts: Mapping[str, int],
    pred_counts: Mapping[str, int],
    classes: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    eval_classes = list(classes) if classes is not None else sorted(set(gt_counts) | set(pred_counts))

    rows = []
    abs_errors = []
    squared_errors = []
    relative_errors = []
    squared_relative_errors = []
    for class_name in eval_classes:
        gt_value = int(gt_counts.get(class_name, 0))
        pred_value = int(pred_counts.get(class_name, 0))
        signed_error = pred_value - gt_value
        abs_error = abs(signed_error)
        squared_error = signed_error ** 2
        relative_error = None
        squared_relative_error = None
        if gt_value > 0:
            relative_error = abs_error / gt_value
            squared_relative_error = squared_error / gt_value
        abs_errors.append(abs_error)
        squared_errors.append(squared_error)
        if relative_error is not None:
            relative_errors.append(relative_error)
        if squared_relative_error is not None:
            squared_relative_errors.append(squared_relative_error)
        rows.append(
            {
                "class": class_name,
                "gt": gt_value,
                "pred": pred_value,
                "signed_error": signed_error,
                "abs_error": abs_error,
                "squared_error": squared_error,
                "relative_error": relative_error,
                "squared_relative_error": squared_relative_error,
            }
        )

    dataframe = pd.DataFrame(
        rows,
        columns=[
            "class",
            "gt",
            "pred",
            "signed_error",
            "abs_error",
            "squared_error",
            "relative_error",
            "squared_relative_error",
        ],
    )
    if not dataframe.empty:
        dataframe = dataframe.sort_values(["abs_error", "class"], ascending=[False, True])

    num_classes_eval = len(eval_classes)
    num_relative_metric_classes = len(relative_errors)
    total_gt = int(sum(gt_counts.values()))
    total_pred = int(sum(pred_counts.values()))
    summary = {
        "num_classes_eval": num_classes_eval,
        "num_relative_metric_classes": num_relative_metric_classes,
        "total_gt_objects": total_gt,
        "total_pred_objects": total_pred,
        "mae": float(sum(abs_errors) / max(1, num_classes_eval)),
        "rmse": float(math.sqrt(sum(squared_errors) / max(1, num_classes_eval))),
        "nae": (
            float(sum(relative_errors) / num_relative_metric_classes)
            if num_relative_metric_classes
            else 0.0
        ),
        "sre": (
            float(math.sqrt(sum(squared_relative_errors) / num_relative_metric_classes))
            if num_relative_metric_classes
            else 0.0
        ),
        "exact_match_all_classes": all(
            int(gt_counts.get(class_name, 0)) == int(pred_counts.get(class_name, 0))
            for class_name in eval_classes
        ),
    }
    return dataframe, summary


def make_run_dir(output_root: Union[Path, str], run_name: Optional[str] = None) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    folder_name = timestamp if not run_name else f"{timestamp}_{safe_stem(run_name)}"
    run_dir = Path(output_root).expanduser().resolve() / folder_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: Union[Path, str], payload: Any) -> None:
    target = Path(path)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def append_jsonl(path: Union[Path, str], payload: Any) -> None:
    target = Path(path)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def safe_stem(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in ("-", "_", ".") else "_"
        for character in value
    )


def safe_wandb_key_component(value: Optional[str]) -> str:
    if value is None:
        return "unknown"
    normalized = "".join(character if character.isalnum() else "_" for character in str(value))
    normalized = normalized.strip("_")
    return normalized or "unknown"


def build_wandb_config(
    *,
    command_mode: str,
    dataset: CocoDataset,
    model_name: str,
    wandb_project: str,
    provider: str,
    counting_mode: str,
    classes_mode: str,
    conf_threshold: Optional[float],
    output_root: Union[Path, str],
    run_dir: Path,
    max_images: Optional[int] = None,
    image_name: Optional[str] = None,
    reasoning_effort_used: Optional[str] = None,
    sam3_checkpoint: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    config: Dict[str, Any] = {
        "command_mode": command_mode,
        "wandb_project": wandb_project,
        "provider": normalize_provider(provider),
        "counting_mode": normalize_counting_mode(counting_mode),
        "model_name": model_name,
        "coco_json": str(dataset.coco_json_path),
        "dataset_root": str(dataset.dataset_root),
        "classes_mode": normalize_classes_mode(classes_mode),
        "conf_threshold": conf_threshold,
        "output_root": str(Path(output_root).expanduser().resolve()),
        "run_dir": str(run_dir),
        "num_images_in_coco": dataset.num_images,
        "num_annotations_in_coco": dataset.num_annotations,
        "num_classes_in_coco": len(dataset.all_classes),
        "reasoning_effort_used": reasoning_effort_used,
        "supports_spatial_output": counting_mode_supports_spatial_output(counting_mode),
    }
    if max_images is not None:
        config["max_images"] = max_images
    if image_name is not None:
        config["image_name"] = image_name
    if sam3_checkpoint is not None:
        config["sam3_checkpoint"] = str(Path(sam3_checkpoint).expanduser().resolve())
    return config


def create_wandb_run(
    *,
    command_mode: str,
    dataset: CocoDataset,
    model_name: str,
    wandb_project: str,
    provider: str,
    counting_mode: str,
    classes_mode: str,
    conf_threshold: Optional[float],
    output_root: Union[Path, str],
    run_dir: Path,
    max_images: Optional[int] = None,
    image_name: Optional[str] = None,
    reasoning_effort_used: Optional[str] = None,
    sam3_checkpoint: Optional[Union[Path, str]] = None,
) -> Any:
    require_wandb_api_key()
    wandb.login(key=require_wandb_api_key(), relogin=True)
    entity = os.environ.get("WANDB_ENTITY", "").strip() or None
    group = os.environ.get("WANDB_RUN_GROUP", "").strip() or None
    tags = [
        normalize_provider(provider),
        normalize_classes_mode(classes_mode),
        normalize_counting_mode(counting_mode),
        command_mode,
    ]
    return wandb.init(
        project=wandb_project,
        entity=entity,
        group=group,
        job_type=command_mode,
        name=run_dir.name,
        tags=tags,
        dir=str(run_dir),
        config=build_wandb_config(
            command_mode=command_mode,
            dataset=dataset,
            model_name=model_name,
            wandb_project=wandb_project,
            provider=provider,
            counting_mode=counting_mode,
            classes_mode=classes_mode,
            conf_threshold=conf_threshold,
            output_root=output_root,
            run_dir=run_dir,
            max_images=max_images,
            image_name=image_name,
            reasoning_effort_used=reasoning_effort_used,
            sam3_checkpoint=sam3_checkpoint,
        ),
    )


def build_per_image_table() -> wandb.Table:
    return wandb.Table(columns=[
        "image_id",
        "file_name",
        "run_name",
        "model_name",
        "provider",
        "counting_mode",
        "raw_image",
        "prediction_viz",
        "mae",
        "rmse",
        "nae",
        "sre",
        "exact_match_all_classes",
        "total_gt_objects",
        "total_pred_objects",
        "gt_counts_json",
        "pred_counts_json",
    ])


def log_wandb_metrics(
    wandb_run: Optional[Any],
    metrics: Mapping[str, Any],
    *,
    prefix: Optional[str] = None,
    step: Optional[int] = None,
) -> None:
    if wandb_run is None:
        return
    payload = {}
    for key, value in metrics.items():
        payload[f"{prefix}/{key}" if prefix else key] = value
    if payload:
        wandb_run.log(payload, step=step)


def update_wandb_summary(
    wandb_run: Optional[Any],
    metrics: Mapping[str, Any],
    *,
    prefix: Optional[str] = None,
) -> None:
    if wandb_run is None:
        return
    for key, value in metrics.items():
        wandb_run.summary[f"{prefix}/{key}" if prefix else key] = value


def update_wandb_per_image_summary(
    wandb_run: Optional[Any],
    file_name: Optional[str],
    metrics: Mapping[str, Any],
) -> None:
    if wandb_run is None:
        return
    safe_file_name = safe_wandb_key_component(Path(file_name).name if file_name else None)
    for key, value in metrics.items():
        wandb_run.summary[f"image_{safe_file_name}_{key}"] = value


def dataframe_to_wandb_table(dataframe: pd.DataFrame) -> wandb.Table:
    normalized = dataframe.copy()
    if not normalized.empty:
        normalized = normalized.where(pd.notnull(normalized), None)
    return wandb.Table(dataframe=normalized.reset_index(drop=True))


def log_wandb_output_artifact(
    wandb_run: Optional[Any],
    *,
    run_dir: Optional[Path],
    artifact_name: str,
    include_paths: Sequence[Path],
) -> None:
    if wandb_run is None or run_dir is None:
        return
    artifact = wandb.Artifact(name=artifact_name, type="evaluation_outputs")
    has_files = False
    for path in include_paths:
        if path.exists():
            artifact.add_file(str(path), name=path.relative_to(run_dir).as_posix())
            has_files = True
    if has_files:
        wandb_run.log_artifact(artifact)


def compute_dataset_aggregate_summary(summary_df: pd.DataFrame) -> Dict[str, Any]:
    if summary_df.empty or "status" not in summary_df.columns:
        return {
            "images_total": 0,
            "images_ok": 0,
            "images_error": 0,
            "images_missing_file": 0,
            "exact_match_rate": 0.0,
            "mean_mae": 0.0,
            "median_mae": 0.0,
            "mean_rmse": 0.0,
            "median_rmse": 0.0,
            "mean_nae": 0.0,
            "median_nae": 0.0,
            "mean_sre": 0.0,
            "median_sre": 0.0,
            "sum_total_gt_objects": 0,
            "sum_total_pred_objects": 0,
        }

    status_counts = summary_df["status"].fillna("unknown").value_counts().to_dict()
    ok_df = summary_df.loc[summary_df["status"] == "ok"].copy()

    def float_metric(column: str, reducer: str) -> float:
        if column not in ok_df.columns or ok_df.empty:
            return 0.0
        series = pd.to_numeric(ok_df[column], errors="coerce").dropna()
        if series.empty:
            return 0.0
        if reducer == "mean":
            return float(series.mean())
        if reducer == "median":
            return float(series.median())
        if reducer == "sum":
            return float(series.sum())
        raise ValueError(f"Unsupported reducer: {reducer}")

    exact_match_rate = 0.0
    if "exact_match_all_classes" in ok_df.columns and not ok_df.empty:
        exact_match_rate = float(pd.to_numeric(ok_df["exact_match_all_classes"], errors="coerce").fillna(0).mean())

    return {
        "images_total": int(len(summary_df)),
        "images_ok": int(status_counts.get("ok", 0)),
        "images_error": int(status_counts.get("error", 0)),
        "images_missing_file": int(status_counts.get("missing_file", 0)),
        "exact_match_rate": exact_match_rate,
        "mean_mae": float_metric("mae", "mean"),
        "median_mae": float_metric("mae", "median"),
        "mean_rmse": float_metric("rmse", "mean"),
        "median_rmse": float_metric("rmse", "median"),
        "mean_nae": float_metric("nae", "mean"),
        "median_nae": float_metric("nae", "median"),
        "mean_sre": float_metric("sre", "mean"),
        "median_sre": float_metric("sre", "median"),
        "sum_total_gt_objects": int(round(float_metric("total_gt_objects", "sum"))),
        "sum_total_pred_objects": int(round(float_metric("total_pred_objects", "sum"))),
    }


def detections_from_structured_output(
    detections: Iterable[Mapping[str, Any]],
    resolution_wh: Tuple[int, int],
    classes: Optional[Sequence[str]] = None,
    conf_threshold: Optional[float] = None,
) -> sv.Detections:
    import numpy as np
    import supervision as sv

    width, height = resolution_wh
    boxes = []
    labels = []
    confidences = []

    for detection in detections:
        label = detection.get("label")
        confidence = float(detection.get("confidence", 1.0))
        box = detection.get("box_2d")

        if label is None or not isinstance(box, Mapping):
            continue
        if conf_threshold is not None and confidence < conf_threshold:
            continue

        x1 = float(box["xmin"]) / 1000.0 * width
        y1 = float(box["ymin"]) / 1000.0 * height
        x2 = float(box["xmax"]) / 1000.0 * width
        y2 = float(box["ymax"]) / 1000.0 * height

        boxes.append([x1, y1, x2, y2])
        labels.append(str(label))
        confidences.append(confidence)

    if not boxes:
        empty_detections = sv.Detections.empty()
        empty_detections.data = {"class_name": np.empty(0, dtype=object)}
        return empty_detections

    xyxy = np.array(boxes, dtype=np.float32)
    if classes:
        class_to_id = {class_name: index for index, class_name in enumerate(classes)}
        class_ids = np.array([class_to_id.get(label, -1) for label in labels], dtype=int)
    else:
        unique_labels = {class_name: index for index, class_name in enumerate(sorted(set(labels)))}
        class_ids = np.array([unique_labels[label] for label in labels], dtype=int)

    return sv.Detections(
        xyxy=xyxy,
        confidence=np.array(confidences, dtype=np.float32),
        class_id=class_ids,
        data={"class_name": np.array(labels, dtype=object)},
    )


def render_and_save_viz(
    pil_image: Image.Image,
    detections_json: Iterable[Mapping[str, Any]],
    out_path: Union[Path, str],
    classes: Optional[Sequence[str]] = None,
    conf_threshold: Optional[float] = None,
    draw_labels: bool = False,
) -> str:
    import numpy as np
    import supervision as sv

    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    detections = detections_from_structured_output(
        detections=detections_json,
        resolution_wh=pil_image.size,
        classes=classes,
        conf_threshold=conf_threshold,
    )

    line_thickness = sv.calculate_optimal_line_thickness(resolution_wh=pil_image.size)
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=pil_image.size)
    box_annotator = sv.BoxAnnotator(thickness=line_thickness)
    label_annotator = sv.LabelAnnotator(
        smart_position=True,
        text_color=sv.Color.BLACK,
        text_scale=text_scale,
        text_position=sv.Position.CENTER,
    )

    scene = np.asarray(pil_image).copy()
    scene = box_annotator.annotate(scene=scene, detections=detections)

    if draw_labels and len(detections) > 0:
        labels = [
            f"{class_name} {confidence:.2f}"
            for class_name, confidence in zip(
                detections.data["class_name"].tolist(),
                detections.confidence.tolist(),
            )
        ]
        scene = label_annotator.annotate(scene=scene, detections=detections, labels=labels)

    Image.fromarray(scene).save(target_path)
    return str(target_path)


def eval_one_image(
    *,
    dataset: CocoDataset,
    model_name: str,
    wandb_project: str,
    output_root: Union[Path, str],
    image_name: Optional[str] = None,
    image_id: Optional[int] = None,
    classes_mode: str,
    run_name: Optional[str] = None,
    save: bool = True,
    conf_threshold: Optional[float] = None,
    counting_mode: Optional[str] = DEFAULT_COUNTING_MODE,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    provider: str = "openrouter",
    client: Optional[OpenAI] = None,
    sam3_runtime: Optional[Sam3Runtime] = None,
    yoloe_runtime: Optional[YoloeRuntime] = None,
    sam3_checkpoint: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    image_record = dataset.get_image_record(image_id=image_id, file_name=image_name)
    resolved_image_id = int(image_record["id"])
    pil_image, image_path = dataset.load_pil_image(image_record)
    normalized_classes_mode = normalize_classes_mode(classes_mode)
    evaluated_classes = (
        dataset.classes_present_in_images([resolved_image_id])
        if normalized_classes_mode == "evaluated_images"
        else None
    )
    classes_for_prompt, classes_for_eval = dataset.select_classes_for_image(
        resolved_image_id,
        normalized_classes_mode,
        evaluated_classes=evaluated_classes,
    )
    run_dir = make_run_dir(output_root=output_root, run_name=run_name or model_name.replace("/", "__"))
    normalized_provider = normalize_provider(provider)
    normalized_counting_mode = normalize_counting_mode(counting_mode)
    validate_counting_mode_support(
        normalized_provider=normalized_provider,
        counting_mode=normalized_counting_mode,
    )
    requested_reasoning_effort = normalize_reasoning_effort(reasoning_effort)
    effective_reasoning_effort = resolve_effective_reasoning_effort(
        normalized_provider,
        requested_reasoning_effort,
    )
    write_json(
        run_dir / "run.json",
        {
            "run_dir": str(run_dir),
            "mode": "single_image",
            "coco_json": str(dataset.coco_json_path),
            "classes_mode": normalized_classes_mode,
            "image_id": resolved_image_id,
            "file_name": image_record.get("file_name"),
            "model_name": model_name,
            "wandb_project": wandb_project,
            "provider": normalized_provider,
            "counting_mode": normalized_counting_mode,
            "conf_threshold": conf_threshold,
            "reasoning_effort_used": effective_reasoning_effort,
            "supports_spatial_output": counting_mode_supports_spatial_output(normalized_counting_mode),
            "sam3_checkpoint": str(Path(sam3_checkpoint).expanduser().resolve())
            if sam3_checkpoint is not None
            else None,
        },
    )
    wandb_run = create_wandb_run(
        command_mode="eval-one",
        dataset=dataset,
        model_name=model_name,
        wandb_project=wandb_project,
        provider=normalized_provider,
        counting_mode=normalized_counting_mode,
        classes_mode=normalized_classes_mode,
        conf_threshold=conf_threshold,
        output_root=output_root,
        run_dir=run_dir,
        image_name=str(image_record.get("file_name")),
        reasoning_effort_used=effective_reasoning_effort,
        sam3_checkpoint=sam3_checkpoint,
    )
    update_wandb_summary(
        wandb_run,
        {
            "reasoning_effort_used": effective_reasoning_effort,
            "counting_mode": normalized_counting_mode,
            "supports_spatial_output": counting_mode_supports_spatial_output(normalized_counting_mode),
        },
    )

    try:
        gt_counts = dataset.gt_counts_for_image(resolved_image_id)
        if classes_for_prompt:
            inference = run_inference_on_image(
                provider=normalized_provider,
                pil_image=pil_image,
                image_path=image_path,
                classes=classes_for_prompt,
                model_name=model_name,
                counting_mode=normalized_counting_mode,
                reasoning_effort=requested_reasoning_effort,
                client=client,
                sam3_runtime=sam3_runtime,
                yoloe_runtime=yoloe_runtime,
                conf_threshold=conf_threshold,
            )
        else:
            inference = build_empty_inference(
                pil_image.size,
                counting_mode=normalized_counting_mode,
                classes=classes_for_prompt,
            )
        pred_counts = dict(inference["pred_counts"])
        supports_spatial_output = bool(inference.get("supports_spatial_output"))
        inference_mode = str(inference.get("inference_mode", normalized_counting_mode))
        dataframe, summary = evaluate_counts(gt_counts, pred_counts, classes=classes_for_eval)
        summary = {
            **summary,
            "counting_mode": inference_mode,
            "supports_spatial_output": supports_spatial_output,
        }

        result = {
            "image": image_record,
            "img_path": str(image_path),
            "gt": gt_counts,
            "pred": pred_counts,
            "summary": summary,
            "response_text": inference["response_text"],
            "response_json": inference["response_json"],
            "model_name": model_name,
            "provider": normalized_provider,
            "counting_mode": inference_mode,
            "input_wh": inference["input_image_size_wh"],
            "classes_mode": normalized_classes_mode,
            "classes_for_prompt": classes_for_prompt,
            "reasoning_effort_used": effective_reasoning_effort,
            "supports_spatial_output": supports_spatial_output,
            "df": dataframe,
            "run_dir": str(run_dir),
        }

        if not save:
            update_wandb_summary(wandb_run, {"status": "ok"})
            log_wandb_metrics(wandb_run, summary, prefix="single")
            update_wandb_summary(wandb_run, summary, prefix="single")
            update_wandb_per_image_summary(
                wandb_run,
                str(image_record.get("file_name")) if image_record.get("file_name") else None,
                {
                    "mae": summary["mae"],
                    "rmse": summary["rmse"],
                    "nae": summary["nae"],
                    "sre": summary["sre"],
                },
            )
            return result

        dataframe.to_csv(run_dir / "single_image_table.csv", index=False)
        append_jsonl(
            run_dir / "per_image_details.jsonl",
            {
                key: value
                for key, value in result.items()
                if key != "df"
            },
        )

        if supports_spatial_output and inference.get("detections") is not None:
            viz_name = f"{resolved_image_id}_{safe_stem(str(image_record.get('file_name', 'image')))}.png"
            viz_path = run_dir / "visualizations" / viz_name
            try:
                result["viz_path"] = render_and_save_viz(
                    pil_image=pil_image,
                    detections_json=inference["detections"],
                    out_path=viz_path,
                    classes=classes_for_prompt,
                    conf_threshold=conf_threshold,
                )
            except Exception as exc:
                result["viz_error"] = repr(exc)

        log_wandb_metrics(wandb_run, summary, prefix="single")
        update_wandb_summary(wandb_run, {"status": "ok"})
        update_wandb_summary(wandb_run, summary, prefix="single")
        update_wandb_per_image_summary(
            wandb_run,
            str(image_record.get("file_name")) if image_record.get("file_name") else None,
            {
                "mae": summary["mae"],
                "rmse": summary["rmse"],
                "nae": summary["nae"],
                "sre": summary["sre"],
            },
        )
        wandb_run.log({"tables/single_image_counts": dataframe_to_wandb_table(dataframe)})
        if result.get("viz_path"):
            wandb_run.log(
                {
                    "visualizations/single_image": wandb.Image(
                        result["viz_path"],
                        caption=str(image_record.get("file_name")),
                    )
                }
            )
        log_wandb_output_artifact(
            wandb_run,
            run_dir=run_dir,
            artifact_name=f"{run_dir.name}-outputs",
            include_paths=(
                run_dir / "run.json",
                run_dir / "single_image_table.csv",
                run_dir / "per_image_details.jsonl",
                Path(result["viz_path"]) if result.get("viz_path") else run_dir / "__missing__",
            ),
        )
        return result
    except Exception:
        update_wandb_summary(wandb_run, {"status": "failed"})
        raise
    finally:
        wandb_run.finish()


def eval_all_images(
    *,
    dataset: CocoDataset,
    model_name: str,
    wandb_project: str,
    output_root: Union[Path, str],
    classes_mode: str,
    run_name: Optional[str] = None,
    max_images: Optional[int] = None,
    save: bool = True,
    conf_threshold: Optional[float] = None,
    counting_mode: Optional[str] = DEFAULT_COUNTING_MODE,
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
    provider: str = "openrouter",
    client: Optional[OpenAI] = None,
    sam3_runtime: Optional[Sam3Runtime] = None,
    yoloe_runtime: Optional[YoloeRuntime] = None,
    sam3_checkpoint: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    summaries = []
    per_class_abs_error: Counter[str] = Counter()
    per_image_table = build_per_image_table()
    run_dir = make_run_dir(output_root=output_root, run_name=run_name or model_name.replace("/", "__"))
    details_path: Optional[Path] = None
    summary_path = run_dir / "summary.json"
    normalized_classes_mode = normalize_classes_mode(classes_mode)
    normalized_provider = normalize_provider(provider)
    normalized_counting_mode = normalize_counting_mode(counting_mode)
    validate_counting_mode_support(
        normalized_provider=normalized_provider,
        counting_mode=normalized_counting_mode,
    )
    requested_reasoning_effort = normalize_reasoning_effort(reasoning_effort)
    effective_reasoning_effort = resolve_effective_reasoning_effort(
        normalized_provider,
        requested_reasoning_effort,
    )
    selected_images = dataset.iter_images(max_images=max_images)
    evaluated_classes = (
        dataset.classes_present_in_images([int(image_record["id"]) for image_record in selected_images])
        if normalized_classes_mode == "evaluated_images"
        else None
    )
    details_path = run_dir / "per_image_details.jsonl"
    write_json(
        run_dir / "run.json",
        {
            "run_dir": str(run_dir),
            "mode": "dataset",
            "coco_json": str(dataset.coco_json_path),
            "classes_mode": normalized_classes_mode,
            "max_images": max_images,
            "model_name": model_name,
            "wandb_project": wandb_project,
            "provider": normalized_provider,
            "counting_mode": normalized_counting_mode,
            "num_images_in_coco": dataset.num_images,
            "conf_threshold": conf_threshold,
            "reasoning_effort_requested": requested_reasoning_effort,
            "reasoning_effort_used": effective_reasoning_effort,
            "supports_spatial_output": counting_mode_supports_spatial_output(normalized_counting_mode),
            "sam3_checkpoint": str(Path(sam3_checkpoint).expanduser().resolve())
            if sam3_checkpoint is not None
            else None,
        },
    )
    wandb_run = create_wandb_run(
        command_mode="eval-all",
        dataset=dataset,
        model_name=model_name,
        wandb_project=wandb_project,
        provider=normalized_provider,
        counting_mode=normalized_counting_mode,
        classes_mode=normalized_classes_mode,
        conf_threshold=conf_threshold,
        output_root=output_root,
        run_dir=run_dir,
        max_images=max_images,
        reasoning_effort_used=effective_reasoning_effort,
        sam3_checkpoint=sam3_checkpoint,
    )
    update_wandb_summary(
        wandb_run,
        {
            "reasoning_effort_used": effective_reasoning_effort,
            "counting_mode": normalized_counting_mode,
            "supports_spatial_output": counting_mode_supports_spatial_output(normalized_counting_mode),
        },
    )

    try:
        for step_index, image_record in enumerate(
            tqdm(selected_images, desc="Evaluating images"),
            start=1,
        ):
            image_id = int(image_record["id"])
            classes_for_prompt, classes_for_eval = dataset.select_classes_for_image(
                image_id,
                normalized_classes_mode,
                evaluated_classes=evaluated_classes,
            )

            try:
                pil_image, image_path = dataset.load_pil_image(image_record)
            except FileNotFoundError as exc:
                row = {
                    "image_id": image_id,
                    "file_name": image_record.get("file_name"),
                    "counting_mode": normalized_counting_mode,
                    "status": "missing_file",
                    "error": str(exc),
                }
                summaries.append(row)
                if save:
                    append_jsonl(details_path, {**row, "img_path": None})
                log_wandb_metrics(
                    wandb_run,
                    {"images_processed": step_index, "images_missing_file": 1},
                    prefix="progress",
                    step=step_index,
                )
                continue

            gt_counts = dataset.gt_counts_for_image(image_id)

            try:
                if classes_for_prompt:
                    inference = run_inference_on_image(
                        provider=normalized_provider,
                        pil_image=pil_image,
                        image_path=image_path,
                        classes=classes_for_prompt,
                        model_name=model_name,
                        counting_mode=normalized_counting_mode,
                        reasoning_effort=requested_reasoning_effort,
                        client=client,
                        sam3_runtime=sam3_runtime,
                        yoloe_runtime=yoloe_runtime,
                        conf_threshold=conf_threshold,
                    )
                else:
                    inference = build_empty_inference(
                        pil_image.size,
                        counting_mode=normalized_counting_mode,
                        classes=classes_for_prompt,
                    )
                pred_counts = dict(inference["pred_counts"])
                supports_spatial_output = bool(inference.get("supports_spatial_output"))
                inference_mode = str(inference.get("inference_mode", normalized_counting_mode))
                dataframe, summary = evaluate_counts(gt_counts, pred_counts, classes=classes_for_eval)
                summary = {
                    **summary,
                    "counting_mode": inference_mode,
                    "supports_spatial_output": supports_spatial_output,
                }

                for _, row in dataframe.iterrows():
                    per_class_abs_error[str(row["class"])] += int(row["abs_error"])

                viz_path_str = None
                viz_error = None
                if save and supports_spatial_output and inference.get("detections") is not None:
                    viz_name = f"{image_id}_{safe_stem(str(image_record.get('file_name', 'image')))}.png"
                    viz_path = run_dir / "visualizations" / viz_name
                    try:
                        viz_path_str = render_and_save_viz(
                            pil_image=pil_image,
                            detections_json=inference["detections"],
                            out_path=viz_path,
                            classes=classes_for_prompt,
                            conf_threshold=conf_threshold,
                        )
                    except Exception as exc:
                        viz_error = repr(exc)

                summary_row = {
                    "image_id": image_id,
                    "file_name": image_record.get("file_name"),
                    "status": "ok",
                    **summary,
                }
                summaries.append(summary_row)
                
                raw_img_wb = wandb.Image(str(image_path), caption=str(image_record.get("file_name")))

                pred_viz_wb = None
                if viz_path_str:
                    pred_viz_wb = wandb.Image(viz_path_str, caption=f"{model_name} prediction")

                per_image_table.add_data(
                    image_id,
                    str(image_record.get("file_name")),
                    wandb_run.name,
                    model_name,
                    normalized_provider,
                    inference_mode,
                    raw_img_wb,
                    pred_viz_wb,
                    summary["mae"],
                    summary["rmse"],
                    summary["nae"],
                    summary["sre"],
                    int(summary["exact_match_all_classes"]),
                    summary["total_gt_objects"],
                    summary["total_pred_objects"],
                    json.dumps(gt_counts, ensure_ascii=False),
                    json.dumps(pred_counts, ensure_ascii=False),
                )

                if save:
                    append_jsonl(
                        details_path,
                        {
                            "image_id": image_id,
                            "file_name": image_record.get("file_name"),
                            "img_path": str(image_path),
                            "status": "ok",
                            "classes_for_prompt": list(classes_for_prompt),
                            "gt": gt_counts,
                            "pred": pred_counts,
                            "summary": summary,
                            "response_text": inference["response_text"],
                            "response_json": inference["response_json"],
                            "model_name": model_name,
                            "provider": normalized_provider,
                            "counting_mode": inference_mode,
                            "input_wh": inference["input_image_size_wh"],
                            "reasoning_effort_used": effective_reasoning_effort,
                            "supports_spatial_output": supports_spatial_output,
                            "viz_path": viz_path_str,
                            "viz_error": viz_error,
                        },
                    )
                log_wandb_metrics(
                    wandb_run,
                    {
                        "image_id": image_id,
                        "images_processed": step_index,
                        "mae": summary["mae"],
                        "rmse": summary["rmse"],
                        "nae": summary["nae"],
                        "sre": summary["sre"],
                        "exact_match_all_classes": int(summary["exact_match_all_classes"]),
                    },
                    prefix="per_image",
                    step=step_index,
                )
                update_wandb_per_image_summary(
                    wandb_run,
                    str(image_record.get("file_name")) if image_record.get("file_name") else None,
                    {
                        "mae": summary["mae"],
                        "rmse": summary["rmse"],
                        "nae": summary["nae"],
                        "sre": summary["sre"],
                    },
                )
            except Exception as exc:
                error_row = {
                    "image_id": image_id,
                    "file_name": image_record.get("file_name"),
                    "counting_mode": normalized_counting_mode,
                    "status": "error",
                    "error": repr(exc),
                }
                summaries.append(error_row)
                if save:
                    append_jsonl(details_path, {**error_row, "img_path": str(image_path)})
                log_wandb_metrics(
                    wandb_run,
                    {"images_processed": step_index, "images_error": 1},
                    prefix="progress",
                    step=step_index,
                )

        summary_df = pd.DataFrame(summaries)
        per_class_df = pd.DataFrame(
            [
                {"class": class_name, "total_abs_error": total_abs_error}
                for class_name, total_abs_error in per_class_abs_error.items()
            ],
            columns=["class", "total_abs_error"],
        )
        if not per_class_df.empty:
            per_class_df = per_class_df.sort_values("total_abs_error", ascending=False)

        if save:
            summary_df.to_csv(run_dir / "summary.csv", index=False)
            per_class_df.to_csv(run_dir / "per_class_abs_error.csv", index=False)

        aggregate_summary = compute_dataset_aggregate_summary(summary_df)
        if save:
            write_json(summary_path, aggregate_summary)
        log_wandb_metrics(wandb_run, aggregate_summary, prefix="dataset")
        update_wandb_summary(wandb_run, {"status": "ok"})
        update_wandb_summary(wandb_run, aggregate_summary, prefix="dataset")
        wandb_run.log({"tables/per_image_summary": dataframe_to_wandb_table(summary_df)})
        wandb_run.log({"tables/per_class_abs_error": dataframe_to_wandb_table(per_class_df)})
        wandb_run.log({"tables/per_image_examples": per_image_table})
        log_wandb_output_artifact(
            wandb_run,
            run_dir=run_dir,
            artifact_name=f"{run_dir.name}-outputs",
            include_paths=(
                run_dir / "run.json",
                summary_path,
                run_dir / "per_image_details.jsonl",
                run_dir / "summary.csv",
                run_dir / "per_class_abs_error.csv",
            ),
        )

        return {
            "summary_df": summary_df,
            "per_class_df": per_class_df,
            "aggregate_summary": aggregate_summary,
            "run_dir": str(run_dir),
            "classes_mode": normalized_classes_mode,
            "provider": normalized_provider,
            "counting_mode": normalized_counting_mode,
            "model_name": model_name,
            "max_images": max_images,
        }
    except Exception:
        update_wandb_summary(wandb_run, {"status": "failed"})
        raise
    finally:
        wandb_run.finish()
