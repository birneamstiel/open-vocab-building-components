from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import pytest
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class EvaluationFiles:
    env_file: Path
    coco_json: Path
    classes_json: Path
    images_json: Path
    first_image_name: str
    second_image_name: str


class RecordingOpenRouterClient:
    """OpenAI-compatible client that records requests and returns queued JSON."""

    def __init__(self, response_payloads: Iterable[dict[str, Any]]) -> None:
        self._response_payloads = iter(response_payloads)
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create_completion),
        )

    def _create_completion(self, **request: Any) -> SimpleNamespace:
        self.requests.append(copy.deepcopy(request))
        try:
            payload = next(self._response_payloads)
        except StopIteration as exc:
            raise AssertionError("OpenRouter received more requests than the test configured.") from exc
        message = SimpleNamespace(content=json.dumps(payload))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class StubWandbTable:
    def __init__(self) -> None:
        self.rows: list[tuple[Any, ...]] = []

    def add_data(self, *values: Any) -> None:
        self.rows.append(values)


class StubWandbRun:
    def __init__(self) -> None:
        self.name = "pytest-run"
        self.summary: dict[str, Any] = {}
        self.logged: list[tuple[dict[str, Any], Any]] = []
        self.finished = False

    def log(self, payload: dict[str, Any], step: Any = None) -> None:
        self.logged.append((payload, step))

    def log_artifact(self, _artifact: Any) -> None:
        return None

    def finish(self) -> None:
        self.finished = True


@pytest.fixture
def evaluation_files(tmp_path: Path) -> EvaluationFiles:
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    first_image_name = "overview-window.png"
    first_image = Image.new("RGB", (20, 12), (245, 240, 230))
    first_draw = ImageDraw.Draw(first_image)
    first_draw.rectangle((3, 2, 10, 9), fill=(45, 90, 130))
    first_image.save(images_dir / first_image_name)

    second_image_name = "overview-panel.png"
    second_image = Image.new("RGB", (20, 12), (230, 238, 242))
    second_draw = ImageDraw.Draw(second_image)
    second_draw.rectangle((8, 1, 17, 10), fill=(160, 95, 55))
    second_image.save(images_dir / second_image_name)

    coco_payload = {
        "info": {"name": "pytest building components"},
        "images": [
            {"id": 1, "file_name": f"images/{first_image_name}", "width": 20, "height": 12},
            {"id": 2, "file_name": f"images/{second_image_name}", "width": 20, "height": 12},
        ],
        "categories": [
            {"id": 1, "name": "window"},
            {"id": 2, "name": "facade panel"},
            {"id": 3, "name": "roof tile"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [3, 2, 8, 8],
                "area": 64,
                "segmentation": [[3, 2, 11, 2, 11, 10, 3, 10]],
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 2,
                "bbox": [8, 1, 10, 10],
                "area": 100,
                "segmentation": [[8, 1, 18, 1, 18, 11, 8, 11]],
                "iscrowd": 0,
            },
        ],
    }
    coco_json = tmp_path / "coco.json"
    coco_json.write_text(json.dumps(coco_payload), encoding="utf-8")

    classes_payload = [
        {"name": "Fenster", "name_en": "window"},
        {"name": "Fassadenplatte", "name_en": "facade panel"},
        {"name": "Dachziegel", "name_en": "roof tile"},
    ]
    classes_json = tmp_path / "classes.json"
    classes_json.write_text(json.dumps(classes_payload), encoding="utf-8")

    images_payload = [
        {
            "image_name": first_image_name,
            "image_path": f"images/{first_image_name}",
            "gt_class": "window",
            "gt_class_de": "Fenster",
        },
        {
            "image_name": second_image_name,
            "image_path": f"images/{second_image_name}",
            "gt_class": "facade panel",
            "gt_class_de": "Fassadenplatte",
        },
    ]
    images_json = tmp_path / "images.json"
    images_json.write_text(json.dumps(images_payload), encoding="utf-8")

    env_file = tmp_path / ".env.test"
    env_file.write_text(
        "WANDB_API_KEY=pytest-wandb-key\nOPENROUTER_API_KEY=pytest-openrouter-key\n",
        encoding="utf-8",
    )

    return EvaluationFiles(
        env_file=env_file,
        coco_json=coco_json,
        classes_json=classes_json,
        images_json=images_json,
        first_image_name=first_image_name,
        second_image_name=second_image_name,
    )


@pytest.fixture
def openrouter_client_factory():
    def factory(*response_payloads: dict[str, Any]) -> RecordingOpenRouterClient:
        return RecordingOpenRouterClient(response_payloads)

    return factory


@pytest.fixture
def stub_external_reporting(monkeypatch: pytest.MonkeyPatch) -> None:
    import openrouter_ap_utils
    import openrouter_counting_utils
    import zero_shot_classification

    monkeypatch.setattr(
        openrouter_counting_utils,
        "create_wandb_run",
        lambda **_kwargs: StubWandbRun(),
    )
    monkeypatch.setattr(
        openrouter_counting_utils,
        "build_per_image_table",
        lambda: StubWandbTable(),
    )
    monkeypatch.setattr(
        openrouter_counting_utils,
        "dataframe_to_wandb_table",
        lambda _dataframe: StubWandbTable(),
    )
    monkeypatch.setattr(
        openrouter_counting_utils,
        "log_wandb_output_artifact",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        openrouter_counting_utils.wandb,
        "Image",
        lambda *_args, **_kwargs: object(),
    )

    monkeypatch.setattr(
        openrouter_ap_utils,
        "create_ap_wandb_run",
        lambda **_kwargs: StubWandbRun(),
    )
    monkeypatch.setattr(
        openrouter_ap_utils,
        "build_ap_wandb_tables",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(
        openrouter_ap_utils,
        "log_wandb_output_artifact",
        lambda *_args, **_kwargs: None,
    )

    monkeypatch.setattr(
        zero_shot_classification,
        "create_classification_wandb_run",
        lambda **_kwargs: StubWandbRun(),
    )
    monkeypatch.setattr(
        zero_shot_classification,
        "dataframe_to_wandb_table",
        lambda _dataframe: StubWandbTable(),
    )
    monkeypatch.setattr(
        zero_shot_classification,
        "log_wandb_output_artifact",
        lambda *_args, **_kwargs: None,
    )


def normalize_openrouter_request(request: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(request)
    image_contracts: list[dict[str, Any]] = []
    prompts: list[str] = []
    for message in normalized.get("messages", []):
        for content_item in message.get("content", []):
            if content_item.get("type") == "text":
                prompts.append(str(content_item["text"]))
            if content_item.get("type") != "image_url":
                continue
            data_url = content_item["image_url"]["url"]
            header, encoded = data_url.split(",", 1)
            media_type = header.removeprefix("data:").split(";", 1)[0]
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                decoded_image = image.convert("RGB")
                image_contract = {
                    "kind": "embedded_image",
                    "media_type": media_type,
                    "mode": decoded_image.mode,
                    "size": list(decoded_image.size),
                    "pixel_sha256": hashlib.sha256(decoded_image.tobytes()).hexdigest(),
                }
                content_item["image_url"]["url"] = image_contract
                image_contracts.append(image_contract)

    response_format = normalized["response_format"]
    response_schema = response_format["json_schema"]
    canonical_request = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    canonical_schema = json.dumps(
        response_format,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "model": normalized["model"],
        "temperature": normalized["temperature"],
        "reasoning_effort": normalized["extra_body"]["reasoning"]["effort"],
        "prompts": prompts,
        "images": image_contracts,
        "response_format_type": response_format["type"],
        "response_schema_name": response_schema["name"],
        "response_schema_sha256": hashlib.sha256(canonical_schema.encode("utf-8")).hexdigest(),
        "request_sha256": hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
    }


def assert_matches_expected_json(actual: Any, relative_path: str) -> None:
    expected_path = Path(__file__).parent / "expected" / relative_path
    if not expected_path.exists():
        pytest.fail(
            f"Missing stored expected contract: {expected_path}\n"
            f"Reviewed content to add:\n{json.dumps(actual, ensure_ascii=False, indent=2)}"
        )
    with expected_path.open("r", encoding="utf-8") as handle:
        expected = json.load(handle)
    assert actual == expected, f"Stored expected contract differs: {expected_path}"
