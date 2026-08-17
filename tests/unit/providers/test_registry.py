from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from reusevision.domain import (
    Capability,
    ProviderCapabilities,
    ProviderConfigurationError,
    UnknownProviderError,
    UnsupportedCapabilityError,
)
from reusevision.providers import registry


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (" OpenRouter ", "openrouter"),
        ("OR", "openrouter"),
        ("native-gemini", "gemini"),
        ("SAM", "sam3"),
        ("yolo-e", "yoloe"),
        ("siglip", "siglip2"),
    ],
)
def test_provider_names_are_normalized_before_lookup(value: str, expected: str) -> None:
    assert registry.normalize_provider_name(value) == expected
    assert registry.get_provider_spec(value).name == expected


def test_unknown_provider_error_lists_the_canonical_choices() -> None:
    with pytest.raises(UnknownProviderError) as error:
        registry.get_provider_spec("not-a-provider")

    message = str(error.value)
    assert "not-a-provider" in message
    assert all(name in message for name in registry.list_providers())


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        (Capability.DETECTION_BOXES, ("openrouter", "gemini", "sam3", "yoloe")),
        ("segm", ("openrouter", "gemini", "sam3", "yoloe")),
        ("counting", ("openrouter",)),
        ("classification", ("openrouter", "siglip2")),
    ],
)
def test_provider_listing_is_filtered_by_capability(
    capability: Capability | str, expected: tuple[str, ...]
) -> None:
    assert registry.list_providers(capability) == expected


def test_unsupported_capability_fails_before_any_provider_module_is_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_import(_module_name: str) -> object:
        raise AssertionError("unsupported capability attempted a concrete import")

    monkeypatch.setattr(registry, "import_module", unexpected_import)

    with pytest.raises(UnsupportedCapabilityError, match="sam3.*direct_count"):
        registry.create_count_provider("sam3", model_name="unused")


def test_create_provider_enforces_the_exact_requested_detection_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boxes_only = registry.ProviderSpec(
        name="boxes-only",
        capabilities=ProviderCapabilities(detection_boxes=True),
        detection_factory="test.fake:Factory",
    )
    monkeypatch.setitem(registry._PROVIDERS, "boxes-only", boxes_only)
    monkeypatch.setattr(
        registry,
        "import_module",
        lambda _module_name: pytest.fail(
            "mask capability must be rejected before importing its factory"
        ),
    )

    with pytest.raises(UnsupportedCapabilityError, match="detection_masks"):
        registry.create_provider("boxes-only", Capability.DETECTION_MASKS)


def test_only_the_selected_factory_is_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    imported: list[str] = []
    constructed: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class FakeCountProvider:
        def __init__(self, *args: object, **kwargs: object) -> None:
            constructed.append((args, kwargs))

    def fake_import(module_name: str) -> object:
        imported.append(module_name)
        return SimpleNamespace(OpenRouterCountProvider=FakeCountProvider)

    monkeypatch.setattr(registry, "import_module", fake_import)

    provider = registry.create_count_provider(
        "openrouter",
        model_name=" example/model ",
        client="client",
        reasoning_effort="medium",
    )

    assert isinstance(provider, FakeCountProvider)
    assert imported == ["reusevision.providers.openrouter.counting"]
    assert constructed == [
        (
            ("example/model",),
            {
                "client": "client",
                "api_key": None,
                "reasoning_effort": "medium",
            },
        )
    ]


def test_remote_provider_requires_a_model_name() -> None:
    with pytest.raises(ProviderConfigurationError, match="model name.*openrouter"):
        registry.create_count_provider("openrouter", model_name=" ", client=object())


def test_registry_queries_do_not_import_concrete_or_heavy_provider_modules() -> None:
    script = """
import json
import sys
from reusevision.providers import get_provider_spec, list_providers, supports_capability

get_provider_spec("openrouter")
list_providers("detection")
supports_capability("siglip2", "classification")

forbidden = [
    "reusevision.providers.openrouter.client",
    "reusevision.providers.openrouter.detection",
    "reusevision.providers.gemini.client",
    "reusevision.providers.sam3.runtime",
    "reusevision.providers.yoloe.runtime",
    "reusevision.providers.siglip2.runtime",
    "openai",
    "google.genai",
    "torch",
    "transformers",
    "ultralytics",
]
print(json.dumps([name for name in forbidden if name in sys.modules]))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == []


def test_provider_package_has_no_task_or_reporting_imports() -> None:
    providers_root = Path(registry.__file__).resolve().parent
    forbidden_prefixes = (
        "reusevision.datasets",
        "reusevision.evaluation",
        "reusevision.reporting",
    )
    violations: list[str] = []

    for source_path in providers_root.rglob("*.py"):
        tree = ast.parse(
            source_path.read_text(encoding="utf-8"), filename=str(source_path)
        )
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            for name in names:
                if name.startswith(forbidden_prefixes):
                    violations.append(
                        f"{source_path.relative_to(providers_root)}: {name}"
                    )

    assert violations == []
