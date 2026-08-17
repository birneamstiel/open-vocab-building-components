from __future__ import annotations

import json
import subprocess
import sys

import pytest

HEAVY_BACKEND_ROOTS = (
    "google.genai",
    "openai",
    "sam3",
    "torch",
    "transformers",
    "ultralytics",
    "wandb",
)


@pytest.mark.parametrize(
    "module_name",
    [
        "reusevision",
        "reusevision.providers",
        "reusevision.cli.detection",
        "reusevision.cli.counting",
        "reusevision.cli.classification",
        "reusevision.providers.openrouter.detection",
        "reusevision.providers.gemini.detection",
        "reusevision.providers.sam3.detection",
        "reusevision.providers.yoloe.detection",
        "reusevision.providers.siglip2.classification",
        "openrouter_ap",
        "openrouter_counting",
        "zero_shot_classification",
    ],
)
def test_import_does_not_initialize_optional_backend_sdks(module_name: str) -> None:
    script = f"""
import importlib
import json
import sys

importlib.import_module({module_name!r})
roots = {HEAVY_BACKEND_ROOTS!r}
loaded = [
    root
    for root in roots
    if root in sys.modules or any(name.startswith(root + '.') for name in sys.modules)
]
print(json.dumps(loaded))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == []


def test_provider_registry_import_is_adapter_lazy() -> None:
    script = """
import json
import sys
import reusevision.providers

loaded = sorted(
    name
    for name in sys.modules
    if name.startswith('reusevision.providers.')
    and name != 'reusevision.providers.registry'
)
print(json.dumps(loaded))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == []
