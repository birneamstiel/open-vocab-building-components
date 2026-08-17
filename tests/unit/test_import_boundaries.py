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
        "reuse_eval",
        "reuse_eval.providers",
        "reuse_eval.cli.detection",
        "reuse_eval.cli.counting",
        "reuse_eval.cli.classification",
        "reuse_eval.providers.openrouter.detection",
        "reuse_eval.providers.gemini.detection",
        "reuse_eval.providers.sam3.detection",
        "reuse_eval.providers.yoloe.detection",
        "reuse_eval.providers.siglip2.classification",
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
import reuse_eval.providers

loaded = sorted(
    name
    for name in sys.modules
    if name.startswith('reuse_eval.providers.')
    and name != 'reuse_eval.providers.registry'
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
