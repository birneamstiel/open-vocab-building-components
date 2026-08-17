from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd

from reusevision.reporting import (
    RunArtifacts,
    WandbReporter,
    append_jsonl,
    safe_stem,
    write_dataframe,
    write_json,
)


@dataclass(frozen=True)
class Payload:
    name: str
    path: Path


class FakeArtifact:
    def __init__(self, *, name: str, type: str) -> None:
        self.name = name
        self.type = type
        self.files: list[tuple[str, str]] = []

    def add_file(self, path: str, *, name: str) -> None:
        self.files.append((path, name))


class FakeTable:
    def __init__(self, *, dataframe: pd.DataFrame) -> None:
        self.dataframe = dataframe


class FakeRun:
    def __init__(self) -> None:
        self.summary: dict[str, Any] = {}
        self.logged: list[tuple[dict[str, Any], int | None]] = []
        self.artifacts: list[FakeArtifact] = []
        self.finished = False

    def log(self, payload: dict[str, Any], step: int | None = None) -> None:
        self.logged.append((payload, step))

    def log_artifact(self, artifact: FakeArtifact) -> None:
        self.artifacts.append(artifact)

    def finish(self) -> None:
        self.finished = True


class FakeWandb(ModuleType):
    Table = FakeTable
    Artifact = FakeArtifact

    def __init__(self, run: FakeRun) -> None:
        super().__init__("wandb")
        self.run = run
        self.login_calls: list[dict[str, Any]] = []
        self.init_calls: list[dict[str, Any]] = []

    def login(self, **kwargs: Any) -> None:
        self.login_calls.append(kwargs)

    def init(self, **kwargs: Any) -> FakeRun:
        self.init_calls.append(kwargs)
        return self.run


def test_local_artifact_writers_create_stable_files(tmp_path: Path) -> None:
    artifacts = RunArtifacts.create(tmp_path, "model/name with spaces")
    assert artifacts.run_dir.parent == tmp_path.resolve()
    assert artifacts.run_dir.name.endswith("_model_name_with_spaces")
    assert safe_stem(" /// ") == "run"

    write_json(artifacts.config, Payload("demo", Path("weights/model.pt")))
    append_jsonl(artifacts.details, {"image_id": 1})
    append_jsonl(artifacts.details, {"image_id": 2})
    write_dataframe(
        artifacts.per_image,
        pd.DataFrame([{"image_id": 1, "status": "ok"}]),
    )

    assert json.loads(artifacts.config.read_text(encoding="utf-8")) == {
        "name": "demo",
        "path": "weights/model.pt",
    }
    assert [
        json.loads(line)
        for line in artifacts.details.read_text(encoding="utf-8").splitlines()
    ] == [{"image_id": 1}, {"image_id": 2}]
    assert "image_id,status" in artifacts.per_image.read_text(encoding="utf-8")
    assert artifacts.manifest()["visualizations"].endswith("/visualizations")


def test_disabled_reporter_is_a_complete_noop(tmp_path: Path) -> None:
    reporter = WandbReporter.disabled()

    reporter.log({"value": 1})
    reporter.summary({"status": "ok"})
    reporter.log_dataframe("table", pd.DataFrame([{"value": 1}]))
    reporter.log_artifact(name="run", run_dir=tmp_path, paths=[])
    reporter.finish()

    assert reporter.enabled is False


def test_reporter_logs_namespaced_values_tables_and_relative_artifacts(
    tmp_path: Path,
) -> None:
    run = FakeRun()
    wandb = FakeWandb(run)
    reporter = WandbReporter(run, wandb)
    output = tmp_path / "summary.json"
    output.write_text("{}", encoding="utf-8")

    reporter.log({"accuracy": 0.75}, prefix="dataset", step=3)
    reporter.summary({"status": "ok", "images": 2}, prefix="dataset")
    reporter.log_dataframe("results", pd.DataFrame([{"value": 1}]))
    reporter.log_artifact(
        name="evaluation",
        run_dir=tmp_path,
        paths=[output, tmp_path / "missing.json"],
    )
    reporter.finish()

    assert run.logged[0] == ({"dataset/accuracy": 0.75}, 3)
    assert run.summary == {"dataset/status": "ok", "dataset/images": 2}
    assert isinstance(run.logged[1][0]["results"], FakeTable)
    assert run.artifacts[0].files == [(str(output), "summary.json")]
    assert run.finished is True


def test_reporter_start_uses_environment_without_real_wandb(
    monkeypatch,
    tmp_path: Path,
) -> None:
    run = FakeRun()
    wandb = FakeWandb(run)
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.setenv("WANDB_ENTITY", "test-entity")

    reporter = WandbReporter.start(
        project="test-project",
        run_dir=tmp_path,
        config={"task": "detection"},
        job_type="eval-one",
        tags=("test",),
    )

    assert reporter.enabled is True
    assert wandb.login_calls == [{"key": "test-key", "relogin": True}]
    assert wandb.init_calls[0]["project"] == "test-project"
    assert wandb.init_calls[0]["entity"] == "test-entity"
    assert wandb.init_calls[0]["tags"] == ["test"]
