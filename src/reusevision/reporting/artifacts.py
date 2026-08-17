"""Stable local run directories and artifact writers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def safe_stem(value: str) -> str:
    normalized = "".join(
        character if character.isalnum() or character in ("-", "_", ".") else "_"
        for character in value
    ).strip("_")
    return normalized or "run"


def make_run_dir(output_root: str | Path, run_name: str | None = None) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    suffix = f"_{safe_stem(run_name)}" if run_name else ""
    run_dir = Path(output_root).expanduser().resolve() / f"{timestamp}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=_json_default)
    return target


def append_jsonl(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=_json_default) + "\n")
    return target


def write_dataframe(path: str | Path, dataframe: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(target, index=False)
    return target


@dataclass(frozen=True)
class RunArtifacts:
    """Common paths for a task evaluation run.

    Tasks may use only the paths relevant to their existing output contract.
    """

    run_dir: Path
    config: Path
    summary: Path
    per_image: Path
    per_class: Path
    details: Path
    predictions: Path
    visualizations: Path

    @classmethod
    def create(cls, output_root: str | Path, run_name: str | None = None) -> "RunArtifacts":
        run_dir = make_run_dir(output_root, run_name)
        return cls(
            run_dir=run_dir,
            config=run_dir / "config.json",
            summary=run_dir / "summary.json",
            per_image=run_dir / "per_image.csv",
            per_class=run_dir / "per_class.csv",
            details=run_dir / "per_image_details.jsonl",
            predictions=run_dir / "predictions.json",
            visualizations=run_dir / "visualizations",
        )

    def manifest(self) -> Mapping[str, str]:
        return {
            field: str(getattr(self, field))
            for field in (
                "run_dir",
                "config",
                "summary",
                "per_image",
                "per_class",
                "details",
                "predictions",
                "visualizations",
            )
        }

