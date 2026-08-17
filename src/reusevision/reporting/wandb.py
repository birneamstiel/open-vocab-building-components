"""Optional Weights & Biases reporting behind a small adapter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence


class WandbReporter:
    """Compose W&B with task evaluators without coupling metrics to the SDK."""

    def __init__(self, run: Any = None, wandb_module: Any = None) -> None:
        self.run = run
        self._wandb = wandb_module

    @property
    def enabled(self) -> bool:
        return self.run is not None

    @classmethod
    def disabled(cls) -> "WandbReporter":
        return cls()

    @classmethod
    def start(
        cls,
        *,
        project: str,
        run_dir: Path,
        config: Mapping[str, Any],
        job_type: str,
        tags: Sequence[str] = (),
        required: bool = True,
    ) -> "WandbReporter":
        key = os.environ.get("WANDB_API_KEY", "").strip()
        if not key:
            if required:
                raise RuntimeError("WANDB_API_KEY is not set.")
            return cls.disabled()
        import wandb

        wandb.login(key=key, relogin=True)
        run = wandb.init(
            project=project,
            entity=os.environ.get("WANDB_ENTITY", "").strip() or None,
            group=os.environ.get("WANDB_RUN_GROUP", "").strip() or None,
            job_type=job_type,
            name=run_dir.name,
            tags=list(tags),
            dir=str(run_dir),
            config=dict(config),
        )
        return cls(run, wandb)

    def log(self, values: Mapping[str, Any], *, prefix: str | None = None, step: int | None = None) -> None:
        if not self.enabled:
            return
        payload = {f"{prefix}/{key}" if prefix else key: value for key, value in values.items()}
        if payload:
            self.run.log(payload, step=step)

    def summary(self, values: Mapping[str, Any], *, prefix: str | None = None) -> None:
        if not self.enabled:
            return
        for key, value in values.items():
            self.run.summary[f"{prefix}/{key}" if prefix else key] = value

    def log_dataframe(self, key: str, dataframe: Any) -> None:
        if not self.enabled or dataframe is None or dataframe.empty:
            return
        normalized = dataframe.where(dataframe.notnull(), None).reset_index(drop=True)
        self.run.log({key: self._wandb.Table(dataframe=normalized)})

    def log_image(
        self,
        key: str,
        path: str | Path,
        *,
        caption: str | None = None,
    ) -> None:
        """Log one local image without exposing the W&B SDK to task CLIs."""

        if not self.enabled:
            return
        target = Path(path)
        if target.is_file():
            self.run.log({key: self._wandb.Image(str(target), caption=caption)})

    def log_records(
        self,
        key: str,
        *,
        columns: Sequence[str],
        records: Sequence[Mapping[str, Any]],
        image_columns: Sequence[str] = (),
        caption_column: str | None = None,
    ) -> None:
        """Log mapping rows as a table, optionally materializing image paths."""

        if not self.enabled or not records:
            return
        image_column_set = set(image_columns)
        table = self._wandb.Table(columns=list(columns))
        for record in records:
            caption_value = record.get(caption_column) if caption_column else None
            row: list[Any] = []
            for column in columns:
                value = record.get(column)
                if column in image_column_set and value:
                    image_path = Path(str(value))
                    value = (
                        self._wandb.Image(
                            str(image_path),
                            caption=str(caption_value) if caption_value is not None else None,
                        )
                        if image_path.is_file()
                        else None
                    )
                row.append(value)
            table.add_data(*row)
        self.run.log({key: table})

    def log_artifact(self, *, name: str, run_dir: Path, paths: Sequence[Path]) -> None:
        if not self.enabled:
            return
        artifact = self._wandb.Artifact(name=name, type="evaluation_outputs")
        has_files = False
        for path in paths:
            if path.exists() and path.is_file():
                artifact.add_file(str(path), name=path.relative_to(run_dir).as_posix())
                has_files = True
        if has_files:
            self.run.log_artifact(artifact)

    def finish(self) -> None:
        if self.enabled:
            self.run.finish()

    def __enter__(self) -> "WandbReporter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc is not None:
            self.summary({"status": "failed"})
        self.finish()
