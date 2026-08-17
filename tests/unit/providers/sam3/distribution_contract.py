"""Reusable checks for a built or extracted upstream SAM3 distribution."""

from __future__ import annotations

from pathlib import Path

# These are the upstream modules imported by ``reusevision.providers.sam3.runtime``.
# Keeping the list here lets a wheel/source-distribution validation job inspect an
# extracted artifact without importing Torch, loading a model, or consulting a
# developer's repository checkout.
REQUIRED_SAM3_MODULE_PATHS = (
    Path("model_builder.py"),
    Path("eval/postprocessors.py"),
    Path("train/transforms/basic_for_api.py"),
    Path("train/data/sam3_image_dataset.py"),
    Path("train/data/collator.py"),
    Path("agent/helpers/mask_overlap_removal.py"),
    Path("model/box_ops.py"),
    Path("model/utils/misc.py"),
    Path("train/masks_ops.py"),
)


def assert_sam3_distribution_complete(extracted_root: str | Path) -> Path:
    """Assert that an extracted distribution contains every adapter dependency.

    ``extracted_root`` may be either the artifact extraction root (containing a
    ``sam3`` package directory) or that package directory itself. The returned
    path is the resolved package directory, which is useful to callers doing
    additional packaging checks.
    """

    root = Path(extracted_root)
    package_root = root / "sam3" if (root / "sam3").is_dir() else root
    missing = [
        relative_path
        for relative_path in REQUIRED_SAM3_MODULE_PATHS
        if not (package_root / relative_path).is_file()
    ]
    assert not missing, (
        f"Incomplete SAM3 distribution at {package_root}: missing adapter-required "
        f"modules: {', '.join(path.as_posix() for path in missing)}"
    )
    return package_root
