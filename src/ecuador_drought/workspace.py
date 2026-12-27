"""Locate project files from a notebook kernel."""

import os
import tomllib
from pathlib import Path


def project_root():
    """Find the checkout from the root or any nested notebook directory."""
    current = Path.cwd()
    for candidate in (current, *current.parents):
        if (candidate / "config/study.toml").is_file():
            return candidate
    raise FileNotFoundError("Start the kernel in the study checkout or its notebooks directory.")


def read_study(root):
    """Read the published choices shared by the notebooks."""
    with (root / "config/study.toml").open("rb") as file:
        study = tomllib.load(file)
    models = root / "config/models.toml"
    if models.is_file():
        with models.open("rb") as file:
            study.update(tomllib.load(file))
    return study


def outputs_dir(root):
    """Resolve the usual output folder or one supplied by the caller."""
    path = Path(os.environ.get("ECUADOR_DROUGHT_OUTPUT_DIR", "outputs"))
    return root / path


def study_version():
    """Select the calendar branch used by the notebook sequence."""
    version = os.environ.get("ECUADOR_DROUGHT_STUDY_VERSION", "corrected")
    if version not in {"corrected", "historical"}:
        raise ValueError("Choose corrected or historical study dates.")
    return version


def study_outputs(root, version):
    """Locate study outputs for the selected calendar."""
    override = os.environ.get("ECUADOR_DROUGHT_STUDY_OUTPUT_DIR")
    if override:
        return root / Path(override)
    output = outputs_dir(root)
    return output / "corrected" if version == "corrected" else output


def article_output(root, relative="."):
    """Resolve a writable path for article files, always apart from the study outputs."""
    base = outputs_dir(root).resolve()
    target = (base / relative).resolve()
    study = study_outputs(root, study_version()).resolve()
    if not target.is_relative_to(base) or target.is_relative_to(study):
        raise ValueError(f"Article files must stay in the output folder, outside the study outputs: {relative}")
    return target
