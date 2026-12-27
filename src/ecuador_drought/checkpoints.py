"""Save verified work one model fit at a time."""

import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_signature(paths, settings, packages):
    """Identify the data, configuration and runtime used to fit a model."""
    inputs = {name: file_digest(path) for name, path in sorted(paths.items())}
    versions = {}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            if name != "tensorflow":
                raise
            # Linux uses the CPU distribution of the same TensorFlow version.
            versions["tensorflow-cpu"] = version("tensorflow-cpu")
    record = {
        "inputs": inputs, "settings": settings,
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": versions,
    }
    payload = json.dumps(record, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest(), record


def load_checkpoint(folder, signature):
    data = folder / "predictions.parquet"
    meta = folder / "receipt.json"
    if not (data.is_file() and meta.is_file()):
        return None
    receipt = json.loads(meta.read_text(encoding="utf-8"))
    if receipt["signature"] != signature or receipt["data_sha256"] != file_digest(data):
        return None
    return pd.read_parquet(data), receipt["outcome"]


def save_checkpoint(folder, signature, frame, outcome):
    """Write the receipt only after the saved predictions are complete."""
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as name:
        staging = Path(name)
        data = staging / "predictions.parquet"
        meta = staging / "receipt.json"
        frame.to_parquet(data, index=False)
        receipt = {"signature": signature, "data_sha256": file_digest(data), "outcome": outcome}
        meta.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        data.replace(folder / data.name)
        meta.replace(folder / meta.name)
