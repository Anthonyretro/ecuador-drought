"""Read the published result tables and compare new runs with them."""

import io
import json

import numpy as np
import pandas as pd

from .checkpoints import file_digest


def results_index(root):
    """List the published tables with their checksum, number of rows and content."""
    return json.loads((root / "results/manifest.json").read_text(encoding="utf-8"))["files"]


def read_result(root, name):
    """Load one published table after checking its checksum and number of rows."""
    entry = results_index(root).get(name)
    path = root / "results" / name
    if entry is None or not path.is_file():
        raise FileNotFoundError(f"The published results do not include {name}.")
    if file_digest(path) != entry["sha256"]:
        raise ValueError(f"The published table {name} differs from its recorded checksum.")
    data = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if len(data) != entry["rows"]:
        raise ValueError(f"The published table {name} has {len(data)} rows instead of {entry['rows']}.")
    return data


def compare_with_published(root, name, data, tolerance=1e-9, ignore=()):
    """Return the largest numeric difference from a published table, or stop if the tables disagree."""
    published = read_result(root, name)
    if name.endswith(".csv"):
        # Write and read the new table once, so both sides store dates and missing values alike.
        data = pd.read_csv(io.StringIO(data.to_csv(index=False)))
    data = data.reset_index(drop=True)
    if list(data.columns) != list(published.columns) or len(data) != len(published):
        raise ValueError(f"The columns or rows of {name} differ from the published table.")
    largest = 0.0
    for column in published.columns.difference(ignore, sort=False):
        first, second = data[column], published[column]
        if pd.api.types.is_numeric_dtype(second) and not pd.api.types.is_bool_dtype(second):
            gap = (first.astype(float) - second.astype(float)).abs()
            matches = first.isna().eq(second.isna()).all() and not gap.gt(tolerance).any()
            largest = max(largest, float(np.nanmax(gap)) if gap.notna().any() else 0.0)
        else:
            matches = first.astype(object).where(first.notna(), "").astype(str).eq(
                second.astype(object).where(second.notna(), "").astype(str)).all()
        if not matches:
            raise ValueError(f"The column {column} of {name} differs from the published table.")
    return largest
