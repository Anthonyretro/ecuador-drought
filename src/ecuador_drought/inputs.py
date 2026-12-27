"""Check local input files against the version used in the study."""

import csv
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as parquet


def _read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _inspect(path, entry):
    columns, rows = entry.get("columns", []), entry.get("rows")
    if entry["format"] == "parquet":
        metadata = parquet.ParquetFile(path)
        fields = metadata.schema_arrow.names
        count = metadata.metadata.num_rows
    elif entry["format"] == "csv" and (columns or rows is not None):
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            fields = next(reader, [])
            count = sum(1 for row in reader if row) if rows is not None else None
    else:
        return []
    failures = []
    missing = set(columns) - set(fields)
    if missing:
        failures.append(f"columns missing: {', '.join(sorted(missing))}")
    if rows is not None and count != rows:
        failures.append(f"expected {rows} rows, found {count}")
    return failures


def input_path(root, key):
    """Locate one input in the data directory without opening it."""
    entry = _read_json(root / "data/input_manifest.json")["inputs"][key]
    mapping = os.environ.get("ECUADOR_DROUGHT_INPUT_MAP")
    locations = _read_json(root / Path(mapping)) if mapping else {}
    folder = root / Path(os.environ.get("ECUADOR_DROUGHT_DATA_DIR", "data"))
    return folder / locations.get(key, entry["path"])


def require_inputs(root, route, *, data_root=None, location_file=None):
    """Return paths for the requested route, or report all invalid inputs together."""
    manifest = _read_json(root / "data/input_manifest.json")
    if route not in manifest["routes"]:
        raise ValueError(f"Unknown input route: {route}")
    if data_root is None:
        data_root = root / Path(os.environ.get("ECUADOR_DROUGHT_DATA_DIR", "data"))
    mapping = location_file or os.environ.get("ECUADOR_DROUGHT_INPUT_MAP")
    locations = _read_json(root / Path(mapping)) if mapping else {}
    paths, problems = {}, []
    for key in manifest["routes"][route]:
        entry = manifest["inputs"][key]
        path = Path(data_root) / locations.get(key, entry["path"])
        if not path.is_file():
            problems.append(f"{key}: missing {entry['path']}")
            continue
        try:
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if digest != entry["sha256"]:
                problems.append(f"{key}: SHA-256 does not match the study copy")
                continue
            failures = _inspect(path, entry)
        except (OSError, ValueError) as error:
            problems.append(f"{key}: unreadable input ({type(error).__name__})")
            continue
        problems.extend(f"{key}: {failure}" for failure in failures)
        paths[key] = path
    if problems:
        raise ValueError("Input verification failed:\n" + "\n".join(problems))
    return paths
