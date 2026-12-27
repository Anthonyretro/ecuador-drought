"""Assemble the base-model forecasts for each evaluation protocol."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .baselines import fit_baselines
from .checkpoints import file_digest
from .ensembles import MODELS
from .lstm import fit_lstm
from .predictions import CASE, PREDICTION_KEY, validate_predictions
from .regional_ridge import fit_regional_ridge
from .trees import fit_tree_models


def _inputs(root, prepared):
    return {
        "predictors": prepared / "forecast_inputs_12.parquet",
        "regional": prepared / "regional_indices.parquet",
        "climate": prepared / "climate_indices.parquet",
        "study": root / "config/study.toml",
        "models": root / "config/models.toml",
    }


def benchmark_step():
    """Use the fitted-model environment first, followed by the comparison environment."""
    step = os.environ.get("ECUADOR_DROUGHT_BENCHMARK_STEP", "fit")
    if step not in {"fit", "compare"}:
        raise ValueError("Choose fit or compare for ECUADOR_DROUGHT_BENCHMARK_STEP.")
    return step


def _write_family_forecasts(frame, path):
    """Keep identical verified model inputs stable across downstream diagnostics."""
    if path.is_file():
        try:
            previous = validate_predictions(pd.read_parquet(path))
        except (ValueError, OSError):
            previous = None
        if previous is not None:
            before = previous.set_index(PREDICTION_KEY).sort_index()
            after = frame.set_index(PREDICTION_KEY).sort_index()
            if before.equals(after):
                return
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)


def fit_base_forecasts(root, prepared, output, config, protocol, variant, *, sarima_threads=8, model_threads=2):
    """Fit or resume all model families and validate the complete protocol."""
    from .sarima import fit_sarima_protocol

    out = output / protocol
    out.mkdir(parents=True, exist_ok=True)
    inputs = _inputs(root, prepared)
    table = pd.read_parquet(inputs["predictors"])
    simple, damping = fit_baselines(table, config, protocol, variant)
    damping.to_csv(out / "damping.csv", index=False)
    frames = [simple]
    provenance = {}
    for family in MODELS:
        if family == "sarima":
            frame, details, receipt = fit_sarima_protocol(
                root, prepared, output, config, protocol, variant, threads=sarima_threads,
            )
        elif family == "lstm":
            frame, details, receipt = fit_lstm(
                root, prepared, output, config, protocol, variant, threads=model_threads,
            )
        else:
            frame, details, receipt = fit_tree_models(
                root, prepared, output, config, protocol, variant, family, threads=model_threads,
            )
        frames.append(frame)
        _write_family_forecasts(frame, out / f"{family}_predictions.parquet")
        details.to_parquet(out / f"{family}_fits.parquet", index=False)
        provenance[family] = receipt
    if protocol == "confirmatory":
        presets = pd.read_csv(root / "config/regional_ridge_parameters.csv")
        frames.append(fit_regional_ridge(table, presets, config, variant))
    predictions = validate_predictions(pd.concat(frames, ignore_index=True))
    forecast_cases = predictions.loc[predictions["model"].eq("climatology"), CASE].set_index(CASE).sort_index().index
    for name, model in predictions.groupby("model", sort=False):
        keys = model.set_index(CASE).sort_index().index
        if not keys.equals(forecast_cases):
            raise ValueError(f"The forecast support of {name} differs from climatology.")
    prediction_path = out / "base_predictions.parquet"
    predictions.to_parquet(prediction_path, index=False)
    record = {
        "protocol": protocol, "variant": variant, "families": provenance,
        "inputs": {name: file_digest(path) for name, path in inputs.items()},
        "forecasts": file_digest(prediction_path), "damping": file_digest(out / "damping.csv"),
    }
    (out / "fit_provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return predictions


def read_base_forecasts(root, prepared, output, protocol, variant):
    """Verify the private handoff before scoring with the comparison environment."""
    out = output / protocol
    report = out / "fit_provenance.json"
    if not report.is_file():
        raise FileNotFoundError("Run the fit step of this notebook before running compare.")
    record = json.loads(report.read_text(encoding="utf-8"))
    inputs = {name: file_digest(path) for name, path in _inputs(root, prepared).items()}
    predictions = out / "base_predictions.parquet"
    if record["protocol"] != protocol or record["variant"] != variant or record["inputs"] != inputs:
        raise ValueError("The prepared inputs or forecast protocol changed after fitting.")
    if record["forecasts"] != file_digest(predictions) or record["damping"] != file_digest(out / "damping.csv"):
        raise ValueError("The fitted forecast handoff changed before the comparison.")
    return validate_predictions(pd.read_parquet(predictions))
