"""Validate chronological forecast records and pair cases across models."""

import numpy as np
import pandas as pd


CONFIG = ["index", "scale", "lead"]
CASE = CONFIG + ["region", "issue_date", "target_date", "partition"]
PREDICTION_KEY = ["protocol", "variant", "model", *CASE]
COLUMNS = PREDICTION_KEY + ["observed", "predicted"]
BASELINES = ("climatology", "persistence", "damped_persistence")


def validate_predictions(frame):
    """Return a typed copy using the fixed identity of a monthly forecast."""
    missing = sorted(set(COLUMNS) - set(frame))
    if missing:
        raise ValueError(f"Missing forecast fields: {', '.join(missing)}")
    result = frame.loc[:, COLUMNS].copy()
    if result.empty or result.isna().any().any():
        raise ValueError("Forecast records must be non-empty and complete.")
    for column in ("issue_date", "target_date"):
        result[column] = pd.to_datetime(result[column], errors="raise")
        if not result[column].dt.is_month_start.all():
            raise ValueError(f"{column} must identify the first day of a month.")
    numeric = result[["scale", "lead", "observed", "predicted"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Forecast records contain non-finite numbers.")
    periods = numeric[["scale", "lead"]]
    if (periods < 1).any().any() or (periods % 1 != 0).any().any():
        raise ValueError("Scale and lead must be positive whole months.")
    result[["scale", "lead"]] = periods.astype(int)
    result[["observed", "predicted"]] = numeric[["observed", "predicted"]].astype(float)
    issue = result["issue_date"].dt
    target = result["target_date"].dt
    lag = (target.year - issue.year) * 12 + target.month - issue.month
    if not lag.eq(result["lead"]).all():
        raise ValueError("The target month must equal the issue month plus the lead.")
    if result.duplicated(PREDICTION_KEY).any():
        raise ValueError("Forecast identities must be unique.")
    return result


def paired_errors(frame, *, target_tolerance=0.0):
    """Check common support and compute errors against one observed target per case."""
    if any(frame[key].nunique() != 1 for key in ("protocol", "variant", "partition")):
        raise ValueError("Select exactly one protocol, variant and partition.")
    absent = set(BASELINES) - set(frame["model"])
    if absent:
        raise ValueError(f"Baselines missing from the comparison: {', '.join(sorted(absent))}")
    truth = frame.loc[frame["model"].eq("climatology"), [*CASE, "observed"]]
    if frame.groupby("model", observed=True).size().ne(len(truth)).any():
        raise ValueError("Models have different case counts.")
    table = frame.merge(
        truth.rename(columns={"observed": "reference_observed"}),
        on=CASE, how="left", validate="many_to_one",
    )
    gap = (table["observed"] - table["reference_observed"]).abs()
    if gap.isna().any() or (gap > target_tolerance).any():
        raise ValueError("Models disagree on the case keys or observed targets.")
    table["error"] = table["predicted"] - table["reference_observed"]
    table["sq_error"] = table["error"].pow(2)
    table["regime"] = np.where(table["scale"] > table["lead"], "partial", "none")
    return table
