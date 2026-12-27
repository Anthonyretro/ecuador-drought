"""Empirical forecast distributions from selection-period residuals."""

import numpy as np
import pandas as pd

from .regional_evaluation import REGIONAL_CELL


def residual_forecasts(selection, test):
    """Add past cell residuals to each held-out prediction on the original index scale."""
    if selection["target_date"].max() >= test["issue_date"].min():
        raise ValueError("Calibration outcomes must precede the first test issue.")
    calibration = selection.assign(residual=selection["observed"] - selection["predicted"])
    residuals = calibration.groupby(REGIONAL_CELL, observed=True)["residual"]
    if not residuals.size().eq(61).all():
        raise ValueError("Every candidate cell needs 61 calibration outcomes.")
    panels = {key: values.to_numpy() for key, values in residuals}
    forecasts = []
    for key, frame in test.groupby(REGIONAL_CELL, observed=True):
        errors = panels[key]
        distribution = frame["predicted"].to_numpy()[:, None] + errors
        observed = frame["observed"].to_numpy()[:, None]
        dispersion = np.abs(errors[:, None] - errors).mean() / 2
        crps = np.abs(distribution - observed).mean(axis=1) - dispersion
        if crps.min() < -1e-9:
            raise ValueError(f"Negative CRPS in {key}.")
        table = frame.assign(crps=crps, calibration_cases=len(errors))
        for level in (80, 95):
            tail = (100 - level) / 2
            lower, upper = np.percentile(distribution, [tail, 100 - tail], axis=1)
            table[f"lower_{level}"] = lower
            table[f"upper_{level}"] = upper
            table[f"coverage_{level}"] = table["observed"].between(lower, upper)
            table[f"width_{level}"] = upper - lower
        for threshold, suffix in ((-1.0, "1_0"), (-1.5, "1_5"), (-2.0, "2_0")):
            event = observed[:, 0] <= threshold
            probability = (distribution <= threshold).mean(axis=1)
            table[f"probability_le_{suffix}"] = probability
            if threshold > -2.0:
                table[f"brier_{suffix}"] = (probability - event) ** 2
        table["observed_le_2_0"] = table["observed"].le(-2.0)
        forecasts.append(table)
    results = pd.concat(forecasts, ignore_index=True)
    if len(results) != 43_200:
        raise ValueError("Test probability support must contain 720 cells of 60 months.")
    return calibration, results


def probability_scores(forecasts, groups):
    """Pool balanced forecast cases and report extreme event support separately."""
    return forecasts.groupby(groups, observed=True).agg(
        cases=("crps", "size"), months=("target_date", "nunique"),
        crps=("crps", "mean"), coverage_80=("coverage_80", "mean"), coverage_95=("coverage_95", "mean"),
        width_80=("width_80", "mean"), width_95=("width_95", "mean"),
        brier_1_0=("brier_1_0", "mean"), brier_1_5=("brier_1_5", "mean"),
        observed_le_2_0=("observed_le_2_0", "sum"),
        minimum_calibration_cases=("calibration_cases", "min"),
        maximum_calibration_cases=("calibration_cases", "max"),
    ).reset_index()
