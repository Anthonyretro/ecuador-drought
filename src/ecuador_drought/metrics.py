"""Error and skill measures used in the manuscript."""

import numpy as np

from .predictions import CONFIG


def score_forecasts(errors, reference):
    """Pool cases within each configuration, then average across configurations."""
    keys = ["regime", *CONFIG]
    mse = errors.groupby([*keys, "model"], observed=True)["sq_error"].mean().unstack("model")
    if reference not in mse or mse.isna().any().any():
        raise ValueError("The skill comparison requires the same configurations for every model.")
    if (mse[reference] <= 0).any():
        raise ValueError("Skill scores require positive reference error in each configuration.")
    by_regime = mse.groupby(level="regime", sort=True, observed=True)
    rmse = by_regime.aggregate(lambda values: np.sqrt(values).mean())
    skill = (1 - mse.div(mse[reference], axis=0)).groupby(level="regime", observed=True).mean()
    grouped = errors.groupby(["regime", "model"], observed=True)
    result = grouped.agg(
        mae=("error", lambda values: values.abs().mean()),
        bias=("error", "mean"),
        cases=("error", "size"),
        months=("target_date", "nunique"),
    )
    result["rmse"] = rmse.stack()
    result["skill"] = skill.stack()
    return result.reset_index()


def overall_rmse(errors):
    """Compute the canonical test error, with equal weight per configuration."""
    mse = errors.groupby(["model", *CONFIG], observed=True)["sq_error"].mean()
    return mse.pow(0.5).groupby(level="model", observed=True).mean()


def memory_share(scores):
    """Return the percentage of stacking skill explained by damped persistence."""
    partial = scores.loc[scores["regime"].eq("partial")].set_index("model")["skill"]
    return 100 * partial["damped_persistence"] / partial["stacking"]
