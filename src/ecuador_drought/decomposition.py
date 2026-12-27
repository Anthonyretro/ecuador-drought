"""Decompose global benchmark skill against nested reference forecasts."""

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from .baselines import training_calendar
from .inference import _dm_hac, _monthly_matrices
from .metrics import score_forecasts
from .predictions import CASE, CONFIG, paired_errors, validate_predictions


LEVELS = [
    (0, "climatology", None),
    (1, "damped_persistence", "climatology"),
    (2, "seasonal_memory", "damped_persistence"),
    (3, "regional_climate_ridge", "seasonal_memory"),
    *[(4, model, "regional_climate_ridge") for model in ("lightgbm", "lstm", "stacking")],
]
ANNUAL_PAIRS = [
    ("stacking", "damped_persistence", "none"),
    ("stacking", "damped_persistence", "partial"),
    ("lightgbm", "damped_persistence", "none"),
    ("lightgbm", "damped_persistence", "partial"),
    ("lightgbm", "climatology", "none"),
    ("regional_climate_ridge", "lightgbm", "none"),
]
DIAGNOSTIC_MODELS = ("damped_persistence", "lightgbm", "stacking", "regional_climate_ridge")


def fit_nested_references(predictors, damping, config, variant):
    """Fit seasonal residuals and a climate ridge on each global training series."""
    settings = config["decomposition"]
    alphas = np.logspace(
        settings["ridge_start_exponent"], settings["ridge_end_exponent"], settings["ridge_candidates"],
    )
    season = ["target_month_sin", "target_month_cos"]
    climate = [name for name in predictors if name.startswith("climate_")]
    features = ["target_lag_00", "target_lag_01", "target_lag_02", "one_month_lag_00", *season, *climate]
    if len(climate) != 96:
        raise ValueError("The decomposition requires the 96 issue-date climate features.")
    group = [*CONFIG, "region"]
    rho = damping.set_index(["partition", *group])["rho"]
    calendar = training_calendar(config, "global")
    frames, fits = [], []
    for key, series in predictors.groupby(group, observed=True):
        _, scale, lead, _ = key
        series = series.sort_values("target_date")
        blocks = calendar.loc[calendar["scale"].eq(scale) & calendar["lead"].eq(lead)]
        for block in blocks.itertuples(index=False):
            train = series.loc[series["target_date"].le(block.last_training_target)]
            evaluate = series.loc[series["partition"].eq(block.partition)]
            memory = rho.loc[(block.partition, *key)]
            residual = train["target"] - memory * train["target_lag_00"]
            seasonal, *_ = np.linalg.lstsq(train[season], residual, rcond=None)
            ridge = RidgeCV(alphas=alphas).fit(train[features], train["target"])
            values = (
                memory * evaluate["target_lag_00"] + evaluate[season].to_numpy() @ seasonal,
                ridge.predict(evaluate[features]),
            )
            for name, predicted in zip(("seasonal_memory", "regional_climate_ridge"), values, strict=True):
                frames.append(evaluate[CASE].assign(
                    protocol="global", variant=variant, model=name, observed=evaluate["target"], predicted=predicted,
                ))
            fits.append(dict(zip(group, key, strict=True)) | {
                "partition": block.partition, "fit_end": block.last_training_target, "training_rows": len(train),
                "alpha": float(ridge.alpha_), "rho": memory, "sine": seasonal[0], "cosine": seasonal[1],
            })
    forecasts = validate_predictions(pd.concat(frames, ignore_index=True))
    return forecasts, pd.DataFrame(fits)


def _annual_uncertainty(test, config):
    options = config["decomposition"]
    reps, lag = options["annual_bootstrap_reps"], options["hac_lag"]
    random = np.random.default_rng(config["study"]["seed"])
    panels = {
        regime: _monthly_matrices(rows, config["study"]["regions"])
        for regime, rows in test.groupby("regime", observed=True)
    }
    rows = []
    for first, second, regime in ANNUAL_PAIRS:
        dates, matrices = panels[regime]
        years = np.unique(dates.year)
        if not np.all(np.bincount(np.searchsorted(years, dates.year)) == 12):
            raise ValueError("Annual resampling requires complete target years.")
        draw = random.integers(0, len(years), size=(reps, len(years)))
        weights = (draw[..., None] == np.arange(len(years))).sum(axis=1)
        points, samples, losses = [], [], []
        for name in (first, second):
            sums, counts = matrices[name]
            m = sums.reshape(len(years), 12, -1).sum(axis=1)
            n = counts.reshape(len(years), 12, -1).sum(axis=1)
            points.append(np.sqrt(m.sum(axis=0) / n.sum(axis=0)).mean())
            samples.append(np.sqrt((weights @ m) / (weights @ n)).mean(axis=1))
            losses.append(sums.sum(axis=1) / counts.sum(axis=1))
        delta = samples[0] - samples[1]
        lower, upper = np.quantile(delta, [0.025, 0.975])
        statistic, p = _dm_hac(losses[0] - losses[1], lag)
        rows.append({
            "model_a": first, "model_b": second, "regime": regime, "rmse_difference": points[0] - points[1],
            "ci95_low": lower, "ci95_high": upper, "fraction_draws_favoring_a": (delta < 0).mean(),
            "dm_statistic": statistic, "dm_p": p, "months": len(dates), "replicates": reps, "hac_lag": lag,
        })
    return pd.DataFrame(rows)


def decompose_test_skill(forecasts, config):
    """Compare nested references on held-out cases and quantify annual uncertainty."""
    test = paired_errors(
        forecasts.loc[forecasts["partition"].eq("test")],
        target_tolerance=config["confirmatory"]["target_tolerance"],
    )
    scores = score_forecasts(test, "climatology").set_index(["regime", "model"])
    rows = []
    for regime in ("none", "partial"):
        results = scores.loc[regime]
        for level, model, prior in LEVELS:
            rmse, skill = results.loc[model, ["rmse", "skill"]]
            rows.append({
                "regime": regime, "level": level, "model": model, "previous_model": prior, "rmse": rmse,
                "skill": skill, "rmse_gain": results.loc[prior, "rmse"] - rmse if prior else np.nan,
                "incremental_skill": skill - results.loc[prior, "skill"] if prior else np.nan,
                "memory_share": results.loc["damped_persistence", "skill"] / skill if level == 4 and skill > 0 else np.nan,
            })
    return pd.DataFrame(rows), _annual_uncertainty(test, config)


def global_diagnostics(test):
    """Summarize observed fraction, no-overlap skill and monthly standardized events."""
    frame = test.assign(observed_fraction=(test["scale"] - test["lead"]).clip(lower=0) / test["scale"])
    benchmark = frame.loc[~frame["model"].isin(["seasonal_memory", "regional_climate_ridge"])]
    fraction = score_forecasts(
        benchmark.drop(columns="regime").rename(columns={"observed_fraction": "regime"}), "climatology",
    ).rename(columns={"regime": "observed_fraction"})
    reduced = frame.loc[frame["model"].isin(DIAGNOSTIC_MODELS)].copy()
    seasons = ["DJF", "DJF", "MAM", "MAM", "MAM", "JJA", "JJA", "JJA", "SON", "SON", "SON", "DJF"]
    reduced["season"] = reduced["target_date"].dt.month.map(dict(enumerate(seasons, 1)))
    no_overlap = reduced.loc[reduced["regime"].eq("none")]
    diagnostics = []
    for field in ("region", "index", "scale", "season"):
        keys = [field, *[key for key in CONFIG if key != field]]
        mse = no_overlap.groupby([*keys, "model"], observed=True)["sq_error"].mean().unstack("model")
        reference = mse["damped_persistence"]
        skill = (1 - mse.div(reference.where(reference.gt(0)), axis=0)).groupby(level=field).mean()
        result = skill.stack().rename("skill_damped_persistence").reset_index()
        result["category"] = result.pop(field).astype("string")
        diagnostics.append(result.assign(dimension=field))
    events = []
    for threshold in (-1.0, -1.5, -2.0):
        observed = reduced["reference_observed"].le(threshold)
        predicted = reduced["predicted"].le(threshold)
        cases = reduced[["model", "regime"]].assign(
            hit=observed & predicted, miss=observed & ~predicted,
            false_alarm=~observed & predicted, correct_negative=~observed & ~predicted,
        )
        for subset in (cases, cases.assign(regime="all")):
            counts = subset.groupby(["regime", "model"], observed=True).sum()
            h, m, f, n = (counts[column] for column in ["hit", "miss", "false_alarm", "correct_negative"])
            hss_base = (h + m) * (m + n) + (h + f) * (f + n)
            counts["probability_of_detection"] = h / (h + m).replace(0, np.nan)
            counts["false_alarm_ratio"] = f / (h + f).replace(0, np.nan)
            counts["critical_success_index"] = h / (h + m + f).replace(0, np.nan)
            counts["heidke_skill_score"] = 2 * (h * n - f * m) / hss_base.replace(0, np.nan)
            events.append(counts.reset_index().assign(threshold=threshold))
    return fraction, pd.concat(diagnostics, ignore_index=True), pd.concat(events, ignore_index=True)
