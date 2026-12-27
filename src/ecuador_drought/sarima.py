"""Reestimate the two chronological SARIMA and SARIMAX protocols."""

from itertools import combinations
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ValueWarning
from threadpoolctl import threadpool_limits

from .checkpoints import load_checkpoint, run_signature, save_checkpoint
from .predictions import validate_predictions
from .preparation import SERIES_KEY, split_calendar


def regional_series(regional, scales):
    """Read the modelled scales into complete monthly time series."""
    selected = regional.loc[regional["scale"].isin(scales)]
    return {
        key: rows.set_index("month")["standardized"].dropna().sort_index().asfreq("MS")
        for key, rows in selected.groupby(SERIES_KEY, observed=True)
    }


def delayed_climate(climate, config):
    """Map each target month to the archived exogenous data seven months earlier."""
    source = climate.set_index("month")[config["sarima"]["exogenous_candidates"]].copy()
    source.index = source.index + pd.DateOffset(months=config["study"]["sarimax_target_lag"])
    return source


def _orders(row):
    return (int(row["ar"]), 0, int(row["ma"])), (int(row["seasonal_ar"]), 0, int(row["seasonal_ma"]), 12)


def _fit(series, order, cutoff, options, exogenous=None, columns=(), guard_months=12):
    """Fit up to the cutoff and enforce the archived forecast stability guard."""
    y = series.loc[:cutoff] if not columns else series.loc[exogenous.index.min():cutoff]
    train = exogenous.loc[y.index, list(columns)] if columns else None
    if columns:
        future_months = pd.date_range(cutoff + pd.offsets.MonthBegin(), periods=guard_months, freq="MS")
        future = exogenous.loc[future_months, list(columns)]
    else:
        future = None
    regular, seasonal = order
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = SARIMAX(
                y, exog=train, order=regular, seasonal_order=seasonal, trend="n",
                enforce_stationarity=True, enforce_invertibility=True, concentrate_scale=True,
            )
            result = model.fit(method="lbfgs", maxiter=options["fit_iterations"], disp=False)
            if not np.isfinite(result.aic) or result.mle_retvals.get("warnflag", 0) != 0:
                return None
            check = np.asarray(result.forecast(steps=guard_months, exog=future))
        except (np.linalg.LinAlgError, ValueError):
            return None
    if not np.isfinite(check).all() or np.abs(check).max() > options["absolute_guard"]:
        return None
    return result


def _best_exogenous(series, order, cutoff, options, exogenous, guard_months):
    candidates = options["exogenous_candidates"]
    best, selected, aic = None, (), np.inf
    for size in (1, 2):
        for columns in combinations(candidates, size):
            fit = _fit(series, order, cutoff, options, exogenous, columns, guard_months)
            if fit is not None and fit.aic < aic:
                best, selected, aic = fit, columns, float(fit.aic)
    return best, selected, (aic if best is not None else None)


def _walk(result, series, block, leads, exogenous=None, columns=()):
    """Update state with observations through issuance while holding coefficients fixed."""
    start, end = block["validation_start"], block["validation_end"]
    first = start - pd.DateOffset(months=max(leads))
    last = end - pd.DateOffset(months=min(leads))
    rows = []
    history_start = exogenous.index.min() if columns else None
    for issue in pd.date_range(first, last, freq="MS"):
        y = series.loc[history_start:issue]
        if columns:
            names = list(columns)
            updated = result.apply(endog=y, exog=exogenous.loc[y.index, names])
            future = pd.date_range(issue + pd.offsets.MonthBegin(), periods=max(leads), freq="MS")
            forecasts = updated.forecast(steps=max(leads), exog=exogenous.loc[future, names])
        else:
            forecasts = result.apply(endog=y).forecast(steps=max(leads))
        for lead in leads:
            target = issue + pd.DateOffset(months=lead)
            if start <= target <= end:
                rows.append({
                    "lead": lead, "issue_date": issue, "target_date": target, "partition": block["partition"],
                    "observed": series.at[target], "predicted": forecasts.loc[target],
                })
    return pd.DataFrame(rows)


def _rmse(rows):
    error = rows["predicted"] - rows["observed"]
    return float(np.sqrt(np.mean(error.to_numpy() ** 2)))


def _retry_state(fallback, series, cutoff, exogenous=None, columns=()):
    if columns:
        y = series.loc[exogenous.index.min():cutoff]
        return fallback.apply(endog=y, exog=exogenous.loc[y.index, list(columns)])
    return fallback.apply(endog=series.loc[:cutoff])


def _global(series, exogenous, blocks, orders, options, leads):
    validation = blocks.loc[blocks["partition"].ne("test")]
    first, test = validation.iloc[0], blocks.loc[blocks["partition"].eq("test")].iloc[0]
    order_cv, order_test = orders["validation"], orders["test"]
    boundary_cv, boundary_test = first["last_training_target"], test["last_training_target"]
    base_cv = _fit(series, order_cv, boundary_cv, options)
    base_test = _fit(series, order_test, boundary_test, options)
    if base_cv is None or base_test is None:
        raise RuntimeError("An inherited global SARIMA order failed the stability guard.")
    climate_cv, names_cv, aic_cv = _best_exogenous(series, order_cv, boundary_cv, options, exogenous, 12)
    climate_test, names_test, aic_test = _best_exogenous(series, order_test, boundary_test, options, exogenous, 12)
    base_rows, climate_rows = [], []
    for _, block in validation.iterrows():
        boundary = block["last_training_target"]
        use = base_cv if boundary == boundary_cv else _fit(series, order_cv, boundary, options)
        if use is None:
            use = _retry_state(base_cv, series, boundary)
        base_rows.append(_walk(use, series, block, leads))
        if names_cv:
            use = climate_cv if boundary == boundary_cv else _fit(series, order_cv, boundary, options, exogenous, names_cv)
            if use is None:
                use = _retry_state(climate_cv, series, boundary, exogenous, names_cv)
            climate_rows.append(_walk(use, series, block, leads, exogenous, names_cv))
    loss_base = _rmse(pd.concat(base_rows, ignore_index=True))
    loss_climate = _rmse(pd.concat(climate_rows, ignore_index=True)) if names_cv else None
    selected = loss_climate is not None and (loss_climate < loss_base or (loss_climate == loss_base and aic_cv < base_cv.aic))
    rows = climate_rows if selected else base_rows
    if selected and names_test:
        rows.append(_walk(climate_test, series, test, leads, exogenous, names_test))
    else:
        rows.append(_walk(base_test, series, test, leads))
    diagnostics = {
        "selected": "sarimax" if selected else "sarima",
        "validation_exogenous": list(names_cv), "test_exogenous": list(names_test),
        "sarima_validation_aic": float(base_cv.aic), "sarimax_validation_aic": aic_cv,
        "sarima_test_aic": float(base_test.aic), "sarimax_test_aic": aic_test,
        "sarima_selection_rmse": loss_base, "sarimax_selection_rmse": loss_climate,
    }
    return rows, diagnostics


def _confirmatory(series, exogenous, blocks, order, options, leads, lag):
    timing = blocks.copy()
    timing["last_training_target"] = timing[["last_training_target", "validation_start"]].apply(
        lambda row: min(row.iloc[0], row.iloc[1] - pd.DateOffset(months=max(leads))), axis=1,
    )
    early = timing.iloc[:2].copy()
    early.loc[early.index[1], "validation_end"] = pd.Timestamp(options["early_second_end"])
    first_cut = early.iloc[0]["last_training_target"]
    _, columns, aic = _best_exogenous(series, order, first_cut, options, exogenous, lag)
    base_losses, climate_losses = [], []
    for _, block in early.iterrows():
        cut = block["last_training_target"]
        base = _fit(series, order, cut, options)
        if base is not None:
            base_losses.append(_rmse(_walk(base, series, block, leads)))
        if columns:
            alternative = _fit(series, order, cut, options, exogenous, columns, lag)
            if alternative is not None:
                climate_losses.append(_rmse(_walk(alternative, series, block, leads, exogenous, columns)))
    loss_base = float(np.mean(base_losses)) if base_losses else None
    loss_climate = float(np.mean(climate_losses)) if climate_losses else None
    selected = loss_climate is not None and (loss_base is None or loss_climate < loss_base)
    used = columns if selected else ()
    rows = []
    for _, block in timing.iloc[2:].iterrows():
        cut = block["last_training_target"]
        fitted = _fit(series, order, cut, options, exogenous, used, lag if used else 12)
        if fitted is None:
            raise RuntimeError(f"The selected confirmatory model failed in {block['partition']}.")
        rows.append(_walk(fitted, series, block, leads, exogenous, used))
    diagnostics = {
        "selected": "sarimax" if selected else "sarima", "exogenous": list(columns), "sarimax_aic": aic,
        "sarima_selection_rmse": loss_base, "sarimax_selection_rmse": loss_climate,
    }
    return rows, diagnostics


def run_series(key, series, exogenous, presets, config, protocol, variant):
    """Regenerate the forecasts and decision record for one region and scale."""
    index, scale, region = key
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError(f"The SARIMA target series has missing months for {key}.")
    orders = {name: _orders(row) for name, row in presets.set_index("stage").iterrows()}
    options = config["sarima"]
    leads = config["study"]["leads"]
    calendar = split_calendar(config)
    blocks = calendar.loc[calendar["scale"].eq(scale)].reset_index(drop=True)
    lag = config["study"]["sarimax_target_lag"]
    try:
        if protocol == "global":
            rows, decision = _global(series, exogenous, blocks, orders, options, leads)
        elif protocol == "confirmatory":
            rows, decision = _confirmatory(series, exogenous, blocks, orders["all"], options, leads, lag)
        else:
            raise ValueError(f"Unknown SARIMA protocol: {protocol}")
    except RuntimeError as error:
        raise RuntimeError(f"{protocol}, {index}-{scale} {region}: {error}") from error
    predictions = validate_predictions(pd.concat(rows, ignore_index=True).assign(
        protocol=protocol, variant=variant, model="sarima", index=index, scale=scale, region=region,
    ))
    decision.update(index=index, scale=scale, region=region, protocol=protocol, variant=variant, climate_lag=lag)
    return predictions, decision


def fit_sarima_protocol(root, prepared, output, config, protocol, variant, *, units=None, threads=1, time_limit_seconds=None):
    """Run or resume selected region-scale fits using their exact provenance."""
    if not 1 <= threads <= 8:
        raise ValueError("Use between one and eight computational threads.")
    paths = {
        "regional": prepared / "regional_indices.parquet", "climate": prepared / "climate_indices.parquet",
        "orders": root / "config/sarima_orders.csv", "study": root / "config/study.toml",
        "algorithm": Path(__file__),
    }
    signature, provenance = run_signature(paths, {"protocol": protocol, "variant": variant, "threads": threads}, [
        "numpy", "pandas", "scipy", "statsmodels", "pyarrow",
    ])
    series = regional_series(pd.read_parquet(paths["regional"]), config["study"]["scales"])
    exogenous = delayed_climate(pd.read_parquet(paths["climate"]), config)
    orders = pd.read_csv(paths["orders"])
    orders = orders.loc[orders["protocol"].eq(protocol)]
    chosen = sorted(series) if units is None else units
    outcomes, predictions = [], []
    started = perf_counter()
    for key in chosen:
        index, scale, region = key
        folder = output / protocol / "sarima" / f"{index.lower()}-{scale}-{region.lower()}"
        done = load_checkpoint(folder, signature)
        if done is None:
            if time_limit_seconds is not None and perf_counter() - started >= time_limit_seconds:
                raise TimeoutError(f"Resume {protocol} from its saved units. The next region-scale fit is {key}.")
            kinds = orders.loc[orders["index"].eq(index) & orders["scale"].eq(scale) & orders["region"].eq(region)]
            start = perf_counter()
            with threadpool_limits(limits=threads), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="No frequency information was provided", category=ValueWarning)
                forecast, outcome = run_series(key, series[key], exogenous, kinds, config, protocol, variant)
            outcome["fit_seconds"] = round(perf_counter() - start, 3)
            save_checkpoint(folder, signature, forecast, outcome)
            print(f"{protocol} {index}-{scale} {region} completed in {outcome['fit_seconds']:.2f} seconds.", flush=True)
        else:
            forecast, outcome = done
        predictions.append(forecast)
        outcomes.append(outcome)
    return validate_predictions(pd.concat(predictions, ignore_index=True)), pd.DataFrame(outcomes), provenance
