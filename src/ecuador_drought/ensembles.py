"""Fit the global and confirmatory ensembles on their own validation schedules."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .baselines import training_calendar
from .predictions import CASE, CONFIG, validate_predictions


MODELS = ["sarima", "random_forest", "catboost", "lightgbm", "lstm"]
ADDITIONAL_FEATURES = ["target_lag_00", "target_month_sin", "target_month_cos"]


def _meta_inputs(predictions, inputs, required, tolerance):
    """Join each model on exactly the same cases and verify the common target."""
    selected = predictions.loc[predictions["model"].isin(required)]
    if selected["variant"].nunique() != 1 or selected["protocol"].nunique() != 1:
        raise ValueError("An ensemble requires one forecast protocol and variant.")
    anchor = selected.loc[selected["model"].eq(required[0]), [*CASE, "observed", "predicted"]]
    anchor = anchor.rename(columns={"predicted": required[0]})
    if anchor.empty or selected.groupby("model").size().ne(len(anchor)).any():
        raise ValueError("The required ensemble models must share the same complete cases.")
    for name in required[1:]:
        model = selected.loc[selected["model"].eq(name), [*CASE, "observed", "predicted"]]
        model = model.rename(columns={"predicted": name, "observed": "comparison"})
        anchor = anchor.merge(model, on=CASE, how="left", validate="one_to_one")
        gap = (anchor["observed"] - anchor.pop("comparison")).abs()
        if gap.isna().any() or gap.gt(tolerance).any():
            raise ValueError(f"Case or target mismatch for {name}.")
    meta = anchor.merge(inputs[[*CASE, *ADDITIONAL_FEATURES]], on=CASE, how="left", validate="one_to_one")
    if meta.isna().any().any():
        raise ValueError("Ensemble predictors are incomplete.")
    return meta, predictions["variant"].iloc[0]


def _prediction(frame, values, model, protocol, variant):
    return frame[[*CASE, "observed"]].assign(model=model, protocol=protocol, variant=variant, predicted=values)


def _ridge(train, test, columns, alpha, seed, *, standardize=False):
    X, Z = train[columns], test[columns]
    scaler = None
    if standardize:
        scaler = StandardScaler().fit(X)
        X, Z = scaler.transform(X), scaler.transform(Z)
    fit = Ridge(alpha=alpha, random_state=seed).fit(X, train["observed"])
    return fit.predict(Z), fit, scaler


def _loss(evaluation, prediction):
    error = evaluation["observed"].to_numpy() - np.asarray(prediction)
    return float(np.sqrt(np.mean(error**2)))


def _global_weights(train, family):
    if family == "nonnegative":
        model = LinearRegression(positive=True, fit_intercept=False).fit(train[MODELS], train["observed"])
        weights = model.coef_
        if weights.sum() == 0:
            weights = np.ones(len(MODELS))
    else:
        error = train[MODELS].sub(train["observed"], axis=0).pow(2).mean().to_numpy()
        weights = 1 / np.maximum(error, 1e-9)
    return weights / weights.sum()


def _global_member(train, test, family, alpha, seed):
    if family == "ridge" or family == "ridge_extended":
        columns = MODELS if family == "ridge" else [*MODELS, *ADDITIONAL_FEATURES]
        return _ridge(train, test, columns, alpha, seed)[0]
    if family == "mean":
        return test[MODELS].mean(axis=1).to_numpy()
    if family == "median":
        return test[MODELS].median(axis=1).to_numpy()
    return test[MODELS].to_numpy() @ _global_weights(train, family)


def _leave_fold_out(validation, folds, family, alpha, seed):
    result, losses = [], []
    for name in folds:
        test = validation.loc[validation["partition"].eq(name)]
        train = validation.loc[validation["partition"].ne(name)]
        predicted = _global_member(train, test, family, alpha, seed)
        losses.append(_loss(test, predicted))
        result.append(test[[*CASE, "observed"]].assign(predicted=predicted))
    return float(np.mean(losses)), pd.concat(result, ignore_index=True)


def fit_global_stacking(predictions, inputs, config):
    """Choose a stacking family per configuration using only the five validation folds."""
    meta, variant = _meta_inputs(predictions, inputs, MODELS, config["confirmatory"]["target_tolerance"])
    study, options = config["study"], config["stacking"]
    alphas = np.logspace(options["ridge_start_exponent"], options["ridge_end_exponent"], options["ridge_candidates"])
    seed = study["seed"]
    families = ["ridge", "nonnegative", "mean", "median", "inverse_mse", "ridge_extended"]
    forecast, diagnostics = [], []
    for key, group in meta.groupby(CONFIG, observed=True):
        validation = group.loc[group["partition"].ne("test")]
        test = group.loc[group["partition"].eq("test")]
        candidates = []
        for family in families:
            penalties = alphas if family.startswith("ridge") else [None]
            best = None
            for alpha in penalties:
                loss, output = _leave_fold_out(validation, study["folds"], family, alpha, seed)
                if best is None or loss < best[0]:
                    best = (loss, alpha, output)
            candidates.append((family, *best))
        family, loss, alpha, selected = min(candidates, key=lambda row: row[1])
        forecast.append(selected.assign(protocol="global", model="stacking", variant=variant))
        forecast.append(_prediction(test, _global_member(validation, test, family, alpha, seed), "stacking", "global", variant))
        diagnostics.append(dict(zip([*CONFIG, "family", "validation_rmse", "alpha"], [*key, family, loss, alpha], strict=True)))
    return validate_predictions(pd.concat(forecast, ignore_index=True)), pd.DataFrame(diagnostics)


def _convex_fit(train, penalty):
    X = train[MODELS].to_numpy()
    y = train["observed"].to_numpy()
    initial = np.full(X.shape[1], 1 / X.shape[1])

    def objective(weights):
        return np.mean((y - X @ weights) ** 2) + penalty * np.sum(weights**2)

    result = minimize(
        objective, initial, method="SLSQP", bounds=[(0.0, 1.0)] * len(initial),
        constraints=[{"type": "eq", "fun": lambda weights: weights.sum() - 1.0}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Convex stacking did not converge: {result.message}")
    return result.x


def fit_confirmatory_ensembles(predictions, inputs, config):
    """Apply the nine fixed recipes with chronological meta-training."""
    settings = config["ensembles"]
    tolerance = config["confirmatory"]["target_tolerance"]
    meta, variant = _meta_inputs(predictions, inputs, ["climatology", *MODELS, "damped_persistence"], tolerance)
    meta = meta.sort_values([key for key in CASE if key != "partition"])
    calendar = training_calendar(config, "confirmatory").set_index(["partition", "scale", "lead"])
    seed = config["study"]["seed"]
    forecasts, weights = [], []
    for key, group in meta.groupby(CONFIG, observed=True):
        _, scale, lead = key
        for partition in ("fold_4", "fold_5", "test"):
            evaluation = group.loc[group["partition"].eq(partition)]
            block = calendar.loc[(partition, scale, lead)]
            train = group.loc[group["target_date"].lt(block["validation_start"])
                              & group["target_date"].le(block["last_training_target"])]
            if train.empty or evaluation.empty or train["partition"].eq("test").any():
                raise ValueError(f"Invalid meta-training for {key}, {partition}.")
            columns = {"E3": MODELS, "E4": [*MODELS, *ADDITIONAL_FEATURES]}
            values = {
                "E1": evaluation[MODELS].mean(axis=1), "E2": evaluation[MODELS].median(axis=1),
                "E6": evaluation[["lightgbm", "sarima"]].mean(axis=1),
                "E7": evaluation[["lightgbm", "lstm"]].mean(axis=1),
                "E8": evaluation[["lightgbm", "damped_persistence"]].mean(axis=1),
                "E9": evaluation[["lightgbm", "catboost"]].mean(axis=1),
            }
            for recipe, fields in columns.items():
                values[recipe], fitted, scaler = _ridge(
                    train, evaluation, fields, len(train) * settings["meta_ridge_penalty"], seed, standardize=True,
                )
                effective = fitted.coef_ / scaler.scale_
                intercept = fitted.intercept_ - np.dot(effective, scaler.mean_)
                weights.extend(_weight_rows(key, partition, recipe, fields, effective, len(train), intercept))
            convex = _convex_fit(train, settings["convex_penalty"])
            values["E5"] = evaluation[MODELS].to_numpy() @ convex
            weights.extend(_weight_rows(key, partition, "E5", MODELS, convex, len(train), 0.0))
            for recipe, predicted in values.items():
                forecasts.append(_prediction(evaluation, predicted, recipe, "confirmatory", variant))
    return validate_predictions(pd.concat(forecasts, ignore_index=True)), pd.DataFrame(weights)


def _weight_rows(key, partition, recipe, fields, values, training_rows, intercept):
    config = dict(zip(CONFIG, key, strict=True))
    return [
        {**config, "partition": partition, "model": recipe, "feature": name, "weight": float(value),
         "training_rows": training_rows, "intercept": float(intercept)}
        for name, value in zip(fields, values, strict=True)
    ]
