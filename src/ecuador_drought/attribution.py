"""Diagnose the use and held-out value of the registered climate features."""

import hashlib

import numpy as np
import pandas as pd

from .predictions import CASE, CONFIG


CLIMATE_FAMILIES = {
    "enso": ("oni", "nino12_ersstv5", "nino34_ersstv5", "soi", "mei_v2"),
    "pdo": ("pdo",), "dmi": ("dmi",), "tna": ("tna",),
}
LEGACY_GROUP_NAMES = {
    "target_history": "historia_objetivo", "one_month_history": "historia_escala_1",
    "all_climate": "clima_total", "seasonality": "estacionalidad",
}


def predictor_groups(features):
    """Map the same lag columns to the additive and permutation analyses."""
    climate = {name: [column for column in features if column.startswith(f"climate_{name}_lag_")]
               for names in CLIMATE_FAMILIES.values() for name in names}
    families = {family: [column for name in names for column in climate[name]] for family, names in CLIMATE_FAMILIES.items()}
    groups = {
        "target_history": [column for column in features if column.startswith("target_lag_")],
        "one_month_history": [column for column in features if column.startswith("one_month_lag_")],
        "seasonality": ["target_month_sin", "target_month_cos"],
        "all_climate": [column for columns in climate.values() for column in columns],
        "enso": families["enso"], **{f"climate_{name}": columns for name, columns in climate.items()},
    }
    if len(groups) != 13 or any(len(columns) != 6 for columns in climate.values()):
        raise ValueError("Attribution requires the registered 13 groups and six lags per climate series.")
    return groups, {"all_climate": groups["all_climate"], **families}


def _rotation(evaluation, dates, case_index, seed, within_month):
    random = np.random.default_rng(seed)
    blocks = [dates[dates.month == month] for month in range(1, 13)] if within_month else [dates]
    mapping = {}
    for block in blocks:
        mapping.update(zip(block, np.roll(block, random.integers(1, len(block))), strict=True))
    lookup = pd.MultiIndex.from_arrays([evaluation["issue_date"].map(mapping), evaluation["region"]])
    positions = case_index.get_indexer(lookup)
    if (positions < 0).any():
        raise ValueError("Temporal permutation lost a regional issue date.")
    return positions


def grouped_permutation(evaluation, predict, reference, groups, config):
    """Rotate whole monthly feature groups jointly across regions and preserve season."""
    key = tuple(evaluation[[*CONFIG, "partition"]].iloc[0])
    obs = evaluation["target"].to_numpy()
    base_loss = (reference - obs) ** 2
    regions = evaluation["region"]
    masks = {name: regions.eq(name).to_numpy() for name in sorted(regions.unique())}
    masks["all"] = np.ones(len(obs), dtype=bool)
    base_mse = {name: base_loss[mask].mean() for name, mask in masks.items()}
    repeats = config["attribution"]["permutation_repetitions"]
    dates = pd.DatetimeIndex(sorted(evaluation["issue_date"].unique()))
    case_index = pd.MultiIndex.from_frame(evaluation[["issue_date", "region"]])
    output = []
    for group, columns in groups.items():
        label = LEGACY_GROUP_NAMES.get(group, group.replace("climate_", "clima_", 1))
        rotations = []
        original = evaluation[columns].to_numpy()
        for repeat in range(1, repeats + 1):
            tokens = (config["study"]["seed"], *key, label, repeat)
            digest = hashlib.sha256("|".join(map(str, tokens)).encode()).digest()
            seed = int.from_bytes(digest[:4], "little")
            positions = _rotation(evaluation, dates, case_index, seed, group != "seasonality")
            shifted = evaluation.copy()
            shifted[columns] = original[positions]
            rotations.append(shifted)
        # Batch the same individual rotations to avoid repeated model-input setup.
        predicted = predict(pd.concat(rotations, ignore_index=True)).reshape(repeats, len(obs))
        losses = (predicted - obs) ** 2
        for repeat, loss in enumerate(losses, 1):
            for name, mask in masks.items():
                base = base_mse[name]
                mse = loss[mask].mean()
                relative = (mse - base) / base if base > 0 else np.nan
                output.append({
                    "group": group, "repeat": repeat, "region": name, "cases": int(mask.sum()),
                    "rmse_change": np.sqrt(mse) - np.sqrt(base), "relative_mse_change": relative,
                })
    return pd.DataFrame(output)


def drought_state(values):
    """Assign the three standardized drought states used in the attribution plots."""
    return np.select(
        [values <= -2, values <= -1.5, values <= -1],
        ["extreme", "severe", "moderate"], default="none",
    )


def shap_explanations(model, estimator, encode, evaluation, reference, features, config, threads):
    """Return native additive TreeSHAP values with the original evaluation case keys."""
    inputs = encode(evaluation)
    if model == "catboost":
        values = estimator.get_feature_importance(inputs, type="ShapValues", thread_count=threads)
    else:
        values = estimator.predict(inputs, pred_contrib=True)
    values = np.asarray(values)
    if values.shape != (len(evaluation), len(features) + 2):
        raise ValueError(f"Unexpected TreeSHAP dimensions for {model}.")
    error = np.abs(values.sum(axis=1) - reference).max()
    if error > config["attribution"]["shap_tolerance"]:
        raise ValueError(f"The TreeSHAP contributions fail the additivity check for {model}: {error:.3g}.")
    columns = [*features, "region_embedding", "expected_prediction"]
    data = pd.DataFrame(values, index=evaluation.index, columns=columns)
    return evaluation[CASE].join(data).assign(model=model, drought_state=drought_state(evaluation["target"]))


def summarize_drivers(shap_rows):
    """Summarize feature lags and total use before and after cancellation."""
    keys = ["model", *CONFIG, "partition"]
    lag_columns = [name for name in shap_rows if name.startswith("climate_")]
    values = shap_rows[keys + lag_columns].melt(id_vars=keys, var_name="feature", value_name="contribution")
    lag_scores = values.groupby([*keys, "feature"], observed=True).agg(
        signed_mean=("contribution", "mean"), absolute_mean=("contribution", lambda data: data.abs().mean()),
        cases=("contribution", "size"),
    ).reset_index()
    frames = []
    for family, drivers in CLIMATE_FAMILIES.items():
        for driver in drivers:
            cols = [column for column in lag_columns if column.startswith(f"climate_{driver}_lag_")]
            data = shap_rows[[*keys, "region", "drought_state"]].assign(
                net=shap_rows[cols].sum(axis=1).abs(), gross=shap_rows[cols].abs().sum(axis=1),
            )
            groups = [*keys, "region", "drought_state"]
            frames.append(data.groupby(groups, observed=True).agg(
                net=("net", "mean"), gross=("gross", "mean"), cases=("net", "size"),
            ).reset_index().assign(driver=driver, family=family))
    return lag_scores, pd.concat(frames, ignore_index=True)


def select_effects(validation_predictions, lag_scores):
    """Choose the lowest validation-error tree and two driver lags per configuration."""
    data = validation_predictions.assign(loss=(validation_predictions["predicted"] - validation_predictions["observed"]).pow(2))
    losses = data.groupby([*CONFIG, "model", "partition"], observed=True)["loss"].mean().pow(0.5)
    means = losses.groupby(level=[*CONFIG, "model"]).mean().unstack("model").sort_index(axis=1)
    winners = means.idxmin(axis=1).rename("model").reset_index()
    shap_tree = winners.rename(columns={"model": "winning_model"}).assign(
        model=winners["model"].replace({"random_forest": "lightgbm"}),
    )
    values = lag_scores.merge(shap_tree, on=[*CONFIG, "model"], validate="many_to_one")
    features = values.groupby([*CONFIG, "winning_model", "feature"], observed=True)["absolute_mean"]
    ranks = features.agg(mean_absolute_shap="mean", sd_absolute_shap="std").reset_index()
    ranks = ranks.sort_values([*CONFIG, "mean_absolute_shap", "feature"], ascending=[True, True, True, False, True])
    chosen = ranks.groupby(CONFIG, observed=True).head(2).rename(columns={"winning_model": "model"})
    return winners, chosen.reset_index(drop=True)


def local_effects(evaluation, predict, feature, config):
    """Compute centered ALE and sensitivity curves on the empirical 5th–95th percentiles."""
    settings = config["attribution"]
    values = evaluation[feature].to_numpy()
    low, high = np.percentile(values, [5, 95])
    grid = np.unique(np.quantile(values[(values >= low) & (values <= high)], np.linspace(0, 1, settings["ale_bins"] + 1)))
    edges = grid if len(grid) >= 3 else np.unique(np.quantile(values, np.linspace(0, 1, 4)))
    if len(edges) < 2:
        raise ValueError(f"Local effects require variation in {feature}.")
    bin_id = np.digitize(values, edges[1:-1])
    above = predict(evaluation.assign(**{feature: edges[bin_id + 1]}))
    below = predict(evaluation.assign(**{feature: edges[bin_id]}))
    counts = np.bincount(bin_id, minlength=len(edges) - 1)
    change = np.bincount(bin_id, weights=above - below, minlength=len(counts))
    increments = np.divide(change, counts, out=np.zeros(len(counts)), where=counts > 0)
    cumulative = np.r_[0, increments.cumsum()]
    center = np.average((cumulative[1:] + cumulative[:-1]) / 2, weights=counts)
    ale = pd.DataFrame({"value": edges, "ale": cumulative - center, "bin_cases": np.r_[counts, np.nan]})
    pdp = pd.DataFrame({
        "value": grid, "pdp": [predict(evaluation.assign(**{feature: value})).mean() for value in grid],
    })
    states = drought_state(evaluation["target"].to_numpy())
    group = np.char.add(np.char.add(evaluation["region"].to_numpy(dtype=str), "|"), states)
    support = pd.Series(np.arange(len(evaluation))).groupby(group, group_keys=False)
    take = min(settings["ice_sequences"], len(evaluation))
    seed = config["study"]["seed"]
    sampled = support.apply(lambda rows: rows.sample(min(len(rows), max(1, take // support.ngroups)), random_state=seed))
    sample = evaluation.iloc[sampled.iloc[:take]]
    sample_states = drought_state(sample["target"].to_numpy())
    curves = pd.concat([
        sample[CASE].assign(value=value, ice=predict(sample.assign(**{feature: value})), drought_state=sample_states)
        for value in grid
    ], ignore_index=True)
    return ale, pdp, curves


def ablation_inference(scores, config):
    """Bootstrap five folds together with their regions and control 54 climate contrasts."""
    settings = config["attribution"]
    frame = scores.loc[scores["ablation"].eq("all_climate") & scores["region"].ne("all")]
    keys = ["model", *CONFIG]
    results = []
    for offset, (key, rows) in enumerate(frame.groupby(keys, observed=True), 1):
        fold = rows.assign(total=rows["rmse_change"] * rows["cases"]).groupby("partition")[["total", "cases"]].sum()
        if len(fold) != 5:
            raise ValueError("The climate ablation comparison requires all five validation folds.")
        weights = fold["cases"].to_numpy()
        totals = fold["total"].to_numpy()
        seed = config["study"]["seed"] + offset
        indices = np.random.default_rng(seed).integers(0, len(fold), size=(settings["bootstrap_reps"], len(fold)))
        draw = totals[indices].sum(axis=1) / weights[indices].sum(axis=1)
        low, high = np.percentile(draw, [2.5, 97.5])
        lower_tail = (draw <= 0).mean()
        upper_tail = (draw >= 0).mean()
        results.append(dict(zip(keys, key, strict=True)) | {
            "rmse_change": totals.sum() / weights.sum(), "ci95_low": low, "ci95_high": high,
            "one_sided_p": lower_tail, "two_sided_p": min(1.0, 2 * min(lower_tail, upper_tail)),
        })
    result = pd.DataFrame(results)
    if len(result) != 54:
        raise ValueError("The registered ablation family requires 54 tests.")
    order = result["one_sided_p"].sort_values().index
    adjusted = result.loc[order, "one_sided_p"].to_numpy() * (len(order) / np.arange(1, len(order) + 1))
    result.loc[order, "bh_q"] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return result.assign(reject=result["bh_q"].le(settings["alpha"]))
