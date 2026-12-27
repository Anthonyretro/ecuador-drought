"""Assess regional forecasts on the original index scale and station network."""

from itertools import product

import numpy as np
import pandas as pd

from .predictions import BASELINES, CASE, CONFIG
from .preparation import SERIES_KEY


REGIONAL_CELL = [*CONFIG, "region", "regime", "role", "model"]


def registered_forecasts(predictions, config, *, months):
    """Retain the three baselines and two registered candidates in each regime."""
    options = config["regional_inference"]
    roles = {name: name for name in BASELINES}
    frames = []
    for name, observed in (("partial", predictions["scale"].gt(predictions["lead"])),
                           ("none", predictions["scale"].le(predictions["lead"]))):
        individual, ensemble = options[name]
        mapping = {**roles, individual: "nominal_individual", ensemble: "nominal_ensemble"}
        frame = predictions.loc[observed & predictions["model"].isin(mapping)].copy()
        frame["role"] = frame["model"].map(mapping)
        frames.append(frame.assign(regime=name))
    frame = pd.concat(frames, ignore_index=True)
    counts = frame.groupby(REGIONAL_CELL, observed=True)["target_date"].agg(["size", "nunique"])
    if len(counts) != 720 or not counts.eq(months).all().all():
        raise ValueError(f"The regional panel requires 720 candidate cells of {months} months.")
    truth = predictions.loc[predictions["model"].eq("climatology"), [*CASE, "observed"]]
    frame = frame.merge(truth.rename(columns={"observed": "reference"}), on=CASE, how="left", validate="many_to_one")
    difference = (frame["observed"] - frame["reference"]).abs()
    if difference.isna().any() or difference.gt(config["confirmatory"]["target_tolerance"]).any():
        raise ValueError("Regional candidates must agree on the observed target for each case.")
    frame["observed"] = frame.pop("reference")
    return frame


def original_index_scale(forecasts, moments):
    """Invert the training-period affine transform to recover the mean station index."""
    frame = forecasts.merge(
        moments, on=SERIES_KEY, how="left", validate="many_to_one",
    )
    if frame["training_mean"].isna().any() or not frame["training_sd"].gt(0).all():
        raise ValueError("Every forecast requires a training mean and a positive standard deviation.")
    for name in ("observed", "predicted"):
        frame[name] = frame[name] * frame["training_sd"] + frame["training_mean"]
    return frame.drop(columns=["training_mean", "training_sd"])


def regional_atlas(forecasts):
    """Compute cell skill against all three baselines on shared standardized support."""
    errors = forecasts.assign(squared_error=(forecasts["predicted"] - forecasts["observed"]).pow(2))
    atlas = errors.groupby(REGIONAL_CELL, observed=True).agg(
        mse=("squared_error", "mean"), cases=("target_date", "size"),
    ).reset_index()
    atlas["rmse"] = np.sqrt(atlas["mse"])
    keys = [*CONFIG, "region", "regime"]
    references = atlas.pivot(index=keys, columns="role", values="mse")
    for role in BASELINES:
        base = atlas.set_index(keys).index.map(references[role])
        atlas[f"skill_{role}"] = 1 - atlas["mse"] / np.where(base > 0, base, np.nan)
    return atlas


def atlas_diagnostics(selection, test):
    """Compare horizons and the sign of skill across the two periods."""
    skill = "skill_damped_persistence"
    temporal = selection.merge(test, on=REGIONAL_CELL, suffixes=("_selection", "_test"), validate="one_to_one")
    temporal["change_in_skill"] = temporal[f"{skill}_test"] - temporal[f"{skill}_selection"]
    temporal["same_sign"] = np.sign(temporal[f"{skill}_test"]).eq(np.sign(temporal[f"{skill}_selection"]))
    keys = ["index", "scale", "region", "role"]
    horizon = test.sort_values([*keys, "lead"]).copy()
    shortest = horizon.groupby(keys, observed=True)["rmse"].transform("first")
    horizon["change_in_rmse_from_lead_1"] = horizon["rmse"] - shortest
    return temporal, horizon


def conditional_skill(forecasts, predictors):
    """Describe seasonal and observed-at-issue ONI skill on the standardized scale."""
    oni = "climate_oni_lag_01"
    frame = forecasts.merge(predictors[[*CASE, oni]], on=CASE, how="left", validate="many_to_one")
    if frame[oni].isna().any():
        raise ValueError("An issue-date ONI value is required for every tested forecast.")
    frame["oni_phase"] = pd.cut(
        frame[oni], [-np.inf, -0.5, 0.5, np.inf], labels=["cold", "neutral", "warm"],
    )
    seasons = ["DJF", "DJF", "MAM", "MAM", "MAM", "JJA", "JJA", "JJA", "SON", "SON", "SON", "DJF"]
    frame["season"] = frame["target_date"].dt.month.map(dict(enumerate(seasons, 1)))
    frame["squared_error"] = (frame["predicted"] - frame["observed"]).pow(2)
    tables = []
    for condition in ("season", "oni_phase"):
        keys = ["index", "region", "regime", condition]
        scores = frame.groupby([*keys, "role"], observed=True)["squared_error"].agg(mse="mean", cases="size")
        reference = scores["mse"].xs("damped_persistence", level="role")
        aligned = scores.index.droplevel("role").map(reference)
        scores["skill_damped_persistence"] = 1 - scores["mse"] / np.where(aligned > 0, aligned, np.nan)
        tables.append(scores.reset_index().rename(columns={condition: "condition_value"}).assign(condition=condition))
    return pd.concat(tables, ignore_index=True)


def project_to_stations(regional, station_indices, membership):
    """Use the regional prediction as a diagnostic for each member station."""
    keys = ["index", "station"]
    columns = [*keys, "region", "assignment", "affinity_confidence", "uncertain_region"]
    test_dates = regional["target_date"].drop_duplicates()
    scales = regional["scale"].drop_duplicates()
    indices = station_indices.loc[station_indices["scale"].isin(scales) & station_indices["month"].isin(test_dates)]
    linked = indices.merge(membership[columns], on=keys, how="left", validate="many_to_one", indicator=True)
    excluded = linked.loc[linked["_merge"].eq("left_only"), keys].drop_duplicates()
    stations = linked.loc[linked["_merge"].eq("both")].drop(columns="_merge").rename(
        columns={"month": "target_date", "value": "station_observed"},
    )
    if stations["station_observed"].isna().any():
        raise ValueError("The station test must have complete observed support.")
    forecasts = regional.rename(columns={"observed": "regional_observed"})
    result = forecasts.merge(stations, on=[*SERIES_KEY, "target_date"], how="inner", validate="many_to_many")
    expected = len(stations) * regional["role"].nunique() * regional["lead"].nunique()
    if len(result) != expected:
        raise ValueError("The projection lost or duplicated a station case.")
    result["error"] = result["predicted"] - result["station_observed"]
    result["squared_error"] = result["error"].pow(2)
    return result, excluded


def station_group_scores(stations, fields=("affinity_confidence", "uncertain_region")):
    """Weight stations equally within each assignment class and retain case counts."""
    grouping = ["index", "regime", "role"]
    frames = []
    for field in fields:
        keys = [*grouping, field]
        station_mse = stations.groupby([*keys, "station"], observed=True)["squared_error"].agg(
            mse="mean", cases="size",
        )
        scores = station_mse.groupby(keys, observed=True).agg(
            mse=("mse", "mean"), stations=("mse", "size"), cases=("cases", "sum"),
        )
        reference = scores["mse"].xs("damped_persistence", level="role")
        aligned = scores.index.droplevel("role").map(reference)
        scores["rmse"] = np.sqrt(scores["mse"])
        scores["skill_damped_persistence"] = 1 - scores["mse"] / np.where(aligned > 0, aligned, np.nan)
        table = scores.reset_index()
        table["group"] = table.pop(field).astype("string")
        frames.append(table.assign(criterion=field))
    return pd.concat(frames, ignore_index=True)


def drought_episodes(dates, values, threshold=-1.0):
    """Extract maximal consecutive drought runs and mark contact with the test boundaries."""
    calendar = pd.DatetimeIndex(dates).to_period("M")
    expected = pd.period_range(calendar[0], calendar[-1], freq="M")
    values = np.asarray(values, dtype=float)
    if not calendar.equals(expected) or not np.isfinite(values).all():
        raise ValueError("Every episode series requires a complete ordered monthly calendar.")
    drought = values <= threshold
    edges = np.flatnonzero(np.diff(np.r_[False, drought, False])).reshape(-1, 2)
    return [
        {"start": calendar[a], "end": calendar[b - 1], "duration": b - a,
         "minimum": float(values[a:b].min()), "left_censored": a == 0, "right_censored": b == len(drought)}
        for a, b in edges
    ]


def _episode_matches(observed, predicted):
    """Match distinct runs by greatest overlap, breaking ties by the earlier observed start."""
    intersections = []
    for (left, first), (right, second) in product(enumerate(observed), enumerate(predicted)):
        start = max(first["start"], second["start"])
        end = min(first["end"], second["end"])
        if end >= start:
            intersections.append(((end - start).n + 1, first["start"], left, right))
    matched_a, matched_b = set(), set()
    found = []
    for overlap, _, left, right in sorted(intersections, key=lambda row: (-row[0], row[1])):
        if left not in matched_a and right not in matched_b:
            matched_a.add(left)
            matched_b.add(right)
            found.append(("hit", observed[left], predicted[right], overlap))
    found.extend(("miss", row, None, 0) for i, row in enumerate(observed) if i not in matched_a)
    found.extend(("false_alarm", None, row, 0) for i, row in enumerate(predicted) if i not in matched_b)
    return found


def episode_catalogue(forecasts, *, station_level=False, threshold=-1.0):
    """Report regional or station events on the unstandardized index scale."""
    keys = REGIONAL_CELL.copy()
    observed_field = "station_observed" if station_level else "observed"
    if station_level:
        keys.append("station")
    rows = []
    for key, data in forecasts.groupby(keys, observed=True):
        data = data.sort_values("target_date")
        first = drought_episodes(data["target_date"], data[observed_field], threshold)
        later = drought_episodes(data["target_date"], data["predicted"], threshold)
        for kind, obs, pred, overlap in _episode_matches(first, later):
            record = dict(zip(keys, key, strict=True))
            record.update(event=kind, overlapping_months=overlap, level="station" if station_level else "regional")
            for name, event in (("observed", obs), ("predicted", pred)):
                if event is not None:
                    record[f"{name}_start"] = event["start"].start_time
                    record[f"{name}_end"] = event["end"].start_time
                    record[f"{name}_duration"] = event["duration"]
                    record[f"{name}_minimum"] = event["minimum"]
                    severity = np.searchsorted([-2.0, -1.5], event["minimum"], side="left")
                    record[f"{name}_severity"] = ("extreme", "severe", "moderate")[severity]
            record["left_censored"] = any(item["left_censored"] for item in (obs, pred) if item is not None)
            record["right_censored"] = any(item["right_censored"] for item in (obs, pred) if item is not None)
            record["onset_error_months"] = (pred["start"] - obs["start"]).n if kind == "hit" else np.nan
            record["end_error_months"] = (pred["end"] - obs["end"]).n if kind == "hit" else np.nan
            rows.append(record)
    return pd.DataFrame(rows)


def _event_rates(table, suffix=""):
    hits, misses, alarms = (table[f"{name}{suffix}"] for name in ("hit", "miss", "false_alarm"))
    table["probability_of_detection"] = hits / (hits + misses).replace(0, np.nan)
    table["false_alarm_ratio"] = alarms / (hits + alarms).replace(0, np.nan)
    table["critical_success_index"] = hits / (hits + misses + alarms).replace(0, np.nan)
    return table


def episode_scores(catalogue, regional, stations):
    """Count events with and without censoring and weight region-configurations equally."""
    regional_support = regional.groupby(REGIONAL_CELL, observed=True)["target_date"].nunique().rename("months")
    station_support = stations.groupby(REGIONAL_CELL, observed=True).agg(
        months=("target_date", "nunique"), series=("station", "nunique"),
    )
    support = pd.concat([
        regional_support.reset_index().assign(level="regional", series=1),
        station_support.reset_index().assign(level="station"),
    ]).set_index([*REGIONAL_CELL, "level"])
    if len(support) != 1440 or not support["months"].eq(60).all():
        raise ValueError("Event scores require 60 months for every regional and station cell.")
    event_types = ["hit", "miss", "false_alarm"]
    censored = catalogue["left_censored"] | catalogue["right_censored"]
    keys = support.index.names
    excluded = catalogue.loc[censored].groupby(keys, observed=True).size()
    tables = []
    for sample, events in (("all", catalogue), ("uncensored", catalogue.loc[~censored])):
        counts = events.groupby([*keys, "event"], observed=True).size().unstack("event", fill_value=0)
        counts = counts.reindex(index=support.index, columns=event_types, fill_value=0)
        onset = events.groupby(keys, observed=True)["onset_error_months"].mean()
        table = support.join(counts).join(onset).assign(sample=sample)
        table["excluded_censored"] = excluded.reindex(support.index, fill_value=0) if sample == "uncensored" else 0
        table["observed_episodes"] = table["hit"] + table["miss"]
        table["predicted_episodes"] = table["hit"] + table["false_alarm"]
        tables.append(_event_rates(table).reset_index())
    detail = pd.concat(tables, ignore_index=True)
    totals = [*event_types, "observed_episodes", "predicted_episodes"]
    weighted = [f"{field}_per_series" for field in totals]
    detail[weighted] = detail[totals].div(detail["series"], axis=0).to_numpy()
    groups = ["index", "level", "regime", "role", "sample"]
    means = detail.groupby(groups, observed=True)[weighted].mean()
    support_summary = detail.groupby(groups, observed=True).agg(
        cells=("region", "size"), series_exposures=("series", "sum"),
        excluded_censored=("excluded_censored", "sum"),
        observed_episodes=("observed_episodes", "sum"), predicted_episodes=("predicted_episodes", "sum"),
    )
    return detail, _event_rates(means.join(support_summary), "_per_series").reset_index()
