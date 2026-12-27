"""Create regional monthly series and chronological predictors."""

from itertools import product

import numpy as np
import pandas as pd

from .predictions import CASE, CONFIG


SERIES_KEY = ["index", "scale", "region"]


def _month_start(series):
    return pd.to_datetime(series).dt.to_period("M").dt.to_timestamp()


def read_index_inputs(paths, config, *, station_values=None):
    """Read station indices, network membership, and archived climate data."""
    if station_values is None:
        values = pd.read_parquet(paths["station_indices"]).rename(columns={
            "indice": "index", "escala": "scale", "estacion": "station", "fecha": "month", "valor_indice": "value",
        })[["index", "scale", "station", "month", "value"]]
    else:
        values = station_values.copy()
    values["month"] = _month_start(values["month"])
    if values.duplicated(["index", "scale", "station", "month"]).any():
        raise ValueError("Station indices contain duplicate month keys.")

    metadata = pd.read_parquet(paths["station_regions"]).rename(columns={
        "codigo": "station", "punto_obs": "station_name", "latitud": "latitude",
        "longitud": "longitude", "altitud": "elevation", "tipo_estacion": "station_type",
        "red_uso": "network", "region_bietapica": "region", "tipo_asignacion": "assignment",
        "confianza_afinidad": "affinity_confidence", "region_incierta": "uncertain_region",
        "fuera_dominio_referencia": "outside_reference_domain", "coincide_region_directa": "matches_direct_region",
        "distancia_centroide": "centroid_distance", "distancia_segundo_centroide": "second_centroid_distance",
        "margen_relativo": "affinity_margin",
    })
    meta_cols = [
        "station", "station_name", "latitude", "longitude", "elevation", "station_type",
        "region", "assignment", "affinity_confidence", "uncertain_region",
        "outside_reference_domain", "matches_direct_region", "centroid_distance", "second_centroid_distance", "affinity_margin",
    ]
    if "network" in metadata:
        mapping = {row["source"]: name for name, row in config["networks"].items()}
        metadata["index"] = metadata["network"].map(mapping)
        metadata["region"] = metadata["region"].str.replace(r"^fase2_region_", "R", regex=True)
        metadata["assignment"] = metadata["assignment"].map({
            "directa_bietapica": "direct", "transferida_por_afinidad": "transferred",
        })
        metadata["affinity_confidence"] = metadata["affinity_confidence"].map({
            "alta": "high", "media": "medium", "baja": "low", "baja_fuera_dominio": "low_outside_domain",
        })
    metadata = metadata[["index", *meta_cols]]
    keys = ["index", "region", "station", "assignment", "affinity_confidence", "uncertain_region"]
    if metadata[keys].isna().any().any() or metadata.duplicated(["index", "station"]).any():
        raise ValueError("Station metadata has invalid or duplicate network membership.")

    climate = pd.read_parquet(paths["climate_indices"]).rename(columns={"fecha": "month"})
    climate["month"] = _month_start(climate["month"])
    climate = climate.sort_values("month").reset_index(drop=True)
    study = config["study"]
    expected = pd.date_range(study["period_start"], study["test_end"], freq="MS")
    if not pd.DatetimeIndex(climate["month"]).equals(expected) or climate.isna().any().any():
        raise ValueError("Climate indices must cover the full monthly calendar without missing values.")
    return values, metadata, climate


def regional_indices(values, metadata, config):
    """Average station indices and standardize using the fixed historical period."""
    study = config["study"]
    calendar = pd.date_range(study["period_start"], study["test_end"], freq="MS")
    if set(values["index"]) != set(study["indices"]) or set(values["scale"]) != set(config["features"]["index_scales"]):
        raise ValueError("The station index names or accumulation scales differ from the study.")
    for idx, network in config["networks"].items():
        if values.loc[values["index"].eq(idx), "station"].nunique() != network["input_stations"]:
            raise ValueError(f"Unexpected number of source stations for {idx}.")
        if metadata.loc[metadata["index"].eq(idx), "station"].nunique() != network["mapped_stations"]:
            raise ValueError(f"Unexpected mapped network size for {idx}.")

    joined = values.merge(metadata[["index", "station", "region"]], on=["index", "station"],
                          how="left", validate="many_to_one", indicator=True)
    unmatched = joined.loc[joined["_merge"].ne("both"), ["index", "station", "scale", "month"]]
    exclusions = unmatched.groupby(["index", "station"], observed=True).size().rename("excluded_rows").reset_index()
    counts = metadata.groupby(["index", "region"], observed=True).size().rename("assigned_stations").reset_index()
    if len(counts) != len(study["indices"]) * study["regions"]:
        raise ValueError("A study region has no mapped stations.")
    region = (
        joined.loc[joined["_merge"].eq("both")]
        .groupby([*SERIES_KEY, "month"], observed=True, as_index=False)["value"].mean()
        .rename(columns={"value": "regional_mean"})
        .merge(counts, on=["index", "region"], validate="many_to_one")
        .sort_values([*SERIES_KEY, "month"])
        .reset_index(drop=True)
    )
    for (idx, scale, name), rows in region.groupby(SERIES_KEY, observed=True):
        expected_missing = np.arange(len(calendar)) < scale - 1
        if not pd.DatetimeIndex(rows["month"]).equals(calendar) or not np.array_equal(rows["regional_mean"].isna(), expected_missing):
            raise ValueError(f"Unexpected calendar or accumulation warm-up for {idx}-{scale}, {name}.")

    training = region.loc[region["month"].le(pd.Timestamp(study["training_end"]))]
    moments = (
        training.groupby(SERIES_KEY, observed=True, as_index=False)["regional_mean"]
        .agg(training_mean="mean", training_sd="std")
    )
    if not moments["training_sd"].gt(0).all():
        raise ValueError("Regional standardization requires positive training variance.")
    region = region.merge(moments, on=SERIES_KEY, validate="many_to_one")
    region["standardized"] = (region["regional_mean"] - region["training_mean"]) / region["training_sd"]
    return region[[*SERIES_KEY, "month", "regional_mean", "standardized", "assigned_stations"]], moments, exclusions


def split_calendar(config):
    """Derive the last eligible training target for each evaluation block."""
    study = config["study"]
    periods = {**study["folds"], "test": (study["test_start"], study["test_end"])}
    return pd.DataFrame([
        {
            "partition": name, "scale": scale, "validation_start": pd.Timestamp(start),
            "validation_end": pd.Timestamp(end), "last_training_target": pd.Timestamp(start) - pd.DateOffset(months=scale),
        }
        for (name, (start, end)), scale in product(periods.items(), study["scales"])
    ])


def forecast_inputs(regional, climate, config, history):
    """Build predictors at issuance and assign evaluation blocks by target date."""
    study, features = config["study"], config["features"]
    wide = regional.pivot(index="month", columns=SERIES_KEY, values="standardized").sort_index()
    months = pd.DatetimeIndex(wide.index)
    weather = climate.set_index("month").reindex(months)
    climate_features = pd.DataFrame({
        f"climate_{series}_lag_{lag:02d}": weather[series].shift(lag)
        for series, lag in product(features["climate_series"], range(1, features["climate_lags"] + 1))
    }, index=months)
    frames = []
    regions = sorted(regional["region"].unique())
    for idx, scale, name in product(study["indices"], study["scales"], regions):
        target = wide[idx, scale, name]
        monthly = wide[idx, 1, name]
        lags = {
            **{f"target_lag_{lag:02d}": target.shift(lag) for lag in range(history)},
            **{f"one_month_lag_{lag:02d}": monthly.shift(lag) for lag in range(history)},
        }
        base = pd.DataFrame(lags, index=months)
        for lead in study["leads"]:
            frames.append(base.assign(
                index=idx, scale=scale, lead=lead, region=name, issue_date=months,
                target_date=months + pd.DateOffset(months=lead), target=target.shift(-lead),
            ))
    table = pd.concat(frames, ignore_index=True)
    outside = int(table["target_date"].gt(pd.Timestamp(study["test_end"])).sum())
    table = table.loc[table["target_date"].le(pd.Timestamp(study["test_end"]))].join(
        climate_features, on="issue_date", validate="many_to_one",
    )
    angle = 2 * np.pi * table["target_date"].dt.month / 12
    table["target_month_sin"] = np.sin(angle)
    table["target_month_cos"] = np.cos(angle)
    table["partition"] = "pre_cv"
    for name, (start, end) in study["folds"].items():
        table.loc[table["target_date"].between(pd.Timestamp(start), pd.Timestamp(end)), "partition"] = name
    table.loc[table["target_date"].ge(pd.Timestamp(study["test_start"])), "partition"] = "test"
    incomplete = table.isna().any(axis=1)
    if (incomplete & table["partition"].ne("pre_cv")).any():
        raise ValueError("Missing predictors or labels within an evaluation block.")
    removed = int(incomplete.sum())
    table = table.loc[~incomplete, [
        *CASE, "target", *lags, *climate_features, "target_month_sin", "target_month_cos",
    ]].reset_index(drop=True)
    if table.duplicated(CASE).any():
        raise ValueError("The supervised set has duplicate forecast keys.")
    return table, {"history_months": history, "out_of_period": outside, "warmup": removed, "rows": len(table)}
