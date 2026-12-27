"""Prepare the registered article panels from verified analysis tables."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .metrics import score_forecasts
from .predictions import BASELINES, CASE, CONFIG, paired_errors


OBSERVED_FRACTION = r"Observed fraction, $\phi$"


BASE_MODELS = ("sarima", "random_forest", "catboost", "lightgbm", "lstm")
REGIMES = {"none": "Entirely future", "partial": "Partly observed"}
MODELS = {
    "climatology": "Climatology",
    "persistence": "Persistence",
    "damped_persistence": "Damped persistence",
    "seasonal_memory": "Seasonal memory",
    "regional_climate_ridge": "Memory + climate ridge",
    "sarima": "SARIMA(X)",
    "random_forest": "Random forest",
    "catboost": "CatBoost",
    "lightgbm": "LightGBM",
    "lstm": "LSTM",
    "stacking": "Stacked ensemble",
    "E1": "Equal-weight mean",
    "E2": "Median",
    "E3": "Ridge stack",
    "E4": "Ridge stack with index history",
    "E5": "Convex-weight ensemble",
    "E6": "LightGBM + SARIMA(X) mean",
    "E7": "LightGBM + LSTM mean",
    "E8": "LightGBM + damped persistence mean",
    "E9": "LightGBM + CatBoost mean",
    "R0": "Ridge with memory",
    "R1": "Ridge with memory and climate",
    "R2": "Ridge with region–ONI interactions",
    "nominal_individual": "Individual model",
    "nominal_ensemble": "Ensemble",
}
PERIODS = {"validation": "Validation", "test": "Test"}
REGION_METHODS = {
    "ward": "Ward clustering", "ward_kmeans": "Ward and k-means", "gaussian_mixture": "Gaussian mixture",
}
DRIVERS = {
    "target_history": "Target history",
    "one_month_history": "One-month index history",
    "all_climate": "Climate block",
    "enso": "ENSO",
    "climate_pdo": "PDO",
    "climate_dmi": "DMI",
    "climate_tna": "TNA",
}

SOURCES = {
    "stations": "prepared/station_regions.parquet",
    "alternates": "prepared/alternate_assignments.parquet",
    "projection": "prepared/transfer_projection.parquet",
    "region_methods": "prepared/method_comparison.parquet",
    "overlap_scores": "analysis/global/scores_by_observed_fraction.csv",
    "global_forecasts": "analysis/global/predictions.parquet",
    "decomposition": "analysis/global/skill_decomposition.csv",
    "global_orders": "analysis/global/sarima_fits.parquet",
    "confirm_orders": "analysis/confirmatory/sarima_fits.parquet",
    "selection_scores": "analysis/confirmatory/selection_scores.parquet",
    "selection_choices": "analysis/confirmatory/selection_decisions.parquet",
    "test_scores": "analysis/confirmatory/test_scores.parquet",
    "selection_contrasts": "analysis/confirmatory/selection_contrasts.parquet",
    "test_contrasts": "analysis/confirmatory/test_contrasts.parquet",
    "test_predictions": "analysis/confirmatory/test_predictions.parquet",
    "weights": "analysis/confirmatory/ensemble_weights.parquet",
    "atlas": "analysis/regional/test_atlas.parquet",
    "regional_contrasts": "analysis/regional/paired_contrasts.parquet",
    "regional_skill": "analysis/regional/regional_ensemble_skill.parquet",
    "confidence": "analysis/regional/assignment_class_scores.parquet",
    "station_predictions": "analysis/regional/station_projection.parquet",
    "temporal": "analysis/regional/temporal_stability.parquet",
    "episodes": "analysis/regional/episode_scores_balanced.parquet",
    "probability": "analysis/regional/probability_scores_by_index.csv",
    "regional_probability": "analysis/regional/probability_scores_by_region.csv",
    "conditional": "analysis/regional/conditional_skill.parquet",
    "external": "analysis/regional/external_windows.csv",
    "sensitivity": "analysis/sensitivity/forecast_sensitivity.csv",
    "stability": "analysis/sensitivity/regional_partition_agreement.csv",
    "extremes": "analysis/sensitivity/held_out_extreme_support.csv",
    "ale": "analysis/climate_attribution/validation/ale.parquet",
}


def article_source_paths(study):
    """Locate the registered local inputs without reading them."""
    paths = {name: study / path for name, path in SOURCES.items()}
    for stage in PERIODS:
        for table in ("permutation", "permutation_summary", "ablation"):
            suffix = "csv" if table.endswith("summary") else "parquet"
            paths[f"{stage}_{table}"] = study / "analysis/climate_attribution" / stage / f"{table}.{suffix}"
    return paths


def read_article_inputs(study):
    """Load each upstream table and check the common version and case support."""
    paths = article_source_paths(study)
    missing = [str(path.relative_to(study)) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Complete notebooks 02 and 04–08. Missing article inputs:\n" + "\n".join(missing))
    control = pd.read_csv(study / "verification/corrected_values.csv")
    if len(control) != 13 or not control["matches"].eq(True).all():
        raise ValueError("Notebook 90 must verify the corrected-calendar quantities.")
    frames = {}
    for name, path in paths.items():
        if name == "global_forecasts":
            frames[name] = pd.read_parquet(path, filters=[("partition", "==", "test")])
        else:
            frames[name] = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    for name, size, keys in (
        ("stations", 221, ["index", "station"]),
        ("atlas", 720, [*CONFIG, "region", "role"]),
        ("test_predictions", 172800, [*CASE, "model"]),
    ):
        data = frames[name]
        if len(data) != size or data.duplicated(keys).any():
            raise ValueError(f"Unexpected number or identity of cases in {name}.")
    if set(frames["test_predictions"]["variant"]) != {"corrected"}:
        raise ValueError("The article uses the verified corrected-calendar forecasts.")
    if set(frames["global_forecasts"]["variant"]) != {"corrected"} or len(frames["global_forecasts"]) != 77760:
        raise ValueError("The observed-fraction panels require the corrected global forecasts.")
    if len(frames["external"]) != 4 or len(frames["projection"]) != 229:
        raise ValueError("Regenerate the external network coverage and the regional affinity projection.")
    for stage, expected in (("validation", (631800, 5670)), ("test", (126360, 1134))):
        folder = study / "analysis/climate_attribution" / stage
        for section, table, count in zip(("use", "ablation"), ("permutation", "ablation"), expected, strict=True):
            receipt = json.loads((folder / f"{section}_receipt.json").read_text(encoding="utf-8"))
            if receipt["variant"] != "corrected" or receipt["rows"][table] != len(frames[f"{stage}_{table}"]) or len(frames[f"{stage}_{table}"]) != count:
                raise ValueError(f"The {stage} attribution inputs do not match their corrected receipt.")
    return frames


def _calendar(config):
    study = config["study"]
    periods = [
        ("Observations", study["period_start"], study["test_end"]),
        ("Selection", study["selection_start"], study["selection_end"]),
        ("Confirmation", study["test_start"], study["test_end"]),
    ]
    periods.extend((f"Fold {number}", start, end) for number, (start, end) in enumerate(study["folds"].values(), 1))
    return pd.DataFrame(periods, columns=["period", "first_target", "last_target"])


def _fraction_scores(data, config):
    errors = paired_errors(data["global_forecasts"], target_tolerance=config["confirmatory"]["target_tolerance"])
    fraction = (errors["scale"] - errors["lead"]).clip(lower=0) / errors["scale"]
    scores = score_forecasts(errors.assign(regime=fraction), "damped_persistence")
    scores = scores.rename(columns={"regime": "observed_fraction"})
    # The reference changes the skill score. The canonical RMSE remains the benchmark RMSE.
    keys = ["model", "observed_fraction"]
    check = scores.merge(data["overlap_scores"][keys + ["rmse"]], on=keys, suffixes=("", "_verified"), validate="one_to_one")
    if len(check) != len(scores) or not np.allclose(check["rmse"], check["rmse_verified"], atol=1e-12, rtol=0):
        raise ValueError("The observed-fraction RMSE differs from the verified benchmark.")
    return scores


def _ensemble_panels(data, config, profile):
    reference = "damped_persistence"
    block = config["confirmatory"]["block_lengths"][0]
    contrasts = []
    for period in ("selection", "test"):
        frame = data[f"{period}_contrasts"]
        forward = frame["model_b"].eq(reference)
        reverse = frame["model_a"].eq(reference)
        frame = frame.loc[frame["block_months"].eq(block) & (forward | reverse)].copy()
        direction = np.where(frame["model_b"].eq(reference), 1, -1)
        frame["candidate"] = np.where(direction > 0, frame["model_a"], frame["model_b"])
        frame["difference"] = direction * frame["rmse_difference"]
        frame["lower"] = np.where(direction > 0, frame["ci95_low"], -frame["ci95_high"])
        frame["upper"] = np.where(direction > 0, frame["ci95_high"], -frame["ci95_low"])
        display = profile["panels"]["ensemble_contrasts"]
        contrasts.append(frame.loc[frame["candidate"].isin(display)].assign(period=period))
    intervals = pd.concat(contrasts, ignore_index=True)
    if len(intervals) != 2 * 2 * len(display):
        raise ValueError("The registered ensemble contrasts require both periods and regimes.")

    forecast = data["test_predictions"]
    forecast = forecast.loc[forecast["model"].isin(BASE_MODELS)].copy()
    forecast["regime"] = np.where(forecast["scale"].gt(forecast["lead"]), "partial", "none")
    forecast["error"] = forecast["predicted"] - forecast["observed"]
    correlations = []
    for regime, rows in forecast.groupby("regime", observed=True):
        wide = rows.pivot(index=CASE, columns="model", values="error")
        correlation = wide.loc[:, BASE_MODELS].corr()
        for number, first in enumerate(BASE_MODELS):
            for second in BASE_MODELS[number + 1:]:
                correlations.append((regime, first, second, correlation.at[first, second]))
    correlations = pd.DataFrame(correlations, columns=["regime", "model_a", "model_b", "correlation"])
    weights = data["weights"]
    weights = weights.loc[weights["partition"].eq("test") & weights["model"].eq(profile["panels"]["ensemble_weights"])].copy()
    weights["observed_fraction"] = (weights["scale"] - weights["lead"]).clip(lower=0) / weights["scale"]
    if not np.allclose(weights.groupby(CONFIG)["weight"].sum(), 1.0, rtol=0, atol=1e-8):
        raise ValueError("Convex ensemble weights must sum to one per configuration.")
    return {"contrasts": intervals, "correlations": correlations, "weights": weights}


def _climate_panels(data, profile):
    use, value, atlas = [], [], []
    selected_groups = profile["panels"]["climate_permutation_groups"]
    lead = profile["panels"]["climate_atlas_lead"]
    families = ("enso", "climate_pdo", "climate_dmi", "climate_tna")
    for stage in PERIODS:
        frame = data[f"{stage}_permutation_summary"]
        frame = frame.loc[frame["group"].isin(selected_groups)]
        use.append(frame.groupby(["lead", "group"], as_index=False)["rmse_change"].mean().assign(stage=stage))
        frame = data[f"{stage}_ablation"]
        frame = frame.loc[frame["region"].eq("all") & frame["ablation"].isin(["all_climate", "enso"])]
        value.append(frame.groupby(["lead", "ablation"], as_index=False)["rmse_change"].mean().assign(stage=stage))
        frame = data[f"{stage}_permutation"]
        frame = frame.loc[frame["region"].ne("all") & frame["lead"].eq(lead) & frame["group"].isin(families)]
        atlas.append(frame.groupby(["region", "group"], as_index=False)["rmse_change"].mean().assign(stage=stage))
    return {"permutation": pd.concat(use), "ablation": pd.concat(value)}, pd.concat(atlas)


def _effect_curves(data, count):
    """Align fold curves by quantile position and rank their validation amplitude."""
    keys = [*CONFIG, "model", "feature"]
    records = []
    grid = np.linspace(0, 1, 11)
    for key, curve in data.groupby(keys, observed=True):
        coordinates, effects = [], []
        for _, fold in curve.groupby("partition", observed=True):
            fold = fold.sort_values("value")
            positions = np.linspace(0, 1, len(fold))
            coordinates.append(np.interp(grid, positions, fold["value"]))
            effects.append(np.interp(grid, positions, fold["ale"]))
        if len(effects) != 5:
            raise ValueError("A registered local-effect curve requires all five validation blocks.")
        mean = np.mean(effects, axis=0)
        records.append(pd.DataFrame({
            **dict(zip(keys, key, strict=True)), "position": grid, "predictor": np.mean(coordinates, axis=0),
            "mean": mean, "low": np.min(effects, axis=0), "high": np.max(effects, axis=0),
            "amplitude": np.ptp(mean),
        }))
    ranked = pd.concat(records, ignore_index=True).sort_values(["amplitude", *keys], ascending=[False, *([True] * len(keys))])
    leaders = ranked[keys].drop_duplicates().head(count).assign(panel=range(1, count + 1))
    return leaders.merge(ranked, on=keys, validate="one_to_many").sort_values(["panel", "position"])


def _alternatives(stations, alternates):
    common = stations.loc[stations["index"].eq("SPEI"), ["station", "longitude", "latitude", "region"]]
    common = common.merge(alternates, on="station", validate="one_to_one")
    if len(common) != 40:
        raise ValueError("The regionalization comparison requires forty reference stations.")
    frames = []
    for method in ("ward", "ward_kmeans", "gaussian_mixture"):
        contingency = pd.crosstab(common[method], common["region"])
        row, col = linear_sum_assignment(contingency.to_numpy(), maximize=True)
        align = dict(zip(contingency.index[row], contingency.columns[col], strict=True))
        frames.append(common[["station", "longitude", "latitude"]].assign(
            method=method, region=common[method].map(align),
        ))
    return pd.concat(frames, ignore_index=True)


def _block_sensitivity(frame):
    groups = []
    for size in (312, 400):
        cases = frame.loc[frame["original_family"]] if size == 312 else frame
        cases = cases.assign(detected=cases[f"classification_{size}"].ne("inconclusive"))
        groups.append(cases.groupby(["regime", "block_months"], as_index=False).agg(
            contrasts=("detected", "size"), detected=("detected", "sum"),
        ).assign(family=size))
    return pd.concat(groups, ignore_index=True)


def _station_skill(stations):
    roles = ["damped_persistence", "nominal_ensemble"]
    keys = ["index", "regime", "region", "station"]
    rows = stations.loc[stations["role"].isin(roles)]
    scores = rows.pivot_table(index=keys, columns="role", values="squared_error", aggfunc="mean")
    denominator = scores["damped_persistence"].where(scores["damped_persistence"].gt(0))
    return (1 - scores["nominal_ensemble"] / denominator).rename("skill").reset_index()


def figure_panels(data, config, profile):
    """Return the exact tables consumed by each registered figure."""
    study = config["study"]
    window = pd.MultiIndex.from_product([study["scales"], study["leads"]], names=["scale", "lead"]).to_frame(index=False)
    window["observed_fraction"] = (window["scale"] - window["lead"]).clip(lower=0) / window["scale"]
    comparison = pd.concat([data["selection_scores"].assign(period="selection"), data["test_scores"].assign(period="test")])
    primary = data["regional_contrasts"]
    primary = primary.loc[primary["block_months"].eq(config["confirmatory"]["block_lengths"][0])]
    significance = primary.loc[primary["type"].eq("cell") & primary["model_b"].eq("damped_persistence")]
    atlas = data["atlas"].loc[data["atlas"]["role"].str.startswith("nominal_")].copy()
    atlas = atlas.merge(significance[["index", "scale", "lead", "region_a", "model_a", "classification_400"]],
                        left_on=[*CONFIG, "region", "model"], right_on=[*CONFIG, "region_a", "model_a"], how="left", validate="one_to_one")
    if atlas["classification_400"].isna().any():
        raise ValueError("The regional atlas must carry the registered adjusted contrasts.")
    climate, climate_atlas = _climate_panels(data, profile)
    extreme = data["extremes"]
    extreme = extreme.loc[extreme["model"].eq("lightgbm") & extreme["threshold"].eq(-2)]
    extreme = extreme.groupby(["index_variant", "regime"], as_index=False)[["observed", "predicted", "cases"]].sum()
    horizon = data["atlas"].groupby([*CONFIG, "role"], as_index=False)["rmse"].mean()
    conditional = data["conditional"]
    conditional = conditional.loc[conditional["role"].eq("nominal_ensemble") & conditional["condition"].eq("oni_phase")]
    calibration = data["regional_probability"].loc[data["regional_probability"]["role"].eq("nominal_ensemble")]
    # Two decimals, about 1 km, are enough for these maps. The exact sites are not published.
    stations = data["stations"].round({"longitude": 2, "latitude": 2})
    return {
        "fig01": {"stations": stations[["index", "station", "region", "longitude", "latitude"]],
                  "support": stations.groupby(["index", "region"]).size().rename("stations").reset_index(),
                  "calendar": _calendar(config)},
        "fig02": {"windows": window, "scores": _fraction_scores(data, config)},
        "fig03": {"decomposition": data["decomposition"]},
        "fig04": {"scores": comparison},
        "fig05": _ensemble_panels(data, config, profile),
        "fig06": climate,
        "fig07": {"atlas": atlas, "support": stations.groupby(["index", "region"]).size().rename("stations").reset_index()},
        "fig08": {"locations": stations[["index", "station", "region", "longitude", "latitude"]],
                  "skill": data["regional_skill"], "confidence": data["confidence"]},
        "fig09": {"episodes": data["episodes"].loc[data["episodes"]["sample"].eq("all")], "probability": data["probability"]},
        "figs01": {"regions": _alternatives(stations, data["alternates"])},
        "figs02": {"projection": data["projection"]},
        "figs03": {"scores": comparison},
        "figs04": {"sensitivity": data["sensitivity"]},
        "figs05": {"stability": data["stability"]},
        "figs06": {"extremes": extreme},
        "figs07": {"scores": data["temporal"].loc[data["temporal"]["role"].str.startswith("nominal_")]},
        "figs08": {"contrasts": _block_sensitivity(data["regional_contrasts"])},
        "figs09": {"scores": _station_skill(data["station_predictions"])},
        "figs10": {"pairs": primary.loc[primary["type"].eq("regional_skill")]},
        "figs11": {"permutation": climate_atlas},
        "figs12": {"effects": _effect_curves(data["ale"], profile["panels"]["local_effect_curves"])},
        "figs13": {"rmse": horizon},
        "figs14": {"conditional": conditional},
        "figs15": {"calibration": calibration},
    }


def article_tables(data, panels, config, profile):
    """Assemble the twelve main and supplementary tables in manuscript order."""
    stations = data["stations"].groupby("index")["station"].nunique()
    coverage = profile["observation_screening"]
    counts = pd.DataFrame([
        ("Daily quality screening", coverage["rain_daily_qc"], None, "Subdaily and daily observation checks"),
        ("Station exclusion", coverage["rain_after_exclusion"], None, "Recorded daily quality-control exclusion"),
        ("Monthly coverage filter", config["networks"]["SPI"]["input_stations"], config["networks"]["SPEI"]["input_stations"],
         "The water-balance network requires precipitation and both temperature extremes"),
        ("Regional assignment", stations["SPI"], stations["SPEI"], "Stations with valid regional membership"),
    ], columns=["stage", "SPI stations", "SPEI stations", "criterion"])
    counts[["SPI stations", "SPEI stations"]] = counts[["SPI stations", "SPEI stations"]].astype("Int64")
    study = config["study"]
    confirmation = f"{study['test_start'].year}–{study['test_end'].year}"
    selection_months = len(pd.date_range(study["selection_start"], study["selection_end"], freq="MS"))
    evaluation = pd.DataFrame([
        ("Global benchmark and attribution", "Compare model accuracy and reliance on predictors",
         f"Five expanding validation blocks and {confirmation} test", "Canonical RMSE in test",
         "Descriptive benchmark and false discovery rate control for climate ablations"),
        ("Skill decomposition", "Measure skill reproduced by memory",
         "Global forecasts and sensitivity to index-fitting period", "Canonical RMSE and mean skill ratio",
         "Registered skill comparisons"),
        ("Confirmatory comparison", "Compare candidates and ensembles with the reference",
         f"Fit in folds 1 and 2, out-of-fold predictions in folds 3–5, {selection_months}-month selection and {confirmation} confirmation",
         "Canonical RMSE by window regime", "108 registered contrasts with Holm adjustment"),
        ("Regional evaluation", "Measure spatial, episode and probabilistic performance",
         f"Registered candidates evaluated during {confirmation}", "Regional skill against damped persistence",
         "Exploratory family of 400 Holm-adjusted contrasts"),
    ], columns=["protocol", "question", "partitions", "principal measure", "inference"])

    nominated = data["selection_choices"].set_index("regime")
    scored = data["test_scores"].set_index(["regime", "model"])
    rows = []
    for regime, label in REGIMES.items():
        candidates = dict.fromkeys([*BASELINES, nominated.at[regime, "best_individual"], nominated.at[regime, "best_ensemble"]])
        rows.extend((label, MODELS.get(model, model), scored.at[(regime, model), "rmse"], scored.at[(regime, model), "cases"]) for model in candidates)
    summary = pd.DataFrame(rows, columns=["target window", "candidate", "canonical RMSE", "cases"])
    global_sarimax = data["global_orders"]["selected"].str.lower().eq("sarimax").sum()
    confirm_sarimax = data["confirm_orders"]["selected"].str.lower().eq("sarimax").sum()
    fits = pd.DataFrame([
        ("SARIMA(X)",
         f"Akaike information criterion for orders and exogenous series. Seven-month lag to target. {global_sarimax} series with exogenous regressors.",
         f"Same lag and order criteria. Select the variant in folds 1 and 2. {confirm_sarimax} series with exogenous regressors."),
        ("Random forest", "Fixed hyperparameters", "400 trees, maximum depth 15 and minimum leaf size 5"),
        ("CatBoost and LightGBM", "18 studies of 30 trials in validation folds 3–5",
         "Six sampled combinations per configuration in folds 1 and 2"),
        ("LSTM", "18 studies of 25 trials in folds 4 and 5 with an internal early stopping period",
         "Six sampled combinations per configuration in folds 1 and 2"),
        ("Ensembles", "Select among six rules using leave-one-fold-out validation",
         "Nine registered recipes with chronological meta-learning"),
        ("Regional ridge", "Outside this benchmark",
         "Memory and seasonality, climate indices, and interactions of region with the Oceanic Niño Index"),
    ], columns=["family", "global benchmark and attribution", "confirmatory comparison"])
    methods = pd.DataFrame([
        ("Canonical", "Average regional mean squared errors within a configuration, take the root, then average across configurations",
         "Main article comparison"),
        ("Pooled", "Take the root of mean squared error over all forecast rows", "Summary across all forecasts"),
        ("Mean test cell RMSE", "Average the RMSE of the regional series and lead cells", "Breakdowns by series and lead"),
        ("Mean validation cell RMSE", "Average the cell RMSE within each validation block", "Validation ranks and wins"),
        ("Mean entirely future series RMSE", "Average RMSE across regional series with entirely future target windows",
         "Regional regression in the decomposition"),
        ("Equal regional weights", "Take the root of the equally weighted regional mean squared errors per configuration",
         "Regional evaluation on common cases"),
    ], columns=["aggregation", "definition", "use"])
    timing = pd.DataFrame([
        ("Observation processing", "1985–2015", "Retrospective homogenization and gap filling"),
        ("Index distributions", "1985–2015", "Reference fit uses full observation record"),
        ("Regional standardization", "Through December 2010", "Fit using the training-period regional series"),
        ("Global benchmark", "Expanding validation", "Training target ends before the accumulation embargo"),
        ("Confirmatory comparison", "Chronological selection", "Training ends before both the embargo and the first issue date"),
        ("Climate indices", "Archived NOAA series", "Registered predictor lags relative to issue or target date"),
        ("Predictive distributions", "Selection residuals", "Regional residual support precedes confirmation"),
    ], columns=["component", "information", "scope"])
    regional = data["regional_skill"].assign(regime=lambda table: table["regime"].map(REGIMES))
    return {
        "tab01": counts, "tab02": evaluation, "tab03": summary, "tabs01": methods,
        "tabs02": data["region_methods"].assign(method=lambda table: table["method"].map(REGION_METHODS)),
        "tabs03": fits, "tabs04": timing,
        "tabs05": regional, "tabs06": panels["figs08"]["contrasts"],
        "tabs07": panels["fig09"]["episodes"], "tabs08": data["probability"], "tabs09": data["external"],
    }
