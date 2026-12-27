"""Regenerate selected manuscript checks from this checkout's own outputs."""

import pandas as pd

from .inference import compare_sealed_pairs
from .metrics import memory_share, overall_rmse, score_forecasts
from .predictions import paired_errors, validate_predictions
from .regional_inference import regional_contrasts


def read_partition(path, protocol, variant, partition):
    """Load a single analysis partition and check all forecast keys."""
    frame = pd.read_parquet(
        path, filters=[("protocol", "==", protocol), ("variant", "==", variant), ("partition", "==", partition)],
    )
    return validate_predictions(frame)


def verify_article(root, output, config):
    """Compare scores and sealed test contrasts to the manuscript."""
    predictions = output / "predictions"
    global_test = read_partition(predictions / "global.parquet", "global", "retrospective", "test")
    nested_test = read_partition(predictions / "nested_references.parquet", "global", "retrospective", "test")
    confirm_test = read_partition(predictions / "confirmatory.parquet", "confirmatory", "lag_7", "test")
    study = config["study"]
    for label, frame in (("global", global_test), ("confirmatory", confirm_test)):
        dates = frame["target_date"]
        expected = pd.date_range(study["test_start"], study["test_end"], freq="MS")
        if not pd.DatetimeIndex(sorted(dates.unique())).equals(expected):
            raise ValueError(f"Unplanned target dates in the {label} test partition.")

    original = paired_errors(global_test)
    nested = paired_errors(pd.concat([global_test, nested_test], ignore_index=True))
    settings = config["confirmatory"]
    confirmatory = paired_errors(confirm_test, target_tolerance=settings["target_tolerance"])
    overall = overall_rmse(original)
    global_scores = score_forecasts(nested, "climatology")
    confirm_scores = score_forecasts(confirmatory, "damped_persistence")
    pairs = pd.read_csv(root / "config/confirmatory_pairs.csv")
    contrasts, dm = compare_sealed_pairs(confirmatory, pairs, study, settings)

    regions = pd.read_csv(output / "tables/regional_pairs.csv")
    keys = ["index", "regime", "region_a", "region_b"]
    if regions.duplicated(keys).any() or regions[keys + ["classification"]].isna().any().any():
        raise ValueError("Regional pairs contain duplicate or incomplete records.")
    partial = confirm_scores.loc[confirm_scores["regime"].eq("partial")].set_index("model")
    e5, persistence = partial.loc[["E5", "damped_persistence"], "rmse"]
    e5_pair = contrasts.loc[
        contrasts["model_a"].eq("E5")
        & contrasts["model_b"].eq("damped_persistence")
        & contrasts["regime"].eq("partial")
        & contrasts["block_months"].eq(settings["block_lengths"][0])
    ].squeeze(axis=0)
    if e5_pair["classification"] != "superiority" or e5_pair["lower_rmse_model"] != "E5":
        raise ValueError("The E5 contrast changed direction or classification.")
    measured = {
        "global_sarima_rmse": overall["sarima"],
        "global_stacking_rmse": overall["stacking"],
        "memory_skill_share_percent": memory_share(global_scores),
        "observed_window_e5_rmse": e5,
        "observed_window_damped_rmse": persistence,
        "observed_window_e5_rmse_reduction_percent": 100 * (1 - e5 / persistence),
        "observed_window_e5_holm_p": e5_pair["superiority_holm_p"],
        "regional_pair_count": len(regions),
        "regional_detected_pairs": int(regions["classification"].ne("inconclusive").sum()),
    }
    checks = []
    for key, printed in config["published"].items():
        places = len(printed.partition(".")[2])
        calculated = f"{measured[key]:.{places}f}"
        checks.append({
            "quantity": key, "calculated": calculated, "published": printed, "matches": calculated == printed,
        })
    checks = pd.DataFrame(checks)
    if not checks["matches"].all():
        failed = ", ".join(checks.loc[~checks["matches"], "quantity"])
        raise ValueError(f"Published values did not reproduce: {failed}")

    folder = output / "verification"
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("published_values", checks), ("global_scores", global_scores), ("confirmatory_scores", confirm_scores),
        ("confirmatory_contrasts", contrasts), ("confirmatory_dm", dm),
    ):
        frame.to_csv(folder / f"{name}.csv", index=False)
    return checks


def corrected_findings(root, output, config):
    """Recalculate the core claims using only the regenerated corrected-calendar outputs."""
    study, settings = config["study"], config["confirmatory"]
    out = output / "analysis"
    global_test = read_partition(out / "global/predictions.parquet", "global", "corrected", "test")
    confirmatory = read_partition(out / "confirmatory/test_predictions.parquet", "confirmatory", "corrected", "test")
    if global_test["model"].nunique() != 9 or confirmatory["model"].nunique() != 20:
        raise ValueError("The verification needs all global and confirmatory candidates.")
    calendar = pd.date_range(study["test_start"], study["test_end"], freq="MS")
    for frame in (global_test, confirmatory):
        if not pd.DatetimeIndex(sorted(frame["target_date"].unique())).equals(calendar):
            raise ValueError("The corrected confirmation needs the complete held-out calendar.")
    tolerance = settings["target_tolerance"]
    global_errors = paired_errors(global_test, target_tolerance=tolerance)
    confirm_errors = paired_errors(confirmatory, target_tolerance=tolerance)
    overall = overall_rmse(global_errors)
    global_scores = score_forecasts(global_errors, "climatology")
    confirm_scores = score_forecasts(confirm_errors, "damped_persistence").set_index(["regime", "model"])
    sealed = pd.read_csv(root / "config/confirmatory_pairs.csv")
    tests, _ = compare_sealed_pairs(confirm_errors, sealed, study, settings)
    primary = settings["block_lengths"][0]
    e5 = tests.loc[
        tests["model_a"].eq("E5") & tests["model_b"].eq("damped_persistence")
        & tests["regime"].eq("partial") & tests["block_months"].eq(primary)
    ]
    if len(e5) != 1:
        raise ValueError("The registered partial-window E5 comparison is required.")
    regional, _ = regional_contrasts(confirmatory, config)
    pairs = regional.loc[regional["block_months"].eq(primary) & regional["type"].eq("regional_skill")]
    n_by_regime = pairs.groupby("regime").size()
    n_detected = pairs["classification_400"].ne("inconclusive").groupby(pairs["regime"]).sum()
    probability = pd.read_csv(out / "regional/probability_scores_by_index.csv")
    coverage = probability.loc[probability["model"].eq("E5") & probability["regime"].eq("partial")].set_index("index")
    e5_rmse = confirm_scores.at[("partial", "E5"), "rmse"]
    damped = confirm_scores.at[("partial", "damped_persistence"), "rmse"]
    fact = {
        "global_sarima_rmse": overall["sarima"], "global_stacking_rmse": overall["stacking"],
        "memory_skill_share_percent": memory_share(global_scores),
        "observed_window_e5_rmse": e5_rmse, "observed_window_damped_rmse": damped,
        "observed_window_e5_rmse_reduction_percent": 100 * (1 - e5_rmse / damped),
        "observed_window_e5_holm_p": e5["superiority_holm_p"].iat[0],
        "regional_pairs_no_overlap": int(n_by_regime["none"]),
        "regional_pairs_partial_overlap": int(n_by_regime["partial"]),
        "regional_detected_pairs_no_overlap": int(n_detected["none"]),
        "regional_detected_pairs_partial_overlap": int(n_detected["partial"]),
        "e5_coverage95_spi": coverage.at["SPI", "coverage_95"],
        "e5_coverage95_spei": coverage.at["SPEI", "coverage_95"],
    }
    return pd.DataFrame(fact.items(), columns=["quantity", "calculated"])


def verify_corrected(root, output, config):
    """Check an independent execution against the frozen corrected-calendar benchmarks."""
    observed = corrected_findings(root, output, config)
    expected = pd.read_csv(root / "config/corrected_checks.csv")
    checks = observed.merge(expected, on="quantity", how="outer", validate="one_to_one", indicator=True)
    if not checks["_merge"].eq("both").all():
        raise ValueError("The corrected verification quantities differ from the study manifest.")
    checks = checks.drop(columns="_merge")
    checks["difference"] = (checks["calculated"] - checks["expected"]).abs()
    checks["matches"] = checks["difference"].le(checks["absolute_tolerance"])
    folder = output / "verification"
    folder.mkdir(parents=True, exist_ok=True)
    checks.to_csv(folder / "corrected_values.csv", index=False)
    if not checks["matches"].all():
        failed = ", ".join(checks.loc[~checks["matches"], "quantity"])
        raise ValueError(f"Corrected-calendar verification differs for: {failed}.")
    return checks
