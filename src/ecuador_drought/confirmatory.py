"""Recreate the selection and held-out contrasts with the registered forecast cases."""

from itertools import combinations, product

import numpy as np
import pandas as pd

from .ensembles import MODELS
from .inference import compare_sealed_pairs, holm
from .metrics import score_forecasts
from .predictions import BASELINES, CONFIG, paired_errors


INDIVIDUALS = [*BASELINES, *MODELS, "R0", "R1", "R2"]
RECIPES = [f"E{index}" for index in range(1, 10)]
REGIMES = ("none", "partial")


def _selection_pairs():
    benchmark = "damped_persistence"
    pairs = {
        tuple(sorted(pair))
        for pair in [*combinations(INDIVIDUALS, 2), *combinations(RECIPES, 2),
                     *product(RECIPES, (benchmark, "lightgbm"))]
    }
    return pd.DataFrame(
        [(*pair, regime) for pair, regime in product(sorted(pairs), REGIMES)],
        columns=["model_a", "model_b", "regime"],
    )


def _period(frame, start, end, partition, months, configs, regions):
    segment = frame.loc[frame["target_date"].between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    counts = segment.groupby("model").size().reindex(INDIVIDUALS + RECIPES)
    if not counts.eq(months * configs * regions).all() or segment["target_date"].nunique() != months:
        raise ValueError(f"The {partition} period does not have shared candidate coverage.")
    return segment.assign(partition=partition)


def _nominal_selection(scores, contrasts, options):
    """Apply the original per-regime multiplicity rule to the validation choices."""
    rules = contrasts.loc[contrasts["block_months"].eq(options["block_lengths"][0])].copy()
    for field in ("superiority", "equivalence"):
        rules[f"{field}_adjusted"] = rules.groupby("regime")[f"{field}_p"].transform(holm)
    recommendations = []
    for regime in REGIMES:
        table = scores.loc[scores["regime"].eq(regime)].set_index("model")
        comparison = rules.loc[rules["regime"].eq(regime)]
        chosen = {"regime": regime}
        for label, names in (("individual", INDIVIDUALS), ("ensemble", RECIPES)):
            winner = table.loc[sorted(names), "rmse"].idxmin()
            candidates = comparison.loc[
                (comparison["model_a"].eq(winner) | comparison["model_b"].eq(winner))
                & comparison["equivalence_adjusted"].lt(options["alpha"])
            ]
            alternatives = np.where(candidates["model_a"].eq(winner), candidates["model_b"], candidates["model_a"])
            chosen[f"best_{label}"] = winner
            chosen[f"equivalent_to_{label}"] = "+".join(sorted(alternatives))
        recommendations.append(chosen)
    return pd.DataFrame(recommendations)


def _configuration_skill(errors, keys):
    mse = errors.groupby([*keys, "model"], observed=True)["sq_error"].mean().unstack("model")
    return 1 - mse.div(mse["damped_persistence"], axis=0)


def selection_front(errors, scores, costs, fold_5_start):
    """Rebuild the validation Pareto front using the original runtime reference."""
    if set(costs["model"]) != set(INDIVIDUALS + RECIPES) or costs["model"].duplicated().any():
        raise ValueError("The Pareto comparison needs a unique archived cost entry for every candidate.")
    errors = errors.assign(late=errors["target_date"].ge(pd.Timestamp(fold_5_start)))
    periods = _configuration_skill(errors, ["regime", "late", *CONFIG]).groupby(level=["regime", "late"]).mean()
    periods = periods.stack().rename("skill").unstack("late").rename(columns={False: "early_skill", True: "late_skill"})
    periods["stability_range"] = (periods["early_skill"] - periods["late_skill"]).abs()
    regions = _configuration_skill(errors, ["regime", "region"])
    region_variation = regions.groupby(level="regime").std().stack().rename("regional_skill_sd")
    worst_region = regions.groupby(level="regime").aggregate(lambda skill: skill.idxmin()[1])
    worst_region = worst_region.stack().rename("lowest_skill_region")
    positive = _configuration_skill(errors, ["regime", *CONFIG]).gt(0).groupby(level="regime").mean()
    positive = positive.stack().rename("share_positive_configurations")
    observed = errors["reference_observed"].le(-1)
    predicted = errors["predicted"].le(-1)
    events = errors[["regime", "model"]].assign(
        observed=observed, predicted=predicted, hit=observed & predicted, union=observed | predicted,
    ).groupby(["regime", "model"], observed=True).sum()
    diagnostics = events.assign(
        probability_of_detection=events["hit"] / events["observed"].replace(0, np.nan),
        false_alarm_ratio=1 - events["hit"] / events["predicted"].replace(0, np.nan),
        critical_success_index=events["hit"] / events["union"].replace(0, np.nan),
    ).rename(columns={"observed": "observed_droughts", "predicted": "predicted_droughts"})
    table = scores.set_index(["regime", "model"]).join(
        [periods, region_variation, worst_region, positive, diagnostics.drop(columns=["hit", "union"])],
    ).reset_index().merge(costs, on="model", validate="many_to_one")
    times = table["historical_prediction_seconds"]
    table["pareto_cost"] = times.fillna(times.median())
    table["cost_available"] = times.notna()
    fronts = []
    objectives = ["rmse", "stability_range", "pareto_cost"]
    for _, group in table.groupby("regime", observed=True):
        values = group[objectives].to_numpy()
        dominates = (values[:, None] <= values[None, :]).all(axis=2) & (values[:, None] < values[None, :]).any(axis=2)
        fronts.append(group.assign(pareto_front=~dominates.any(axis=0)))
    return pd.concat(fronts, ignore_index=True)


def confirmatory_results(predictions, test_pairs, config, *, partition, costs=None):
    """Evaluate one period and retain the original selection and test families."""
    study, settings = config["study"], config["confirmatory"]
    configurations = len(study["indices"]) * len(study["scales"]) * len(study["leads"])
    if partition == "selection":
        start, end, months = study["selection_start"], study["selection_end"], 61
        pairs = _selection_pairs()
    elif partition == "test":
        start, end, months = study["test_start"], study["test_end"], 60
        pairs = test_pairs
    else:
        raise ValueError("Choose the common selection window or the confirmation test.")
    frame = _period(predictions, start, end, partition, months, configurations, study["regions"])
    errors = paired_errors(frame, target_tolerance=settings["target_tolerance"])
    scores = score_forecasts(errors, "damped_persistence")
    contrasts, dm = compare_sealed_pairs(errors, pairs, study, settings)
    results = {"predictions": frame, "scores": scores, "contrasts": contrasts, "diebold_mariano": dm}
    if partition == "selection":
        results["decisions"] = _nominal_selection(scores, contrasts, settings)
        if costs is not None:
            front = selection_front(errors, scores, costs, study["folds"]["fold_5"][0])
            on_front = front.loc[front["pareto_front"]].groupby("regime")["model"].agg(lambda names: "+".join(sorted(names)))
            results["decisions"] = results["decisions"].merge(on_front.rename("pareto_front"), on="regime", validate="one_to_one")
            results["pareto"] = front
    return results
