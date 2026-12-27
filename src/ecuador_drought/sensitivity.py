"""Compare index fitting periods, distribution tails and regional assignments."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm
from sklearn.metrics import adjusted_rand_score

from .predictions import CONFIG
from .regional_evaluation import original_index_scale


def compare_membership(reference, alternative):
    """Align alternate labels to the reference within each network and jointly."""
    keys = ["index", "station"]
    fields = [*keys, "region"]
    paired = reference[fields].merge(
        alternative[fields], on=keys, how="outer", validate="one_to_one",
        suffixes=("_reference", "_alternative"), indicator=True,
    )
    if not paired["_merge"].eq("both").all():
        raise ValueError("The alternative regionalization must map the same stations.")
    paired = paired.drop(columns="_merge")
    comparisons, records = [], []
    groups = [*paired.groupby("index", observed=True), ("all", paired)]
    for network, data in groups:
        first, second = data["region_reference"], data["region_alternative"]
        counts = pd.crosstab(first, second)
        rows, columns = linear_sum_assignment(-counts.to_numpy())
        mapping = dict(zip(counts.columns[columns], counts.index[rows], strict=True))
        aligned = second.map(mapping)
        if aligned.isna().any():
            raise ValueError("The regionalizations must contain the same number of classes.")
        changed = first.ne(aligned)
        records.append({
            "index": network, "stations": len(data), "adjusted_rand": adjusted_rand_score(first, second),
            "reassigned": int(changed.sum()), "share_reassigned": changed.mean(),
        })
        if network != "all":
            comparisons.append(data.assign(aligned_region=aligned, reassigned=changed))
    return pd.concat(comparisons, ignore_index=True), pd.DataFrame(records)


def index_tail_support(values, parameters, config, *, sample_bound):
    """Count values at their station-month clipping limit and beyond drought thresholds."""
    keys = ["index", "scale", "station", "calendar_month"]
    data = values.dropna(subset="value").assign(calendar_month=lambda frame: frame["month"].dt.month)
    data = data.merge(parameters[[*keys, "sample_size"]], on=keys, how="left", validate="many_to_one")
    if data["sample_size"].isna().any():
        raise ValueError("Each index value needs its distribution fitting support.")
    floor = config["indices"]["probability_floor"]
    epsilon = np.maximum(floor, 0.5 / (data["sample_size"] + 1)) if sample_bound else floor
    cap = norm.isf(epsilon)
    data["at_cap"] = np.isclose(data["value"].abs(), cap, rtol=0, atol=1e-10)
    data["severe"] = data["value"].le(-1.5)
    data["extreme"] = data["value"].le(-2.0)
    table = data.groupby(["index", "scale"], observed=True).agg(
        values=("value", "size"), minimum=("value", "min"), maximum=("value", "max"),
        at_cap=("at_cap", "sum"), severe=("severe", "sum"), extreme=("extreme", "sum"),
    )
    return table.assign(share_at_cap=table["at_cap"] / table["values"]).reset_index()


def extreme_support(forecasts, moments):
    """Report categorical detection at −1 and −1.5 and exposure at −2."""
    inputs = forecasts.assign(standardized_observed=forecasts["observed"])
    frame = original_index_scale(inputs, moments)
    frame["regime"] = np.where(frame["scale"].gt(frame["lead"]), "partial", "none")
    keys = ["model", *CONFIG, "region", "regime"]
    tables = []
    for threshold in (-1.0, -1.5, -2.0):
        observed, predicted = frame["observed"].le(threshold), frame["predicted"].le(threshold)
        cases = frame[keys].assign(
            observed=observed, predicted=predicted, hit=observed & predicted,
            standardized_observed=frame["standardized_observed"].le(threshold),
        )
        rows = cases.groupby(keys, observed=True).sum().join(cases.groupby(keys, observed=True).size().rename("cases"))
        if threshold > -2.0:
            rows["probability_of_detection"] = rows["hit"] / rows["observed"].replace(0, np.nan)
            rows["false_alarm_ratio"] = 1 - rows["hit"] / rows["predicted"].replace(0, np.nan)
        tables.append(rows.reset_index().assign(threshold=threshold))
    return pd.concat(tables, ignore_index=True)
