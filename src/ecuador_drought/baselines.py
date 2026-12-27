"""Generate climatology, persistence and damped persistence."""

import numpy as np
import pandas as pd

from .predictions import BASELINES, CASE, CONFIG, validate_predictions
from .preparation import split_calendar


def training_calendar(config, protocol):
    """Set the last eligible training target for each accumulation scale and horizon."""
    calendar = split_calendar(config)
    blocks = []
    for lead in config["study"]["leads"]:
        block = calendar.assign(lead=lead)
        if protocol == "confirmatory":
            issue = block["validation_start"] - pd.DateOffset(months=lead)
            block["last_training_target"] = block["last_training_target"].where(
                block["last_training_target"].le(issue), issue,
            )
        blocks.append(block)
    if protocol not in {"global", "confirmatory"}:
        raise ValueError(f"Unknown forecasting protocol: {protocol}")
    return pd.concat(blocks, ignore_index=True)


def _damping(train, group, protocol):
    columns = ["target", "target_lag_00"]
    if protocol == "global":
        correlation = train.groupby(group, observed=True)[columns].corr()
        return correlation.xs("target", level=-1)["target_lag_00"].rename("rho").reset_index()
    return (
        train.groupby(group, observed=True)[columns]
        .apply(lambda series: np.corrcoef(series["target"], series["target_lag_00"])[0, 1])
        .rename("rho").reset_index()
    )


def fit_baselines(table, config, protocol, variant):
    """Forecast each block with climatology, persistence, and a train-only damping factor."""
    group = [*CONFIG, "region"]
    records, damping = [], []
    for partition, cutoffs in training_calendar(config, protocol).groupby("partition", sort=False):
        if protocol == "confirmatory" and partition in {"fold_1", "fold_2"}:
            continue
        train = table.merge(cutoffs[["scale", "lead", "last_training_target"]], on=["scale", "lead"], validate="many_to_one")
        train = train.loc[train["target_date"].le(train["last_training_target"])]
        rho = _damping(train, group, protocol)
        evaluation = table.loc[table["partition"].eq(partition)].merge(
            rho, on=group, how="left", validate="many_to_one",
        )
        if len(rho) != len(evaluation[group].drop_duplicates()) or not evaluation["rho"].between(-1, 1).all():
            raise ValueError(f"Incomplete damping estimates in {partition}.")
        values = [np.zeros(len(evaluation)), evaluation["target_lag_00"], evaluation["rho"] * evaluation["target_lag_00"]]
        for model, predicted in zip(BASELINES, values, strict=True):
            records.append(evaluation[CASE].assign(
                protocol=protocol, variant=variant, model=model, observed=evaluation["target"], predicted=predicted,
            ))
        counts = train.groupby(group, observed=True).size().rename("training_rows").reset_index()
        damping.append(rho.merge(counts, on=group, validate="one_to_one").assign(partition=partition))
    predictions = validate_predictions(pd.concat(records, ignore_index=True))
    return predictions, pd.concat(damping, ignore_index=True)
