"""Schedule the attribution calculations by configuration and time block."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import pandas as pd

from .attribution_workflow import TREE_MODELS, run_tree_diagnostics
from .predictions import CONFIG


def _run_batch(batch):
    args, options, deadline = batch
    seconds = None if deadline is None else max(0, deadline - perf_counter())
    return run_tree_diagnostics(*args, **options, time_limit_seconds=seconds)


def run_attribution_batches(
    root, prepared, forecast_dir, output, config, *,
    stage, section, variant, winners, selected_effects, threads, workers, time_limit_seconds,
    models=TREE_MODELS,
):
    """Distribute individual folds so a costly configuration can use several workers."""
    options = {
        "stage": stage, "section": section, "variant": variant, "winners": winners,
        "selected_effects": selected_effects, "threads": threads, "models": models,
    }
    args = (root, prepared, forecast_dir, output, config)
    if not 1 <= workers * threads <= 8 or min(workers, threads) < 1:
        raise ValueError("Use between one and eight computational threads.")
    if workers == 1:
        return run_tree_diagnostics(*args, **options, time_limit_seconds=time_limit_seconds)

    study = config["study"]
    keys = list(product(study["indices"], study["scales"], study["leads"]))
    if section == "effects" and winners is not None:
        chosen = winners.loc[winners["model"].isin(models), CONFIG]
        keys = list(chosen.itertuples(index=False, name=None))
        if not keys:
            raise ValueError("The selected families have no validation-selected effects.")
    partitions = ["test"] if stage == "test" else list(study["folds"])
    order = pd.read_csv(root / "config/catboost_parameters.csv").set_index(CONFIG)
    # Use the registered boosting settings to start expensive fits first.
    keys.sort(key=lambda key: order.at[key, "iterations"] * 2 ** order.at[key, "depth"], reverse=True)
    deadline = None if time_limit_seconds is None else perf_counter() + time_limit_seconds
    batches = [
        (args, options | {"units": {(*key, fold, model) for model in models}}, deadline)
        for key, fold in product(keys, partitions)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_run_batch, batches))
    tables, fits, receipts = zip(*parts, strict=True)
    if any(receipt != receipts[0] for receipt in receipts):
        raise ValueError("The folds used different benchmark inputs or validation choices.")
    combined = {
        name: pd.concat([table[name] for table in tables if name in table], ignore_index=True)
        for name in tables[0]
    }
    return combined, pd.concat(fits, ignore_index=True), receipts[0]
