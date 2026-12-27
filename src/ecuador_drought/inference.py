"""Paired moving-block inference for the sealed confirmatory comparisons."""

import hashlib

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

from .predictions import CONFIG


def holm(p_values):
    """Control family-wise error for one complete family of p-values."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.maximum.accumulate((len(order) - np.arange(len(order))) * p_values[order])
    result = np.empty(len(order))
    result[order] = np.minimum(adjusted, 1.0)
    return result


def _block_weights(months, length, reps, seed):
    """Count month multiplicities in non-circular moving-block resamples."""
    if not 1 <= length <= months:
        raise ValueError(f"Block length {length} exceeds the available {months} months.")
    rng = np.random.default_rng(seed)
    n_blocks = (months + length - 1) // length
    starts = rng.integers(0, months - length + 1, size=(reps, n_blocks))
    indices = (starts[:, :, None] + np.arange(length)).reshape(reps, -1)[:, :months]
    weights = np.zeros((reps, months), dtype=float)
    np.add.at(weights, (np.repeat(np.arange(reps), months), indices.ravel()), 1.0)
    return weights


def _monthly_matrices(data, regions):
    """Assemble squared losses and support by month, configuration and model."""
    dates = pd.date_range(data["target_date"].min(), data["target_date"].max(), freq="MS")
    configs = pd.MultiIndex.from_frame(data[CONFIG].drop_duplicates().sort_values(CONFIG))
    matrices = {}
    for model, rows in data.groupby("model", observed=True):
        loss = rows.groupby(["target_date", *CONFIG], observed=True)["sq_error"].agg(["sum", "count"])
        summed = loss["sum"].unstack(CONFIG).reindex(index=dates, columns=configs).to_numpy()
        count = loss["count"].unstack(CONFIG).reindex(index=dates, columns=configs).to_numpy()
        if not np.isfinite(summed).all() or not np.all(count == regions):
            raise ValueError(f"Incomplete monthly coverage for {model}.")
        matrices[model] = summed, count
    return dates, matrices


def _dm_hac(loss_delta, lag):
    """Compute the Diebold-Mariano statistic with Bartlett weights."""
    n = len(loss_delta)
    centered = loss_delta - loss_delta.mean()
    variance = np.dot(centered, centered) / n
    for step in range(1, lag + 1):
        covariance = np.dot(centered[step:], centered[:-step]) / n
        variance += 2 * (1 - step / (lag + 1)) * covariance
    if variance <= 0:
        return np.nan, np.nan
    statistic = loss_delta.mean() / np.sqrt(variance / n)
    return statistic, 2 * t_dist.sf(abs(statistic), df=n - 1)


def compare_sealed_pairs(errors, pairs, study, settings):
    """Use the same sampled dates for all models and adjust all sealed comparisons."""
    partition = errors["partition"].iat[0]
    if partition not in {"selection", "test"}:
        raise ValueError("Sealed contrasts require the selection or the test partition.")
    prefix = "pesos_bloque" if partition == "selection" else "pesos_bloque_test"
    pair_keys = ["model_a", "model_b", "regime"]
    if pairs.empty or pairs.duplicated(pair_keys).any():
        raise ValueError("A complete family of unique sealed pairs is required.")
    results, dm_results = [], []
    for regime, rows in errors.groupby("regime", observed=True):
        dates, matrix = _monthly_matrices(rows, study["regions"])
        # The seed text is part of the archived sampling contract.
        label = {"none": "f_obs = 0", "partial": "f_obs > 0"}[regime]
        weights = {}
        for length in settings["block_lengths"]:
            identifier = f"{study['seed']}:{prefix}:{label}:{length}"
            seed = int(hashlib.sha256(identifier.encode()).hexdigest()[:8], 16)
            weights[length] = _block_weights(len(dates), length, settings["bootstrap_reps"], seed)
        point = {name: np.sqrt(s.sum(axis=0) / n.sum(axis=0)).mean() for name, (s, n) in matrix.items()}
        samples = {
            length: {name: np.sqrt((weight @ s) / (weight @ n)).mean(axis=1) for name, (s, n) in matrix.items()}
            for length, weight in weights.items()
        }
        for pair in pairs.loc[pairs["regime"].eq(regime), pair_keys].itertuples(index=False):
            a, b, _ = pair
            delta = point[a] - point[b]
            ids = {"model_a": a, "model_b": b, "regime": regime}
            for length, per_model in samples.items():
                dist = per_model[a] - per_model[b]
                centered = dist - delta
                margin = settings["equivalence_margin"]
                lower = np.sum(centered >= delta + margin)
                upper = np.sum(centered <= delta - margin)
                ci95 = 2 * delta - np.quantile(dist, [0.975, 0.025])
                ci90 = 2 * delta - np.quantile(dist, [0.95, 0.05])
                results.append({
                    **ids, "block_months": length, "rmse_difference": delta,
                    "superiority_p": (1 + np.sum(abs(centered) >= abs(delta))) / (len(dist) + 1),
                    "equivalence_p": (1 + max(lower, upper)) / (len(dist) + 1),
                    "ci95_low": ci95[0], "ci95_high": ci95[1],
                    "ci90_low": ci90[0], "ci90_high": ci90[1],
                })
            sa, na = matrix[a]
            sb, nb = matrix[b]
            monthly = sa.sum(axis=1) / na.sum(axis=1) - sb.sum(axis=1) / nb.sum(axis=1)
            for lag in settings["hac_lags"]:
                statistic, probability = _dm_hac(monthly, lag)
                dm_results.append({**ids, "hac_lag": lag, "dm_statistic": statistic, "dm_p": probability})

    result = pd.DataFrame(results)
    if len(result) != len(pairs) * len(settings["block_lengths"]):
        raise ValueError("Some members of the sealed family were not evaluated.")
    for test in ("superiority", "equivalence"):
        result[f"{test}_holm_p"] = result.groupby("block_months")[f"{test}_p"].transform(holm)
    superior = result["superiority_holm_p"].lt(settings["alpha"])
    equivalent = result["equivalence_holm_p"].lt(settings["alpha"])
    result["classification"] = np.select(
        [superior & equivalent, superior, equivalent],
        ["small_precise_difference", "superiority", "equivalence"],
        default="inconclusive",
    )
    result["lower_rmse_model"] = np.where(result["rmse_difference"] < 0, result["model_a"], result["model_b"])
    dm = pd.DataFrame(dm_results)
    dm["dm_holm_p"] = dm["dm_p"].fillna(1).groupby(dm["hac_lag"]).transform(holm)
    return result, dm
