"""Fit monthly drought indices for the reference and sensitivity analyses."""

import warnings

import numpy as np
import pandas as pd
from scipy import stats


FAMILIES = {
    "gamma": (stats.gamma, 2),
    "lognormal": (stats.lognorm, 2),
    "weibull": (stats.weibull_min, 2),
    "logistic": (stats.logistic, 2),
    "normal": (stats.norm, 2),
    "pearson3": (stats.pearson3, 3),
    "loglogistic": (stats.fisk, 3),
}


def _probabilities(values, distribution, params, zero_share, epsilon):
    if zero_share is None:
        return distribution.cdf(values, *params)
    mask = values > 0
    probs = np.full(len(values), zero_share / 2 if zero_share > 0 else epsilon)
    probs[mask] = zero_share + (1 - zero_share) * distribution.cdf(values[mask], *params)
    return probs


def _fit_distribution(values, family, positive, settings):
    """Fit one distribution and return BIC, probabilities and fitted parameters."""
    dist, n_params = FAMILIES[family]
    epsilon = settings["probability_floor"]
    zero_share = None
    if positive:
        mask = values > 0
        sample = values[mask]
        zero_share = float(np.mean(~mask))
        if len(sample) < max(8, settings["min_values"] // 2):
            raise ValueError("Too few positive observations.")
        params = dist.fit(sample, floc=0)
        density = dist.logpdf(sample, *params)
        continuous = max(1 - zero_share, epsilon)
        zero_mass = max(zero_share, epsilon)
        likelihood = np.sum(np.log(continuous) + density) + np.sum(~mask) * np.log(zero_mass)
        n_params += int(zero_share > 0)
    else:
        with warnings.catch_warnings():
            if family == "loglogistic":
                warnings.simplefilter("ignore", RuntimeWarning)
            params = dist.fit(values)
        likelihood = np.sum(dist.logpdf(values, *params))
    probs = _probabilities(values, dist, params, zero_share, epsilon)
    if not np.isfinite(likelihood) or not np.isfinite(probs).all() or not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("The fitted distribution has non-finite values.")
    return np.log(len(values)) * n_params - 2 * likelihood, probs, params, zero_share


def _monthly_score(sample, fitting, families, positive, settings, sample_bound):
    train = sample[fitting]
    if len(train) < settings["min_values"]:
        return np.full(len(sample), np.nan), "insufficient", None, None
    if np.std(train) < 1e-10:
        return np.zeros(len(sample)), "constant", None, None
    fits = []
    for name in families:
        try:
            bic, probability, params, zero_share = _fit_distribution(train, name, positive, settings)
        except (ValueError, RuntimeError, FloatingPointError, OverflowError):
            continue
        fits.append((bic, name, probability, params, zero_share))
    if fits:
        _, family, probability, params, zero_share = min(fits, key=lambda row: row[0])
        if len(train) != len(sample):
            probability = _probabilities(sample, FAMILIES[family][0], params, zero_share, settings["probability_floor"])
    else:
        family, params, zero_share = "empirical", None, None
        rank = pd.Series(train).rank(method="average").to_numpy()
        probability = (rank - 0.44) / (len(train) + 0.12)
        if len(train) != len(sample):
            support = pd.Series(probability, index=train).groupby(level=0).mean()
            probability = np.interp(sample, support.index.to_numpy(), support.to_numpy())
    floor = settings["probability_floor"]
    if sample_bound:
        floor = max(floor, 0.5 / (len(train) + 1))
    return stats.norm.ppf(np.clip(probability, floor, 1 - floor)), family, params, zero_share


def compute_station_indices(monthly, index_name, scales, settings, *, fit_end=None, sample_bound=True):
    """Fit each station, calendar month and scale using the selected fitting period."""
    families = settings[index_name.lower() + "_families"]
    months = monthly.index.month.to_numpy()
    fitting = np.ones(len(months), dtype=bool) if fit_end is None else monthly.index <= pd.Timestamp(fit_end)
    frames, fits = [], []
    for scale in scales:
        accumulated = monthly.rolling(scale, min_periods=scale).sum()
        for station in accumulated:
            values = accumulated[station].to_numpy()
            scores = np.full(len(values), np.nan)
            for month in range(1, 13):
                use = (months == month) & np.isfinite(values)
                fit = fitting[use]
                scores[use], family, params, zero_share = _monthly_score(
                    values[use], fit, families, index_name == "SPI", settings, sample_bound,
                )
                fits.append({
                    "index": index_name, "scale": scale, "station": station, "calendar_month": month,
                    "family": family, "sample_size": int(fit.sum()), "parameters": params,
                    "zero_probability": zero_share,
                })
            frames.append(pd.DataFrame({
                "index": index_name, "scale": scale, "station": station, "month": monthly.index, "value": scores,
            }))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(fits)
