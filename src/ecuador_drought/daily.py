"""Construct the daily station matrices used by monthly aggregation."""

import numpy as np
import pandas as pd


def _raw_matrix(path):
    """Read the archived wide matrix with timestamps stored in its index."""
    data = pd.read_parquet(path)
    if isinstance(data.index, pd.RangeIndex):
        raise ValueError(f"The station data in {path.name} need a time index.")
    data.index = pd.DatetimeIndex(pd.to_datetime(data.index))
    return data.sort_index()


def _daily_from_subdaily(path, name, calendar, rules):
    data = _raw_matrix(path)
    instant = pd.to_datetime(data.index, utc=True).tz_convert(rules["timezone"]).tz_localize(None)
    days = instant.normalize()
    use = (days >= calendar[0]) & (days <= calendar[-1])
    instant, days = instant[use], days[use]
    data = data.loc[use]
    if name == "rain":
        hours = instant.hour + instant.minute / 60 + instant.second / 3600
        scheduled = np.asarray(rules["observation_hours"])
        distance = np.abs(hours.to_numpy()[:, None] - scheduled)
        nearest = distance.argmin(axis=1)
        morning = (scheduled[nearest] == 7) & (distance.min(axis=1) <= rules["hour_tolerance"])
        # At a morning observation the accumulation belongs to the previous operational day.
        days = days - pd.to_timedelta(morning.astype(int), unit="day")

    low, high = rules[f"{name}_limits"]
    usable = data.where(data.ge(low) & data.le(high))
    grouped = usable.groupby(days, sort=True)
    valid = grouped.count().ge(rules["daily_min_readings"])
    output = grouped.sum() if name == "rain" else grouped.mean()
    output = output.where(valid & output.ge(low) & output.le(high)).reindex(calendar)
    return output


def _raw_daily_extreme(path, calendar):
    data = _raw_matrix(path)
    if data.index.has_duplicates:
        data = data.groupby(level=0).mean()
    # The archived completeness screen used the days present in each daily source.
    return data.loc[data.index.to_series().between(calendar[0], calendar[-1])]


def _qc_extreme(data, other_raw, mean, sense, limits):
    name = f"{sense}_temperature"
    low, high = limits[f"{name}_limits"]
    screened = data.where(data.ge(low) & data.le(high))
    screened = screened.loc[:, screened.isna().mean().le(limits["daily_missing_limit"])]
    tolerance = limits["thermal_tolerance"]
    other = other_raw.reindex_like(screened)
    mean = mean.reindex_like(screened)
    if sense == "max":
        inconsistent = screened.lt(other - tolerance) | screened.lt(mean - tolerance)
    else:
        inconsistent = screened.gt(other + tolerance) | screened.gt(mean + tolerance)
    return screened.mask(inconsistent)


def prepare_daily(paths, config):
    """Return rainfall and temperature matrices after the value-changing filters."""
    study, rules = config["study"], config["observations"]
    calendar = pd.date_range(study["period_start"], pd.Timestamp(study["test_end"]) + pd.offsets.MonthEnd(), freq="D")
    rain = _daily_from_subdaily(paths["precipitation"], "rain", calendar, rules)
    mean = _daily_from_subdaily(paths["temperature_instant"], "mean_temperature", calendar, rules)
    rain = rain.loc[:, rain.isna().mean().le(rules["daily_missing_limit"])]
    mean = mean.loc[:, mean.isna().mean().le(rules["daily_missing_limit"])]
    raw_max = _raw_daily_extreme(paths["temperature_max"], calendar)
    raw_min = _raw_daily_extreme(paths["temperature_min"], calendar)
    return {
        "rain": rain, "mean_temperature": mean,
        "max_temperature": _qc_extreme(raw_max, raw_min, mean, "max", rules),
        "min_temperature": _qc_extreme(raw_min, raw_max, mean, "min", rules),
    }
