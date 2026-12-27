"""Prepare the historical monthly inputs from quality-controlled observations."""

import numpy as np
import pandas as pd


def read_station_metadata(path):
    """Average available coordinates and retain the first recorded station labels."""
    columns = {
        "codigo": "station", "punto_obs": "station_name", "latitud": "latitude",
        "longitud": "longitude", "altitud": "elevation", "tipo_estacion": "station_type",
    }
    rows = pd.read_csv(path, usecols=list(columns)).rename(columns=columns)
    grouped = rows.groupby("station", sort=True)
    coordinates = grouped[["latitude", "longitude", "elevation"]].mean()
    return coordinates.join(grouped[["station_name", "station_type"]].first().fillna(""))


def read_quality_controlled_days(path, start, end):
    """Read the local daily archive and fill gaps in its calendar with missing values."""
    data = pd.read_parquet(path)
    day_field = "day" if "day" in data else "fecha"
    days = pd.to_datetime(data.pop(day_field)).dt.normalize()
    data = data.apply(pd.to_numeric, errors="raise").groupby(days, sort=True).mean()
    return data.reindex(pd.date_range(start, end, freq="D")).rename_axis("day")


def _missing_runs(missing):
    longest = np.zeros(missing.shape[1], dtype=int)
    current = longest.copy()
    for day in missing:
        current = np.where(day, current + 1, 0)
        longest = np.maximum(longest, current)
    return longest


def monthly_observations(daily, method, limits):
    """Apply the study's limit on total and consecutive missing days."""
    rows = []
    for month, days in daily.groupby(daily.index.to_period("M")):
        missing = days.isna().to_numpy()
        valid = (missing.sum(axis=0) <= limits["max_missing_days"]) & (
            _missing_runs(missing) < limits["max_consecutive_missing_days"]
        )
        values = days.sum(axis=0) if method == "sum" else days.mean(axis=0)
        rows.append(values.where(valid).rename(month.to_timestamp()))
    # The archived monthly matrices stored double precision after daily aggregation.
    return pd.DataFrame(rows, dtype=float).rename_axis("month")


def prepare_monthly(paths, config):
    """Prepare the SPI rainfall network and the common SPEI input network."""
    limits = config["observations"]
    first = config["study"]["period_start"]
    last = pd.Timestamp(config["study"]["test_end"]) + pd.offsets.MonthEnd()
    monthly, records = {}, []
    for name in ("rain", "mean_temperature", "max_temperature", "min_temperature"):
        daily = read_quality_controlled_days(paths[f"daily_{name}"], first, last)
        initial = len(daily.columns)
        if name == "rain":
            daily = daily.drop(columns=limits["excluded_rain_stations"])
        values = monthly_observations(daily, "sum" if name == "rain" else "mean", limits)
        monthly[name] = values.loc[:, values.isna().mean().le(limits["max_missing_month_fraction"])]
        records.append({
            "variable": name, "source_stations": initial, "after_daily_decisions": len(daily.columns),
            "after_monthly_filter": len(monthly[name].columns),
        })
    common = sorted(set(monthly["rain"]) & set(monthly["max_temperature"]) & set(monthly["min_temperature"]))
    maximum = monthly["max_temperature"][common]
    minimum = monthly["min_temperature"][common]
    mean = monthly["mean_temperature"].reindex(columns=common)
    derived = sorted(set(common) - set(monthly["mean_temperature"]))
    mean[derived] = (maximum[derived] + minimum[derived]) / 2
    products = {
        "rain_spi": monthly["rain"], "rain_spei": monthly["rain"][common],
        "mean_temperature": mean, "max_temperature": maximum, "min_temperature": minimum,
    }
    return products, pd.DataFrame(records), derived


def read_monthly_checkpoint(path):
    """Load a station matrix with canonical month starts or legacy date columns."""
    data = pd.read_parquet(path)
    if "month" in data:
        months = pd.DatetimeIndex(pd.to_datetime(data.pop("month"))).astype("datetime64[ns]")
        if not months.is_month_start.all():
            raise ValueError("A corrected matrix must use the first day of each month.")
    else:
        local = pd.DatetimeIndex(pd.to_datetime(data.pop("fecha_hora_local")))
        months = local.tz_localize(None).to_period("M").to_timestamp()
        data = data.drop(columns="fecha_hora_utc")
    data.index = months.rename("month")
    if data.index.has_duplicates or not data.index.is_monotonic_increasing:
        raise ValueError("Month starts must be unique and in chronological order.")
    return data


def reference_evapotranspiration(rain, mean, maximum, minimum, metadata_path):
    """Compute monthly Hargreaves–Samani reference evapotranspiration in millimetres."""
    inputs = (mean, maximum, minimum)
    if any(not table.index.equals(rain.index) for table in inputs):
        raise ValueError("Rainfall and temperature must share the same monthly calendar.")
    metadata = pd.read_csv(metadata_path, usecols=["codigo", "latitud"])
    metadata["latitud"] = pd.to_numeric(metadata["latitud"], errors="coerce")
    latitude = metadata.groupby("codigo")["latitud"].mean().dropna()
    names = sorted(set(rain) & set(maximum) & set(minimum) & set(latitude.index))
    months = rain.index
    days = months.days_in_month.to_numpy()
    day_of_year = (months + pd.to_timedelta(days // 2, unit="D")).dayofyear.to_numpy()
    angle = 2 * np.pi * day_of_year / 365
    inverse_distance = 1 + 0.033 * np.cos(angle)
    declination = 0.409 * np.sin(angle - 1.39)

    output = {}
    for station in names:
        phi = np.deg2rad(latitude[station])
        sunset = np.arccos(np.clip(-np.tan(phi) * np.tan(declination), -1, 1))
        radiation = 0.408 * ((24 * 60 / np.pi) * 0.0820 * inverse_distance * (
            sunset * np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.sin(sunset)
        ))
        high = maximum[station].to_numpy(dtype=float)
        low = minimum[station].to_numpy(dtype=float)
        average = mean[station].to_numpy(dtype=float) if station in mean else (high + low) / 2
        span = np.where(high >= low, high - low, np.nan)
        output[station] = 0.0023 * radiation * (average + 17.8) * np.sqrt(span) * days
    return pd.DataFrame(output, index=months)
