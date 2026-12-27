"""Assess the available station network beyond the historical forecast period."""

import pandas as pd

from .observations import monthly_observations


def _raw_daily(path, stations, dates):
    """Collapse source intervals to days while preserving missing dates and duplicate policy."""
    data = pd.read_parquet(path)
    data = data.loc[~data.index.duplicated()].reindex(columns=stations)
    data.index = pd.to_datetime(data.index)
    return data.resample("D").mean().reindex(dates)


def _constant_rain_run(rain):
    active = rain.notna() & rain.ne(0)
    start = ~active | rain.ne(rain.shift())
    return int(active.groupby(start.cumsum()).sum().max())


def external_coverage(paths, membership, config):
    """Reapply the daily completeness rule and count stable station intersections."""
    settings = config["external_support"]
    first, ends = settings["first_year"], settings["last_years"]
    dates = pd.date_range(f"{first}-01-01", f"{max(ends)}-12-31", freq="D")
    stations = sorted(membership["station"].unique())
    spei = sorted(membership.loc[membership["index"].eq("SPEI"), "station"].unique())
    inputs = {variable: _raw_daily(paths[variable], names, dates) for variable, names in (
        ("precipitation", stations), ("temperature_max", spei), ("temperature_min", spei),
    )}
    complete = {name: monthly_observations(data, "mean", config["observations"]).notna() for name, data in inputs.items()}
    rain = complete["precipitation"]
    thermal = rain[spei] & complete["temperature_max"] & complete["temperature_min"]
    constant = inputs["precipitation"].apply(_constant_rain_run)
    annual = []
    for index, network in (("SPI", rain), ("SPEI", thermal)):
        valid_months = network.groupby(network.index.year).sum().rename_axis(index="year", columns="station")
        records = valid_months.stack().rename("valid_months").reset_index().assign(index=index)
        locations = membership.loc[membership["index"].eq(index), ["station", "region"]]
        annual.append(records.merge(locations, on="station", validate="many_to_one"))
    coverage = pd.concat(annual, ignore_index=True)
    coverage["complete_year"] = coverage["valid_months"].eq(12)
    coverage["longest_constant_nonzero_rain"] = coverage["station"].map(constant)
    coverage["possible_sensor_issue"] = coverage["longest_constant_nonzero_rain"].ge(settings["constant_days"])
    windows = []
    for index, network in coverage.groupby("index", observed=True):
        for end in ends:
            subset = network.loc[network["year"].between(first, end)]
            eligible = subset.groupby("station", observed=True)["complete_year"].all()
            selected = subset.loc[subset["station"].map(eligible)]
            windows.append({
                "index": index, "start_year": first, "end_year": end, "stations": selected["station"].nunique(),
                "regions": "+".join(sorted(selected["region"].unique())),
                "possible_sensor_issues": selected.loc[selected["possible_sensor_issue"], "station"].nunique(),
            })
    return coverage, pd.DataFrame(windows)
