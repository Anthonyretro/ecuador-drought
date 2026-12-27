"""Assemble observed, spatial and climate evidence for monthly Climatol flags."""

import numpy as np
import pandas as pd


OUTLIER_FIELDS = {
    "Code": "station", "Date": "month", "Observed": "climatol_input",
    "Estimated": "climatol_estimate", "Anomaly (std.devs.)": "standardized_anomaly", "Deleted": "climatol_flag",
}
REVIEW_KEY = ["variable", "station", "month"]
RESTORE_ACTIONS = {"restore_supported", "restore_precaution"}


def read_outliers(path):
    """Read native flags and retain one review case per station and month."""
    events = pd.read_csv(path, usecols=list(OUTLIER_FIELDS)).rename(columns=OUTLIER_FIELDS)
    events["month"] = pd.to_datetime(events["month"], format="%Y-%m-%d")
    if events[["station", "month", "climatol_flag"]].isna().any().any() or not events["month"].dt.is_month_start.all():
        raise ValueError("Each Climatol flag requires a station and a monthly date.")
    events["reports"] = events.groupby(["station", "month"])["station"].transform("size")
    # Keep the last deleted entry when Climatol reported a cell repeatedly during iteration.
    return (
        events.assign(deleted=events["climatol_flag"].ne(0))
        .sort_values("deleted", kind="stable")
        .drop_duplicates(["station", "month"], keep="last")
        .drop(columns="deleted")
        .sort_values(["station", "month"])
        .reset_index(drop=True)
    )


def _nearby_stations(metadata):
    coords = np.deg2rad(metadata[["latitude", "longitude"]].to_numpy())
    difference = coords[:, None, :] - coords[None, :, :]
    haversine = np.sin(difference[:, :, 0] / 2) ** 2
    haversine += np.cos(coords[:, None, 0]) * np.cos(coords[None, :, 0]) * np.sin(difference[:, :, 1] / 2) ** 2
    distance = 2 * 6371 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    np.fill_diagonal(distance, np.inf)
    order = np.argsort(distance, axis=1, kind="stable")[:, :3]
    return metadata.index.to_numpy()[order], np.take_along_axis(distance, order, axis=1)


def review_outliers(monthly, imputed, adjusted, outliers, metadata, climate, training_end):
    """Match flags to their original month and compare them with three nearby stations."""
    if not (monthly.index.equals(imputed.index) and monthly.index.equals(adjusted.index)):
        raise ValueError("Monthly precipitation and temperature stages have different calendars.")
    if not (set(monthly) == set(imputed) == set(adjusted)):
        raise ValueError("Monthly precipitation and temperature stages have different networks.")
    coords = metadata.reindex(monthly.columns)
    if coords[["latitude", "longitude", "elevation"]].isna().any().any():
        raise ValueError("Complete coordinates are required for the monthly neighbor review.")
    if not outliers["station"].isin(monthly.columns).all() or not outliers["month"].isin(monthly.index).all():
        raise ValueError("Climatol flagged a station or month outside the input matrix.")
    if not monthly.columns.is_unique or not monthly.index.is_unique or len(coords) < 4:
        raise ValueError("The review requires unique station-months and at least four stations.")
    peers, distances = _nearby_stations(coords)
    training = monthly.loc[:pd.Timestamp(training_end)]
    records = []
    for case in outliers.itertuples(index=False):
        month, station = case.month, case.station
        pos = coords.index.get_loc(station)
        neighbors = peers[pos]
        values = imputed.loc[month, neighbors].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Imputation did not leave three complete neighboring series.")
        original = monthly.at[month, station]
        home = training.loc[training.index.month == month.month, station]
        neighbor_max = np.max(values)
        row = {
            **case._asdict(), "original": original, "homogenized": adjusted.at[month, station],
            "imputed": imputed.at[month, station], "oni": climate.at[month, "oni"],
            "latitude": coords.at[station, "latitude"], "longitude": coords.at[station, "longitude"],
            "elevation": coords.at[station, "elevation"], "station_monthly_median": home.median(),
            "station_monthly_p05": home.quantile(0.05), "station_monthly_p95": home.quantile(0.95),
            "neighbor_median": np.median(values), "neighbor_max": neighbor_max,
            "observation_to_neighbor_max": original / neighbor_max if neighbor_max > 0 else np.nan,
            "difference_from_neighbor_median": original - np.median(values),
        }
        for number, (peer, distance, value) in enumerate(zip(neighbors, distances[pos], values, strict=True), 1):
            row[f"neighbor_{number}"] = peer
            row[f"neighbor_{number}_km"] = distance
            row[f"neighbor_{number}_elevation_difference"] = abs(coords.at[station, "elevation"] - coords.at[peer, "elevation"])
            row[f"neighbor_{number}_value"] = value
            row[f"neighbor_{number}_observed"] = pd.notna(monthly.at[month, peer])
        records.append(row)
    return pd.DataFrame(records)


def apply_review(matrices, evidence, decisions):
    """Apply a complete station-month review without changing cells outside it."""
    fields = [*REVIEW_KEY, "action", "reason"]
    declared = decisions[fields].copy()
    declared["month"] = pd.to_datetime(declared["month"])
    if declared[fields].isna().any().any() or declared["reason"].str.strip().eq("").any():
        raise ValueError("Every review decision requires an action and reason.")
    if not declared["action"].isin({"keep_homogenized", *RESTORE_ACTIONS}).all():
        raise ValueError("The review contains an unknown action.")
    review = evidence.merge(declared, on=REVIEW_KEY, how="outer", indicator=True, validate="one_to_one")
    if not review["_merge"].eq("both").all():
        raise ValueError("The review decisions do not cover the exact set of Climatol flags.")
    review = review.drop(columns="_merge")
    restoration = review["action"].isin(RESTORE_ACTIONS)
    if review.loc[restoration, "original"].isna().any():
        raise ValueError("A review cannot restore a missing original observation.")
    review["curated"] = review["homogenized"].where(~restoration, review["original"])
    review["value_changed"] = review["curated"].ne(review["homogenized"])
    result = {name: matrix.copy() for name, matrix in matrices.items()}
    for row in review.loc[restoration].itertuples(index=False):
        result[row.variable].at[row.month, row.station] = row.original
    return result, review
