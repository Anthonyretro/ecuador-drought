"""Rebuild climate regions and their transfer to the precipitation network."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .observations import read_station_metadata, reference_evapotranspiration


COORDINATES = ["latitude", "longitude", "elevation"]


def precipitation_features(rain):
    """Summarize station totals, variability and seasonality."""
    annual = rain.groupby(rain.index.year).sum()
    climatology = rain.groupby(rain.index.month).mean()
    values = climatology.to_numpy()
    # A three-month rainy season may cross the December–January boundary.
    wettest = np.nanmax(values + np.roll(values, -1, axis=0) + np.roll(values, -2, axis=0), axis=0)
    total = climatology.sum()
    return pd.DataFrame({
        "rain_annual_mean": annual.mean(), "rain_annual_cv": _cv(annual),
        "rain_monthly_mean": rain.mean(), "rain_monthly_p95": rain.quantile(0.95),
        "rain_seasonal_cv": _cv(climatology), "rain_wettest_quarter_share": 100 * wettest / total.where(total.gt(0)),
        "rain_dry_month_share": 100 * rain.lt(20).mean(), "rain_wet_month_share": 100 * rain.ge(100).mean(),
    })


def _cv(values):
    mean = values.mean().abs()
    return values.std(ddof=0) / mean.where(mean.ge(1e-9))


def _temperature_features(mean, high, low):
    span = high - low
    climatology = mean.groupby(mean.index.month).mean()
    return pd.DataFrame({
        "temp_mean": mean.mean(), "temp_monthly_sd": mean.std(),
        "temp_seasonal_range": climatology.max() - climatology.min(), "temp_high_mean": high.mean(),
        "temp_low_mean": low.mean(), "temp_range_mean": span.mean(), "temp_range_sd": span.std(),
    })


def _water_balance_features(rain, eto):
    balance = rain - eto
    annual_eto = eto.groupby(eto.index.year).sum()
    annual_rain = rain.groupby(rain.index.year).sum()
    annual_balance = balance.groupby(balance.index.year).sum()
    annual_eto_mean = annual_eto.mean()
    return pd.DataFrame({
        "water_eto_annual_mean": annual_eto_mean, "water_eto_annual_cv": _cv(annual_eto),
        "water_eto_seasonal_cv": _cv(eto.groupby(eto.index.month).mean()),
        "water_eto_monthly_sd": eto.std(), "water_balance_annual_mean": annual_balance.mean(),
        "water_deficit_month_share": 100 * balance.lt(0).mean(),
        "water_deficit_mean": balance.where(balance.lt(0)).mean(),
        "water_aridity": annual_rain.mean() / annual_eto_mean.where(annual_eto_mean.gt(0)),
    })


def _drought_features(station_values, stations):
    records = {}
    keys = ["station", "index", "scale"]
    use = station_values.loc[station_values["station"].isin(stations) & station_values["scale"].isin([3, 12])]
    for (station, index, scale), rows in use.groupby(keys, observed=True, sort=True):
        values = rows.sort_values("month")["value"].to_numpy(float)
        valid = values[np.isfinite(values)]
        drought = np.isfinite(values) & (values <= -1)
        edges = np.flatnonzero(np.diff(np.r_[False, drought, False])).reshape(-1, 2)
        durations = edges[:, 1] - edges[:, 0]
        severity = [float(np.sum(np.abs(values[start:stop]))) for start, stop in edges]
        prefix = f"{index.lower()}{scale}_"
        features = {
            "drought_share": 100 * np.mean(valid <= -1) if len(valid) else np.nan,
            "severe_share": 100 * np.mean(valid <= -1.5) if len(valid) else np.nan,
            "mean_duration": durations.mean() if len(durations) else 0,
            "max_duration": durations.max(initial=0),
            "mean_severity": np.mean(severity) if severity else 0,
            "max_severity": max(severity, default=0),
        }
        records.setdefault(station, {}).update({prefix + name: value for name, value in features.items()})
    table = pd.DataFrame.from_dict(records, orient="index")
    order = [column for index in ("spi", "spei") for column in table if column.startswith(index)]
    return table.reindex(index=stations, columns=order)


def _reduce(features, limit):
    """Retain coordinates and remove a later descriptor when its correlation is high."""
    correlation = features.corr().abs()
    keep = []
    for position, name in enumerate(features):
        previous = correlation.index[:position].difference(COORDINATES)
        if name in COORDINATES or not correlation.loc[previous, name].gt(limit).any():
            keep.append(name)
    return features[keep]


def _weighted_descriptors(features, options):
    filled = features.fillna(features.median())
    reduced = _reduce(filled.loc[:, filled.std().ge(1e-12)], options["correlation_limit"])
    scaled = pd.DataFrame(StandardScaler().fit_transform(reduced), index=reduced.index, columns=reduced.columns)
    # Give each of the five descriptor groups the same total weight.
    groups = [
        [col for col in scaled if col in COORDINATES],
        [col for col in scaled if col.startswith("rain_")],
        [col for col in scaled if col.startswith("temp_")],
        [col for col in scaled if col.startswith("water_")],
        [col for col in scaled if col.startswith(("spi", "spei"))],
    ]
    for columns in groups:
        if columns:
            scaled[columns] *= np.sqrt(1 / len(columns))
    return scaled


def _project(values, variance, seed):
    pca = PCA(n_components=min(values.shape[0] - 1, values.shape[1]), random_state=seed)
    scores = pca.fit_transform(values)
    components = np.searchsorted(pca.explained_variance_ratio_.cumsum(), variance) + 1
    return scores[:, :max(2, components)]


def _two_stage(values, regions, seed):
    ward = fcluster(linkage(values, method="ward"), regions, criterion="maxclust")
    centers = pd.DataFrame(values).groupby(ward).mean().to_numpy()
    init, n_init = (centers, 1) if len(centers) == regions else ("k-means++", 50)
    return KMeans(n_clusters=regions, init=init, n_init=n_init, max_iter=1000, random_state=seed).fit_predict(values)


def _geo_labels(labels, coordinates):
    centers = coordinates.groupby(labels).mean()
    order = centers.sort_values(["longitude", "latitude", "elevation"], ascending=[True, False, True]).index
    return pd.Series(labels, index=coordinates.index).map({key: f"R{pos:02d}" for pos, key in enumerate(order, 1)})


def _mixture(values, options, regions, seed):
    model = GaussianMixture(
        n_components=regions, covariance_type=options["mixture_covariance"],
        reg_covar=options["mixture_regularization"], n_init=20, max_iter=1000, random_state=seed,
    )
    return model.fit(values).predict(values)


def _quality(values, labels):
    return {
        "silhouette": silhouette_score(values, labels),
        "calinski_harabasz": calinski_harabasz_score(values, labels),
        "davies_bouldin": davies_bouldin_score(values, labels),
    }


def _fit_reference(descriptors, options, regions, seed):
    values = _weighted_descriptors(descriptors, options).to_numpy()
    variance = options["pca_variance"]
    with threadpool_limits(limits=1):
        projected = _project(values, variance, seed)
        labels = _two_stage(projected, regions, seed)
        rng = np.random.default_rng(seed + 1000 + regions)
        sample_size = min(values.shape[1], max(2, int(np.ceil(values.shape[1] * options["stability_feature_share"]))))
        ari = []
        for _ in range(options["stability_repeats"]):
            selected = rng.choice(values.shape[1], size=sample_size, replace=False)
            samples = _project(values[:, selected], variance, seed)
            ari.append(adjusted_rand_score(labels, _two_stage(samples, regions, seed)))
    metrics = {
        "components": projected.shape[1], "descriptors": values.shape[1], "stability_ari": float(np.mean(ari)),
        **_quality(projected, labels),
    }
    return _geo_labels(labels, descriptors[COORDINATES]), metrics, values, projected


def _alternate_partitions(reference, values, projected, labels, metrics, options, regions, seed):
    """Reproduce the fixed eight-group alternatives used in the supplement."""
    ward = fcluster(linkage(values, method="ward"), regions, criterion="maxclust")
    rng = np.random.default_rng(seed + 3000 + regions)
    sample_size = min(values.shape[1], max(2, int(np.ceil(values.shape[1] * options["stability_feature_share"]))))
    with threadpool_limits(limits=1):
        mixture = _mixture(projected, options, regions, seed)
        ari = []
        for repetition in range(options["mixture_stability_repeats"]):
            selected = rng.choice(values.shape[1], size=sample_size, replace=False)
            samples = _project(values[:, selected], options["pca_variance"], seed)
            alternative = _mixture(samples, options, regions, seed + repetition)
            ari.append(adjusted_rand_score(mixture, alternative))
    scores = pd.DataFrame([
        {"method": "ward", **_quality(values, ward), "stability_ari": np.nan},
        {"method": "ward_kmeans", **_quality(projected, labels), "stability_ari": metrics["stability_ari"]},
        {"method": "gaussian_mixture", **_quality(projected, mixture), "stability_ari": float(np.mean(ari))},
    ])
    fields = {
        "ward": ward, "ward_kmeans": labels, "gaussian_mixture": _geo_labels(mixture, reference[COORDINATES]),
    }
    assignments = pd.DataFrame(fields, index=reference.index).rename_axis("station").reset_index()
    return scores, assignments


def _distances(points, centers):
    return np.sqrt(((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))


def _affinity_projection(reference, spi, centroids, labels, transfer, seed):
    """Project the joint standardized affinity space and its fixed centroids."""
    coordinates = ["pc1", "pc2"]
    combined = np.vstack([reference.to_numpy(), spi])
    pca = PCA(n_components=2, random_state=seed)
    projected = pca.fit_transform(combined)
    n_reference = len(reference)
    ref = pd.DataFrame(projected[:n_reference], index=reference.index, columns=coordinates)
    ref["region"] = labels
    rain = pd.DataFrame(projected[n_reference:], index=transfer.index, columns=coordinates)
    rain = rain.join(transfer[["region", "assignment", "uncertain_region"]], validate="one_to_one")
    centers = pd.DataFrame(pca.transform(centroids.to_numpy()), index=centroids.index, columns=coordinates)
    centers["region"] = centers.index
    result = pd.concat([
        ref.assign(network="reference", assignment="direct", uncertain_region=False),
        rain.assign(network="SPI"),
        centers.assign(network="centroid", assignment="centroid", uncertain_region=False),
    ]).rename_axis("identifier").reset_index()
    result["pc1_variance"], result["pc2_variance"] = pca.explained_variance_ratio_
    return result


def _transfer(reference, spi, labels, options, *, projection_seed=None):
    common = _reduce(reference[spi.columns], options["correlation_limit"])
    median = common.median().dropna()
    common = common[median.index].fillna(median)
    spi_values = spi[median.index].fillna(median)
    scaler = StandardScaler().fit(common)
    ref_scaled = pd.DataFrame(scaler.transform(common), index=common.index)
    ref_scaled = ref_scaled.loc[labels.sort_values(kind="stable").index]
    # The transfer gives each geographic or rainfall descriptor equal weight.
    centers = ref_scaled.groupby(labels).mean()
    spi_scaled = scaler.transform(spi_values)
    distances = _distances(spi_scaled, centers.to_numpy())
    ordered = np.sort(distances, axis=1)
    nearest, second = ordered[:, 0], ordered[:, 1]
    margin = np.divide(second - nearest, second, out=np.full(len(second), np.nan), where=second > 0)
    nearest_label = pd.Series(centers.index[np.argmin(distances, axis=1)], index=spi.index)
    direct = labels.reindex(spi.index)

    own = centers.loc[labels.loc[ref_scaled.index]].to_numpy()
    limit = np.quantile(np.sqrt(((ref_scaled.to_numpy() - own) ** 2).sum(axis=1)), options["affinity_distance_quantile"])
    buffer = [options["coordinate_buffer_degrees"]] * 2 + [options["elevation_buffer_metres"]]
    geo = spi[COORDINATES]
    outside = (geo.lt(reference[COORDINATES].min() - buffer) | geo.gt(reference[COORDINATES].max() + buffer)).any(axis=1)
    high = (margin >= options["affinity_margin_high"]) & (nearest <= limit)
    medium = (margin >= options["affinity_margin_medium"]) & (nearest <= limit * options["affinity_distance_buffer"])
    confidence = pd.Series(np.select([outside, high, medium], ["low_outside_domain", "high", "medium"], default="low"), index=spi.index)
    transfer = pd.DataFrame({
        "region": direct.fillna(nearest_label), "assignment": np.where(direct.notna(), "direct", "transferred"),
        "affinity_confidence": confidence, "uncertain_region": direct.isna() & confidence.str.startswith("low"),
        "affinity_region": nearest_label, "centroid_distance": nearest, "second_centroid_distance": second,
        "affinity_margin": margin, "outside_reference_domain": outside,
        "matches_direct_region": direct.eq(nearest_label).where(direct.notna()).astype("boolean"),
    })
    correct = []
    for station in ref_scaled.index:
        rest = ref_scaled.drop(index=station).groupby(labels).mean()
        if len(rest) == len(centers):
            station_distance = _distances(ref_scaled.loc[[station]].to_numpy(), rest.to_numpy())[0]
            correct.append(rest.index[station_distance.argmin()] == labels.at[station])
    projection = None
    if projection_seed is not None:
        projection = _affinity_projection(ref_scaled, spi_scaled, centers, labels, transfer, projection_seed)
    return transfer, {"transfer_validation_cases": len(correct), "transfer_validation_accuracy": float(np.mean(correct))}, projection


def rebuild_membership(matrices, station_values, metadata_path, config, *, include_alternatives=False):
    """Cluster the shared water-balance network and transfer its labels to SPI."""
    options = config["regionalization"]
    metadata = read_station_metadata(metadata_path).drop(index=options["excluded_stations"], errors="ignore")
    rain, mean = matrices["rain_spei"], matrices["mean_temperature"]
    high, low = matrices["max_temperature"], matrices["min_temperature"]
    eto = reference_evapotranspiration(rain, mean, high, low, metadata_path)
    spei_names = sorted(set(rain) & set(mean) & set(high) & set(low) & set(eto) & set(metadata.index))
    spi_names = sorted(set(matrices["rain_spi"]) & set(metadata.index))
    geo = metadata[COORDINATES]
    reference = pd.concat([
        geo.loc[spei_names], precipitation_features(rain[spei_names]), _temperature_features(mean[spei_names], high[spei_names], low[spei_names]),
        _water_balance_features(rain[spei_names], eto[spei_names]), _drought_features(station_values, spei_names),
    ], axis=1)
    study = config["study"]
    regions, seed = study["regions"], study["seed"]
    labels, metrics, values, projected = _fit_reference(reference, options, regions, seed)
    spei = metadata.loc[spei_names].assign(
        index="SPEI", region=labels, assignment="direct", affinity_confidence="high", uncertain_region=False,
    )
    spi = pd.concat([geo.loc[spi_names], precipitation_features(matrices["rain_spi"][spi_names])], axis=1)
    transfer, validation, projection = _transfer(
        reference, spi, labels, options, projection_seed=seed if include_alternatives else None,
    )
    spi = metadata.loc[spi_names].join(transfer, validate="one_to_one").assign(index="SPI")
    membership = pd.concat([spei, spi]).rename_axis("station").reset_index()
    results = {
        "membership": membership, "diagnostics": {**metrics, **validation},
    }
    if include_alternatives:
        scores, assignments = _alternate_partitions(reference, values, projected, labels, metrics, options, regions, seed)
        results.update(method_comparison=scores, alternate_assignments=assignments, transfer_projection=projection)
    return results
