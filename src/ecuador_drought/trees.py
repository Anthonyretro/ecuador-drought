"""Refit the study's tree models using archived hyperparameters."""

from pathlib import Path
from time import perf_counter

import pandas as pd

from .baselines import training_calendar
from .checkpoints import load_checkpoint, run_signature, save_checkpoint
from .predictions import CASE, CONFIG, validate_predictions


LIBRARIES = {"random_forest": "scikit-learn", "lightgbm": "lightgbm", "catboost": "catboost"}


def tree_features(config):
    limits = config["features"]
    return [
        *[f"target_lag_{lag:02d}" for lag in range(limits["tree_index_lags"])],
        *[f"one_month_lag_{lag:02d}" for lag in range(limits["tree_one_month_lags"])],
        *[f"climate_{name}_lag_{lag:02d}" for name in limits["climate_series"] for lag in range(1, limits["tree_climate_lags"] + 1)],
        "target_month_sin", "target_month_cos",
    ]


def _forest(train, features, params, regions, seed, threads):
    from sklearn.ensemble import RandomForestRegressor

    def encode(data):
        names = pd.Categorical(data["region"], categories=regions)
        categories = pd.get_dummies(names, prefix="region")
        categories.index = data.index
        return pd.concat([data[features], categories], axis=1)

    model = RandomForestRegressor(
        n_estimators=int(params["n_estimators"]), max_depth=int(params["max_depth"]),
        min_samples_leaf=int(params["min_samples_leaf"]), random_state=seed, n_jobs=threads,
    )
    model.fit(encode(train), train["target"])
    return model, encode


def _lightgbm(train, features, params, regions, seed, threads):
    from lightgbm import LGBMRegressor

    features = [*features, "region"]

    def encode(data):
        frame = data[features].copy()
        frame["region"] = pd.Categorical(frame["region"], categories=regions)
        return frame

    model = LGBMRegressor(
        n_estimators=int(params["n_estimators"]), num_leaves=int(params["num_leaves"]),
        max_depth=int(params["max_depth"]), min_child_samples=int(params["min_child_samples"]),
        learning_rate=float(params["learning_rate"]), subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]), reg_lambda=float(params["reg_lambda"]),
        subsample_freq=1, objective="regression", random_state=seed, n_jobs=threads,
        deterministic=True, force_row_wise=True, verbosity=-1,
    )
    model.fit(encode(train), train["target"], categorical_feature=["region"])
    return model, encode


def _catboost(train, features, params, regions, seed, threads):
    from catboost import CatBoostRegressor, Pool

    def pool(data):
        selected = data[[*features, "region"]].copy()
        # CatBoost hashes category strings. Retain the encoding used in the original fits.
        selected["region"] = selected["region"].map({name: f"fase2_region_{name[1:]}" for name in regions})
        return Pool(selected, label=data["target"], cat_features=["region"])

    model = CatBoostRegressor(
        depth=int(params["depth"]), iterations=int(params["iterations"]),
        learning_rate=float(params["learning_rate"]), l2_leaf_reg=float(params["l2_leaf_reg"]),
        subsample=float(params["subsample"]), bootstrap_type="Bernoulli", loss_function="RMSE",
        random_seed=seed, thread_count=threads, verbose=False, allow_writing_files=False,
    )
    model.fit(pool(train))
    return model, pool


def fit_tree_estimator(model, train, features, params, regions, seed, threads):
    """Return a fitted estimator and the input encoding used by the benchmark."""
    methods = {"random_forest": _forest, "lightgbm": _lightgbm, "catboost": _catboost}
    return methods[model](train, features, params, regions, seed, threads)


def fit_tree_models(
    root, prepared, output, config, protocol, variant, model, *, units=None, threads=1, time_limit_seconds=None,
):
    """Run or resume independent configuration-by-block tree fits."""
    if not 1 <= threads <= 8:
        raise ValueError("Use between one and eight computational threads.")
    specific = protocol == "confirmatory" and model != "random_forest"
    prefix = "confirmatory_" if specific else ""
    paths = {
        "predictors": prepared / "forecast_inputs_12.parquet",
        "settings": root / "config/study.toml", "algorithm": Path(__file__),
        "parameters": root / f"config/{prefix}{model}_parameters.csv",
    }
    signature, provenance = run_signature(paths, {
        "protocol": protocol, "variant": variant, "model": model, "threads": threads,
    }, ["numpy", "pandas", "pyarrow", "scikit-learn", LIBRARIES[model]])
    table = pd.read_parquet(paths["predictors"])
    features = tree_features(config)
    regions = sorted(table["region"].unique())
    presets = pd.read_csv(paths["parameters"]).set_index(CONFIG)
    calendar = training_calendar(config, protocol)
    if protocol == "confirmatory":
        calendar = calendar.loc[~calendar["partition"].isin(["fold_1", "fold_2"])]
    chosen = {(i, s, h, fold) for i, s, h, fold in units} if units is not None else None
    records, reports = [], []
    started = perf_counter()
    for key, rows in table.groupby(CONFIG, observed=True):
        index, scale, lead = key
        if protocol == "global":
            rows = rows.sort_values(["issue_date", "region"])
        blocks = calendar.loc[calendar["scale"].eq(scale) & calendar["lead"].eq(lead)]
        for block in blocks.itertuples(index=False):
            partition = block.partition
            if chosen is not None and (*key, partition) not in chosen:
                continue
            folder = output / protocol / model / f"{index.lower()}-{scale}-{lead}-{partition}"
            saved = load_checkpoint(folder, signature)
            if saved is None:
                if time_limit_seconds is not None and perf_counter() - started >= time_limit_seconds:
                    raise TimeoutError(f"The {model} run reached its time limit. Completed fits are available to resume.")
                train = rows.loc[rows["target_date"].le(block.last_training_target)]
                evaluation = rows.loc[rows["partition"].eq(partition)]
                if train.empty or evaluation.empty or train["target_date"].max() >= evaluation["target_date"].min():
                    raise ValueError(f"Invalid training or evaluation support for {key}, {partition}.")
                start = perf_counter()
                estimator, encode = fit_tree_estimator(
                    model, train, features, presets.loc[key], regions, config["study"]["seed"], threads,
                )
                predicted = estimator.predict(encode(evaluation))
                frame = validate_predictions(evaluation[CASE].assign(
                    protocol=protocol, variant=variant, model=model, observed=evaluation["target"], predicted=predicted,
                ))
                receipt = {
                    "model": model, "index": index, "scale": int(scale), "lead": int(lead), "partition": partition,
                    "training_rows": len(train), "fit_end": block.last_training_target.date().isoformat(),
                    "fit_seconds": round(perf_counter() - start, 3),
                }
                save_checkpoint(folder, signature, frame, receipt)
                print(f"{model} {index}-{scale}, lead {lead}, {partition}: {receipt['fit_seconds']:.2f} seconds.", flush=True)
            else:
                frame, receipt = saved
            records.append(frame)
            reports.append(receipt)
    return validate_predictions(pd.concat(records, ignore_index=True)), pd.DataFrame(reports), provenance
