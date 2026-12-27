"""Refit the fixed twelve-month recurrent forecasting models."""

import hashlib
from itertools import product
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .baselines import training_calendar
from .checkpoints import load_checkpoint, run_signature, save_checkpoint
from .predictions import CASE, CONFIG, validate_predictions


def build_tensor(rows, window, climate_names, regions):
    """Place the oldest observation first and repeat the region encoding at every step."""
    target = [f"target_lag_{lag:02d}" for lag in range(window - 1, -1, -1)]
    monthly = [f"one_month_lag_{lag:02d}" for lag in range(window - 1, -1, -1)]
    climate = [
        [f"climate_{name}_lag_{lag:02d}" for lag in range(window, 0, -1)]
        for name in climate_names
    ]
    channels = [rows[fields].to_numpy() for fields in [target, monthly, *climate]]
    lag = np.arange(window - 1, -1, -1)
    issue_month = rows["issue_date"].dt.month.to_numpy()
    months = ((issue_month[:, None] - lag[None, :] - 1) % 12) + 1
    angle = 2 * np.pi * months / 12
    channels.extend([np.sin(angle), np.cos(angle)])
    dynamic = np.stack(channels, axis=2).astype("float32")
    categories = pd.Categorical(rows["region"], categories=regions).codes
    if (categories < 0).any():
        raise ValueError("The recurrent input contains an unknown region.")
    encoding = np.eye(len(regions), dtype="float32")[categories]
    repeated = np.repeat(encoding[:, None, :], window, axis=1)
    return np.concatenate([dynamic, repeated], axis=2), rows["target"].to_numpy("float32")


def _tensorflow(threads):
    # Keep the CPU execution portable and configure libraries before the first fit.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    return tf.keras


def _model(keras, params, channels):
    units, layers = int(params["units"]), int(params["n_layers"])
    inputs = [keras.Input(shape=(None, channels))]
    if layers == 2:
        inputs.append(keras.layers.LSTM(units, return_sequences=True))
    inputs.extend([
        keras.layers.LSTM(units), keras.layers.Dropout(float(params["dropout"])),
        keras.layers.Dense(int(params["dense_units"]), activation="relu"), keras.layers.Dense(1),
    ])
    model = keras.Sequential(inputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=float(params["lr"])), loss="mse")
    return model


def _fit(keras, train, test, cutoff, params, config, regions, seed):
    settings = config["lstm"]
    climate = config["features"]["climate_series"]
    window = settings["window"]
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    holdout_start = cutoff - pd.DateOffset(months=settings["internal_holdout_months"] - 1)
    core = train.loc[train["target_date"].lt(holdout_start)]
    holdout = train.loc[train["target_date"].ge(holdout_start)]
    if core.empty or holdout.empty or test.empty:
        raise ValueError("The recurrent model requires training, internal holdout and evaluation cases.")
    full, _ = build_tensor(train, window, climate, regions)
    dynamic = full.shape[2] - len(regions)
    scaler = StandardScaler().fit(full[:, :, :dynamic].reshape(-1, dynamic))
    arrays = []
    for rows in (core, holdout, test):
        X, y = build_tensor(rows, window, climate, regions)
        X[:, :, :dynamic] = scaler.transform(X[:, :, :dynamic].reshape(-1, dynamic)).reshape(-1, window, dynamic)
        arrays.append((X, y))
    (X, y), (Z, z), (evaluate, _) = arrays
    model = _model(keras, params, X.shape[2])
    stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=settings["patience"], restore_best_weights=True,
    )
    history = model.fit(
        X, y, validation_data=(Z, z), epochs=settings["epochs"], batch_size=int(params["batch_size"]),
        callbacks=[stopping], verbose=0, shuffle=True,
    )
    return model.predict(evaluate, verbose=0).ravel(), len(history.history["loss"])


def _fit_seed(config, key, partition, protocol):
    study, options = config["study"], config["lstm"]
    seed = study["seed"]
    if protocol == "global":
        keys = list(product(study["indices"], study["scales"], study["leads"]))
        folds = [*study["folds"], "test"]
        worker_round = keys.index(key) // options["historical_worker_count"]
        return seed + options["global_seed_offset"] + worker_round * len(folds) + folds.index(partition) + 1
    if partition == "test":
        tag = options.get("confirmatory_test_seed_tag")
        if not tag:
            raise ValueError("The confirmatory test seed tag must be recorded before refitting LSTM.")
    else:
        tag = "lstm_oof"
    identifier = ":".join([str(seed), tag, *[str(part) for part in key], partition])
    return seed + int(hashlib.sha256(identifier.encode()).hexdigest()[:8], 16) % 1_000_000


def fit_lstm(root, prepared, output, config, protocol, variant, *, units=None, threads=1, time_limit_seconds=None):
    """Run or resume each recurrent model fit on its original block."""
    if not 1 <= threads <= 8:
        raise ValueError("Use between one and eight computational threads.")
    prefix = "confirmatory_" if protocol == "confirmatory" else ""
    paths = {
        "predictors": prepared / "forecast_inputs_12.parquet",
        "study": root / "config/study.toml",
        "parameters": root / f"config/{prefix}lstm_parameters.csv", "algorithm": Path(__file__),
    }
    options = dict(config["lstm"])
    test_tag = options.pop("confirmatory_test_seed_tag", None)
    settings = {"model": "lstm", "protocol": protocol, "variant": variant, "threads": threads, "lstm": options}
    packages = ["numpy", "pandas", "scikit-learn", "tensorflow", "keras", "pyarrow"]
    signature, provenance = run_signature(paths, settings, packages)
    final_signature = signature
    if protocol == "confirmatory" and test_tag:
        final_signature, final_provenance = run_signature(paths, settings | {"test_seed_tag": test_tag}, packages)
        provenance["test"] = final_provenance
    table = pd.read_parquet(paths["predictors"])
    parameters = pd.read_csv(paths["parameters"]).set_index(CONFIG)
    regions = sorted(table["region"].unique())
    calendar = training_calendar(config, protocol)
    if protocol == "confirmatory":
        calendar = calendar.loc[~calendar["partition"].isin(["fold_1", "fold_2"])]
    chosen = None if units is None else set(units)
    keras = None
    forecast, reports = [], []
    started = perf_counter()
    for key, rows in table.groupby(CONFIG, observed=True):
        index, scale, lead = key
        blocks = calendar.loc[calendar["scale"].eq(scale) & calendar["lead"].eq(lead)]
        for block in blocks.itertuples(index=False):
            partition = block.partition
            if chosen is not None and (*key, partition) not in chosen:
                continue
            if protocol == "confirmatory" and variant == "historical" and partition == "test" and test_tag == "lstm_oof":
                raise ValueError("Use the archived historical test forecasts for verification. The documented test seed applies to the corrected calendar.")
            folder = output / protocol / "lstm" / f"{index.lower()}-{scale}-{lead}-{partition}"
            unit_signature = final_signature if partition == "test" else signature
            saved = load_checkpoint(folder, unit_signature)
            if saved is None:
                if time_limit_seconds is not None and perf_counter() - started >= time_limit_seconds:
                    raise TimeoutError("The LSTM run reached its time limit. Completed fits are available to resume.")
                seed = _fit_seed(config, key, partition, protocol)
                if keras is None:
                    keras = _tensorflow(threads)
                train = rows.loc[rows["target_date"].le(block.last_training_target)]
                test = rows.loc[rows["partition"].eq(partition)]
                start = perf_counter()
                predicted, epochs = _fit(keras, train, test, block.last_training_target, parameters.loc[key], config, regions, seed)
                frame = validate_predictions(test[CASE].assign(
                    protocol=protocol, variant=variant, model="lstm", observed=test["target"], predicted=predicted,
                ))
                receipt = {
                    "index": index, "scale": int(scale), "lead": int(lead), "partition": partition, "seed": seed,
                    "epochs": epochs, "training_rows": len(train), "fit_seconds": round(perf_counter() - start, 3),
                }
                save_checkpoint(folder, unit_signature, frame, receipt)
                print(f"LSTM {index}-{scale}, lead {lead}, {partition}: {receipt['fit_seconds']:.2f} seconds.", flush=True)
            else:
                frame, receipt = saved
            forecast.append(frame)
            reports.append(receipt)
    return validate_predictions(pd.concat(forecast, ignore_index=True)), pd.DataFrame(reports), provenance
