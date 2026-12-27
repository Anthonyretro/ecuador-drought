"""Run the registered tree diagnostics with restartable configuration checkpoints."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import attribution, trees
from .baselines import training_calendar
from .checkpoints import load_checkpoint, run_signature, save_checkpoint
from .predictions import CASE, CONFIG


TREE_MODELS = ("catboost", "lightgbm", "random_forest")


def _reference(forecasts, evaluation, model, tolerance):
    expected = forecasts.loc[forecasts["model"].eq(model)].set_index(CASE)
    check = expected.reindex(pd.MultiIndex.from_frame(evaluation[CASE]))
    observed = check["observed"].to_numpy()
    if not np.allclose(observed, evaluation["target"], rtol=0, atol=tolerance):
        raise ValueError(f"The held-out targets differ from the benchmark for {model}.")
    reference = check["predicted"].to_numpy()
    if not np.isfinite(reference).all():
        raise ValueError(f"The benchmark forecasts are incomplete for {model}.")
    return reference


def _ablation_scores(evaluation, full, without):
    rows = []
    obs = evaluation["target"].to_numpy()
    region = evaluation["region"]
    groups = [(name, region.eq(name).to_numpy()) for name in sorted(region.unique())]
    groups.append(("all", np.ones(len(obs), dtype=bool)))
    for name, use in groups:
        first = np.sqrt(np.mean((obs[use] - full[use]) ** 2))
        second = np.sqrt(np.mean((obs[use] - without[use]) ** 2))
        rows.append({
            "region": name, "cases": int(use.sum()),
            "rmse_full": first, "rmse_without": second, "rmse_change": second - first,
        })
    return pd.DataFrame(rows)


def _points(selection, key, model):
    options = selection
    for field, value in zip(CONFIG, key, strict=True):
        options = options.loc[options[field].eq(value)]
    return options.loc[options["model"].eq(model), "feature"].tolist()


def _diagnostic_worker(arguments):
    args, options, deadline = arguments
    seconds = None if deadline is None else max(0, deadline - perf_counter())
    return run_tree_diagnostics(*args, **options, time_limit_seconds=seconds)


def _parallel_diagnostics(root, prepared, forecast_path, output, config, options, workers, time_limit_seconds):
    study = config["study"]
    partitions = ["test"] if options["stage"] == "test" else list(study["folds"])
    keys = list(product(study["indices"], study["scales"], study["leads"]))
    costs = pd.read_csv(root / "config/catboost_parameters.csv").set_index(CONFIG)
    keys.sort(key=lambda key: float(costs.at[key, "iterations"]) * 2 ** float(costs.at[key, "depth"]), reverse=True)
    deadline = None if time_limit_seconds is None else perf_counter() + time_limit_seconds
    args = (root, prepared, forecast_path, output, config)
    jobs = []
    for key in keys:
        units = {(*key, partition, model) for partition, model in product(partitions, options["models"])}
        jobs.append((args, options | {"units": units}, deadline))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outputs = list(pool.map(_diagnostic_worker, jobs))
    tables, timings, receipts = zip(*outputs, strict=True)
    if not receipts or any(receipt != receipts[0] for receipt in receipts):
        raise ValueError("The parallel diagnostics used different validation choices or inputs.")
    names = sorted({name for frames in tables for name in frames})
    results = {name: pd.concat([frames[name] for frames in tables if name in frames], ignore_index=True) for name in names}
    return results, pd.concat(timings, ignore_index=True), receipts[0]


def run_tree_diagnostics(
    root, prepared, forecast_path, output, config, *, stage, section, variant,
    winners=None, selected_effects=None, units=None, threads=2, time_limit_seconds=None, workers=1,
    models=TREE_MODELS,
):
    """Run one diagnostic section for validation or the held-out test."""
    if stage not in {"validation", "test"} or section not in {"use", "effects", "ablation"}:
        raise ValueError("Choose a diagnostic section and either validation or test.")
    if not 1 <= workers * threads <= 8 or threads < 1 or workers < 1:
        raise ValueError("Use between one and eight computational threads.")
    if section != "use" and winners is None:
        raise ValueError("Record validation tree choices before running effects or ablations.")
    if section == "effects" and selected_effects is None:
        raise ValueError("Record the two validation driver lags before running local effects.")
    if not models or len(set(models)) != len(models) or set(models) - set(TREE_MODELS):
        raise ValueError("Select unique tree families from the global benchmark.")
    if workers > 1:
        if units is not None:
            raise ValueError("Parallel diagnostics run over the complete registered configuration set.")
        options = {
            "stage": stage, "section": section, "variant": variant, "threads": threads,
            "winners": winners, "selected_effects": selected_effects, "models": models,
        }
        return _parallel_diagnostics(root, prepared, forecast_path, output, config, options, workers, time_limit_seconds)
    if units is not None:
        selected = {unit[-1] for unit in units}
        models = tuple(name for name in models if name in selected)
    paths = {
        "predictors": prepared / "forecast_inputs_12.parquet",
        "workflow": Path(__file__), "tree_models": Path(trees.__file__), "diagnostics": Path(attribution.__file__),
        "study": root / "config/study.toml",
    }
    fitting = config["attribution"]
    options = {
        "stage": stage, "section": section, "variant": variant, "threads": threads, "attribution": fitting,
        "winners": winners.to_dict("records") if winners is not None else None,
        "effects": selected_effects.to_dict("records") if selected_effects is not None else None,
    }
    signatures, provenance, forecasts, params = {}, {}, {}, {}
    libraries = ["numpy", "pandas", "scikit-learn", "lightgbm", "catboost", "pyarrow"]
    for model in models:
        source = forecast_path / f"{model}_predictions.parquet" if forecast_path.is_dir() else forecast_path
        parameters = root / f"config/{model}_parameters.csv"
        inputs = paths | {"benchmark": source, "parameters": parameters}
        signatures[model], provenance[model] = run_signature(inputs, options | {"model": model}, libraries)
        frame = pd.read_parquet(source, filters=[("model", "==", model)])
        if set(frame["variant"]) != {variant} or set(frame["protocol"]) != {"global"}:
            raise ValueError(f"The {model} diagnostics require the matching global benchmark and calendar variant.")
        forecasts[model] = frame
        params[model] = pd.read_csv(parameters).set_index(CONFIG)
    predictors = pd.read_parquet(paths["predictors"])
    features = trees.tree_features(config)
    groups, ablations = attribution.predictor_groups(features)
    calendar = training_calendar(config, "global")
    calendar = calendar.loc[calendar["partition"].eq("test") == (stage == "test")]
    regions = sorted(predictors["region"].unique())
    seed = config["study"]["seed"]
    winner = winners.set_index(CONFIG)["model"] if winners is not None else None
    start = perf_counter()
    tables, timing = {}, []

    def collect(name, data):
        tables.setdefault(name, []).append(data)

    for key, rows in predictors.groupby(CONFIG, observed=True):
        _, scale, lead = key
        rows = rows.sort_values(["issue_date", "region"])
        blocks = calendar.loc[calendar["scale"].eq(scale) & calendar["lead"].eq(lead)]
        candidates = tuple(name for name in models if name == winner.loc[key]) if section == "effects" else models
        for block in blocks.itertuples(index=False):
            partition = block.partition
            train = rows.loc[rows["target_date"].le(block.last_training_target)]
            evaluate = rows.loc[rows["partition"].eq(partition)]
            for model in candidates:
                if units is not None and (*key, partition, model) not in units:
                    continue
                meta = dict(zip(CONFIG, key, strict=True)) | {"partition": partition, "model": model}
                directory = output / stage / "checkpoints" / model / f"{key[0].lower()}-{scale}-{lead}-{partition}"
                signature = signatures[model]
                reference = _reference(forecasts[model], evaluate, model, fitting["prediction_tolerance"])
                selected = _points(selected_effects, key, model) if section == "effects" else []
                if section == "use":
                    reasons = ["permutation"] if model == "random_forest" else ["permutation", "shap"]
                elif section == "effects":
                    reasons = ["ale", "pdp", "ice"]
                else:
                    reasons = list(ablations) if winner.loc[key] == model else ["all_climate"]
                saved = {name: load_checkpoint(directory / name, signature) for name in reasons}
                pending = [name for name in reasons if saved[name] is None]
                for name in reasons:
                    if saved[name] is not None:
                        data, receipt = saved[name]
                        collect("ablation" if section == "ablation" else name, data)
                        timing.append(receipt)
                if not pending:
                    continue
                if time_limit_seconds is not None and perf_counter() - start >= time_limit_seconds:
                    raise TimeoutError("The diagnostic reached its time limit. Completed calculations can be resumed.")
                unit_start = perf_counter()
                if section == "ablation":
                    for name in pending:
                        if time_limit_seconds is not None and perf_counter() - start >= time_limit_seconds:
                            raise TimeoutError("The ablation reached its time limit. Completed calculations can be resumed.")
                        retained = [feature for feature in features if feature not in ablations[name]]
                        model_start = perf_counter()
                        estimator, encode = trees.fit_tree_estimator(model, train, retained, params[model].loc[key], regions, seed, threads)
                        changes = _ablation_scores(evaluate, reference, estimator.predict(encode(evaluate)))
                        data = changes.assign(**meta, ablation=name)
                        receipt = {**meta, "component": name, "seconds": round(perf_counter() - model_start, 3)}
                        save_checkpoint(directory / name, signature, data, receipt)
                        collect("ablation", data)
                        timing.append(receipt)
                else:
                    estimator, encode = trees.fit_tree_estimator(model, train, features, params[model].loc[key], regions, seed, threads)

                    def predict(frame):
                        return np.asarray(estimator.predict(encode(frame)))

                    reconstructed = predict(evaluate)
                    if np.abs(reconstructed - reference).max() > fitting["prediction_tolerance"]:
                        raise ValueError(f"The refitted tree differs from the benchmark for {model}, {key}, {partition}.")
                    if section == "use":
                        updates = {}
                        if "permutation" in pending:
                            updates["permutation"] = attribution.grouped_permutation(evaluate, predict, reconstructed, groups, config)
                        if "shap" in pending:
                            updates["shap"] = attribution.shap_explanations(
                                model, estimator, encode, evaluate, reconstructed, features, config, threads,
                            )
                    else:
                        if len(selected) != 2:
                            raise ValueError(f"Two selected effects are required for {key}, {model}.")
                        curves = {name: [] for name in reasons}
                        for feature in selected:
                            fragments = attribution.local_effects(evaluate, predict, feature, config)
                            for name, frame in zip(reasons, fragments, strict=True):
                                curves[name].append(frame.assign(feature=feature))
                        updates = {name: pd.concat(parts, ignore_index=True) for name, parts in curves.items()}
                    for name, frame in updates.items():
                        data = frame.assign(**meta)
                        receipt = {**meta, "component": name, "seconds": round(perf_counter() - unit_start, 3)}
                        save_checkpoint(directory / name, signature, data, receipt)
                        collect(name, data)
                        timing.append(receipt)
                print(f"{stage} {section}, {model}, {key}, {partition}: {perf_counter() - unit_start:.2f} seconds.", flush=True)
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    return tables, pd.DataFrame(timing), provenance
