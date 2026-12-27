"""Compare the predeclared regional models and all eight-region pairs."""

import hashlib
from itertools import combinations, product

import numpy as np
import pandas as pd

from .inference import _block_weights, holm
from .predictions import paired_errors


REFERENCE = "damped_persistence"


def _centered_p(draws, observed):
    return (1 + np.sum(np.abs(draws - observed) >= abs(observed))) / (len(draws) + 1)


def _regional_panel(predictions, options, tolerance):
    errors = paired_errors(predictions, target_tolerance=tolerance)
    names = {REFERENCE, *options["partial"], *options["none"]}
    panel = errors.loc[errors["model"].isin(names)].pivot(
        index="target_date", columns=["model", "index", "scale", "lead", "region"], values="sq_error",
    ).sort_index()
    if len(panel) != 60 or panel.isna().any().any():
        raise ValueError("Regional contrasts require all 60 paired target months.")
    return panel


def _comparisons(panel, weights, config, length):
    study, options = config["study"], config["regional_inference"]
    means = panel.mean()
    errors = pd.DataFrame(weights @ panel.to_numpy() / weights.sum(axis=1)[:, None], columns=panel.columns)
    regions = sorted(panel.columns.get_level_values("region").unique())
    groups = {"partial": [], "none": []}
    for scale, lead in product(study["scales"], study["leads"]):
        groups["partial" if scale > lead else "none"].append((scale, lead))
    cells, pairs, skills = [], [], []
    for index, regime in product(study["indices"], groups):
        models = options[regime]
        ensemble = models[1]
        regional = {}
        for region in regions:
            ensemble_keys = [(ensemble, index, scale, lead, region) for scale, lead in groups[regime]]
            reference_keys = [(REFERENCE, index, scale, lead, region) for scale, lead in groups[regime]]
            value = 1 - means.loc[ensemble_keys].mean() / means.loc[reference_keys].mean()
            samples = 1 - errors[ensemble_keys].mean(axis=1) / errors[reference_keys].mean(axis=1)
            regional[region] = (value, samples)
            skills.append({"index": index, "regime": regime, "region": region, "model": ensemble, "skill": value})
            for scale, lead in groups[regime]:
                reference = (REFERENCE, index, scale, lead, region)
                for model in models:
                    candidate = (model, index, scale, lead, region)
                    delta = np.sqrt(means[candidate]) - np.sqrt(means[reference])
                    sample = np.sqrt(errors[candidate]) - np.sqrt(errors[reference])
                    cells.append({
                        "type": "cell", "index": index, "regime": regime, "scale": scale, "lead": lead,
                        "region_a": region, "region_b": None, "model_a": model, "model_b": REFERENCE,
                        "difference": delta, "p": _centered_p(sample, delta), "block_months": length,
                        "original_family": True,
                    })
        first_regions = set(options["original_pair_regions"])
        for a, b in combinations(regions, 2):
            va, sa = regional[a]
            vb, sb = regional[b]
            delta = va - vb
            pairs.append({
                "type": "regional_skill", "index": index, "regime": regime, "scale": None, "lead": None,
                "region_a": a, "region_b": b, "model_a": ensemble, "model_b": ensemble,
                "difference": delta, "p": _centered_p(sa - sb, delta), "block_months": length,
                "original_family": {a, b} <= first_regions,
            })
    return pd.DataFrame([*cells, *pairs]), pd.DataFrame(skills)


def _direction(table, adjusted, alpha):
    favorable = np.where(table["type"].eq("cell"), -table["difference"], table["difference"])
    significant = table[adjusted].lt(alpha)
    return np.select(
        [significant & (favorable > 0), significant & (favorable < 0)],
        ["favor_a", "favor_b"], default="inconclusive",
    )


def regional_contrasts(predictions, config):
    """Apply Holm to the 312 original contrasts and the 400 expanded contrasts."""
    settings = config["confirmatory"]
    panel = _regional_panel(predictions, config["regional_inference"], settings["target_tolerance"])
    blocks = []
    for length in settings["block_lengths"]:
        message = f"{config['study']['seed']}:regional_secundaria:confirmacion:{length}"
        seed = int(hashlib.sha256(message.encode()).hexdigest()[:8], 16)
        weights = _block_weights(len(panel), length, settings["bootstrap_reps"], seed)
        table, skill = _comparisons(panel, weights, config, length)
        original = table["original_family"]
        if len(table) != 400 or original.sum() != 312 or len(skill) != 32:
            raise ValueError("The regional contrast family does not match its registered size.")
        table.loc[original, "holm_312"] = holm(table.loc[original, "p"])
        table["holm_400"] = holm(table["p"])
        table["classification_312"] = np.where(
            original, _direction(table, "holm_312", settings["alpha"]), None,
        )
        table["classification_400"] = _direction(table, "holm_400", settings["alpha"])
        blocks.append(table)
    return pd.concat(blocks, ignore_index=True), skill
