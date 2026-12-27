"""Compute the descriptive quantities that the article quotes in its text.

Two groups of quantities come from the stored study outputs, without refitting any model:

1. Skill computed from the canonical RMSE of a window regime. It reverses the order of operations
   of the skill reported in the article, which averages the skill of each configuration.
2. The composition of the family of 400 regional contrasts: contrasts of one cell and contrasts
   between pairs of regions, with their subtotals and detections.

Both groups are descriptive and were not specified in advance.
"""

import json

import numpy as np
import pandas as pd

from .checkpoints import file_digest
from .workspace import article_output, study_outputs


PRODUCER = "notebooks/98_article_numbers.ipynb"
QUERY = "98_article_numbers"
TABLE = "numbers/descriptive_numbers.csv"
PREDICTIONS = "analysis/global/predictions.parquet"
CONTRASTS = "analysis/regional/paired_contrasts.parquet"
MODELS = ("climatology", "damped_persistence", "stacking")
CANDIDATES = ("damped_persistence", "stacking")
PROTOCOL = "descriptive, not specified in advance"
# Values printed in the article. The tolerance is half a unit of the last printed digit.
EXPECTED = {
    "rmse_climatology": (0.9019, 5e-5), "rmse_damped_persistence": (0.5722, 5e-5), "rmse_stacking": (0.5054, 5e-5),
    "skill_alt_damped_persistence": (0.5974, 5e-5), "skill_alt_stacking": (0.6859, 5e-5),
    "memory_share_alt": (0.8710, 5e-5),
    "skill_cfg_damped_persistence": (0.5674, 5e-5), "skill_cfg_stacking": (0.6641, 5e-5),
    "memory_share_cfg": (0.8544, 5e-5),
    "cells_total": (288, 0), "pairs_total": (112, 0), "family_total": (400, 0), "cells_detected": (21, 0),
}
COLUMNS = [
    "key", "kind", "quantity", "value", "text", "convention", "regime", "index", "partition",
    "source", "source_sha256", "query", "protocol",
]
CANONICAL = "Canonical RMSE of the regime: mean of the square roots of the pooled error of each configuration"
CELL_NOTE = "One selected candidate against damped persistence in one region and one configuration"


def _read_corrected(study, name):
    """Read one study output and keep its checksum."""
    path = study / name
    if not path.is_file():
        raise FileNotFoundError(f"Run the analysis notebooks first. Missing study output: {name}")
    frame = pd.read_parquet(path)
    if "variant" in frame and set(frame["variant"].dropna()) - {"corrected"}:
        raise ValueError("The descriptive quantities use the corrected calendar.")
    return frame, file_digest(path)


def observed_fraction(scale, lead):
    """Share of the accumulation window already observed at issue time."""
    return np.maximum(scale - lead, 0) / scale


def regime_skill(predictions):
    """Canonical RMSE and skill over climatology under both orders of aggregation.

    The mean squared error is pooled over regions and target months within each configuration.
    The article averages the skill of the configurations. The alternative first averages their
    root errors and then forms the skill of the regime.
    """
    test = predictions[(predictions["partition"] == "test") & predictions["model"].isin(MODELS)]
    counts = test.groupby(["model", "index", "scale", "lead"]).size()
    if counts.nunique() != 1:
        raise ValueError("The configurations do not have the same number of cases.")
    squared = (test["observed"] - test["predicted"]) ** 2
    mse = squared.groupby([test["model"], test["index"], test["scale"], test["lead"]]).mean()
    mse = mse.unstack("model").reset_index()
    mse["fraction"] = observed_fraction(mse["scale"], mse["lead"])
    rows = []
    for regime, part in (("partial", mse[mse["fraction"] > 0]), ("none", mse[mse["fraction"] == 0])):
        rmse = {model: np.sqrt(part[model]).mean() for model in MODELS}
        row = {"regime": regime, "configurations": len(part)}
        row |= {f"rmse_{model}": rmse[model] for model in MODELS}
        for model in CANDIDATES:
            row[f"skill_alt_{model}"] = 1 - (rmse[model] / rmse["climatology"]) ** 2
            row[f"skill_cfg_{model}"] = (1 - part[model] / part["climatology"]).mean()
        for order in ("alt", "cfg"):
            row[f"memory_share_{order}"] = row[f"skill_{order}_damped_persistence"] / row[f"skill_{order}_stacking"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("regime")


def family_composition(contrasts):
    """Count the 400 regional contrasts by type, regime and index, with the detections."""
    main = contrasts[contrasts["block_months"] == 12]
    cells = main[main["type"] == "cell"]
    pairs = main[main["type"] == "regional_skill"]
    if len(main) != len(cells) + len(pairs):
        raise ValueError("The family contains an unexpected type of contrast.")
    found = main["classification_400"] != "inconclusive"

    def equal_size(frame, by):
        """Size of each group, which must be the same for every group of the same kind."""
        return int(frame.groupby(by).size().unique().item())

    partial_cells, future_cells = cells[cells["regime"] == "partial"], cells[cells["regime"] == "none"]
    return {
        "family_total": len(main), "cells_total": len(cells), "pairs_total": len(pairs),
        "cells_partial": len(partial_cells), "cells_none": len(future_cells),
        "cells_partial_per_index": equal_size(partial_cells, "index"),
        "cells_none_per_index": equal_size(future_cells, "index"),
        "pairs_per_regime": equal_size(pairs, "regime"),
        "pairs_per_index_regime": equal_size(pairs, ["index", "regime"]),
        "cells_detected": int((found & (main["type"] == "cell")).sum()),
        "pairs_detected": int((found & (main["type"] == "regional_skill")).sum()),
        "detected_partial": int((found & (main["regime"] == "partial")).sum()),
        "detected_none": int((found & (main["regime"] == "none")).sum()),
    }


def _percent(value):
    """Percentage with one decimal, rounded once from the unrounded value."""
    return f"{100 * value:.1f}%"


def build_table(skill, family, digests):
    """List each quantity with its value, its printed text and its origin.

    The kind is "new" for quantities first computed here and "control" for quantities that other
    notebooks also report, which must agree.
    """
    partial = skill.loc["partial"]
    rows = []

    def add(key, kind, name, value, text, convention, regime, index, partition, source, query):
        rows.append((key, kind, name, value, text, convention, regime, index, partition, source, digests[source],
                     f"{QUERY} | {query}", PROTOCOL))

    def add_skill(key, kind, name, value, text, convention, query):
        add(key, kind, name, value, text, convention, "partly observed", "both", "test", PREDICTIONS,
            f"predictions | partial | {query}")

    for model, name in (("damped_persistence", "damped persistence"), ("stacking", "the stacked ensemble")):
        value = partial[f"skill_alt_{model}"]
        add_skill(f"skill_alt_{model}", "new", f"Skill of {name} over climatology from the canonical RMSE", 100 * value,
                  _percent(value), f"1 minus the squared ratio of the canonical RMSE to that of climatology. {CANONICAL}",
                  f"{model} | skill_from_canonical_rmse")
    add_skill("memory_share_alt", "new", "Skill of damped persistence as a share of the stacked ensemble, canonical RMSE",
              100 * partial["memory_share_alt"], _percent(partial["memory_share_alt"]),
              "Ratio of the two skills formed from the canonical RMSE, without rounding",
              "stacking | memory_share_from_canonical_rmse")
    for key, name in (
        ("skill_cfg_damped_persistence", "Mean configuration-level skill of damped persistence"),
        ("skill_cfg_stacking", "Mean configuration-level skill of the stacked ensemble"),
        ("memory_share_cfg", "Skill of damped persistence as a share of the stacked ensemble, configuration means"),
    ):
        add_skill(key, "control", name, 100 * partial[key], _percent(partial[key]),
                  "Mean of the skill of each configuration", key)
    for model in MODELS:
        value = partial[f"rmse_{model}"]
        add_skill(f"rmse_{model}", "control", f"Canonical RMSE of {model}", value, f"{value:.4f}", CANONICAL,
                  f"{model} | canonical_rmse")

    def add_count(key, kind, name, value, convention, regime="both", index="both"):
        add(key, kind, name, value, str(value), convention, regime, index, "confirmation", CONTRASTS,
            f"paired_contrasts | block 12 | {key}")

    partly, future = "partly observed", "entirely future"
    detection = "Detected with the Holm adjustment over the 400 contrasts"
    add_count("cells_total", "new", "Cell contrasts in the family of 400", family["cells_total"],
              f"{CELL_NOTE}. 8 regions × 18 configurations × 2 candidates")
    add_count("cells_partial", "new", "Cell contrasts with partly observed windows", family["cells_partial"],
              f"{CELL_NOTE}. 8 regions × 12 configurations × 2 candidates", partly)
    add_count("cells_none", "new", "Cell contrasts with entirely future windows", family["cells_none"],
              f"{CELL_NOTE}. 8 regions × 6 configurations × 2 candidates", future)
    add_count("cells_partial_per_index", "new", "Cell contrasts with partly observed windows, per index",
              family["cells_partial_per_index"], f"{CELL_NOTE}. 8 regions × 6 configurations × 2 candidates", partly, "each")
    add_count("cells_none_per_index", "new", "Cell contrasts with entirely future windows, per index",
              family["cells_none_per_index"], f"{CELL_NOTE}. 8 regions × 3 configurations × 2 candidates", future, "each")
    add_count("pairs_per_regime", "new", "Contrasts between pairs of regions, per regime", family["pairs_per_regime"],
              "28 pairs of regions × 2 indices", "each")
    add_count("cells_detected", "new", "Cell contrasts detected in the family of 400", family["cells_detected"], detection)

    counted = "Number of contrasts with blocks of 12 months"
    add_count("family_total", "control", "Contrasts of the regional family", family["family_total"], counted)
    add_count("pairs_total", "control", "Contrasts between pairs of regions", family["pairs_total"], counted)
    add_count("pairs_per_index_regime", "control", "Pairs of regions per index and regime",
              family["pairs_per_index_regime"], counted)
    add_count("detected_partial", "control", "Contrasts detected with partly observed windows", family["detected_partial"], counted)
    add_count("detected_none", "control", "Contrasts detected with entirely future windows", family["detected_none"], counted)
    add_count("pairs_detected", "control", "Pairs of regions with a detected difference", family["pairs_detected"], counted)
    add_count("family_detected", "control", "Contrasts detected in the family of 400",
              family["cells_detected"] + family["pairs_detected"], counted)
    return pd.DataFrame(rows, columns=COLUMNS)


def run_controls(skill, family):
    """Compare the results with the printed values and with the size of each group."""
    controls = []

    def check(name, observed, expected, tolerance=0):
        controls.append({"control": name, "observed": float(observed), "expected": float(expected),
                         "tolerance": tolerance, "matches": bool(abs(observed - expected) <= tolerance)})

    partial = skill.loc["partial"]
    for key, (expected, tolerance) in EXPECTED.items():
        check(key, partial[key] if key in partial.index else family[key], expected, tolerance)
    check("configurations with partly observed windows", skill.loc["partial", "configurations"], 12)
    check("configurations with entirely future windows", skill.loc["none", "configurations"], 6)
    check("cells and pairs add up to the family", family["cells_total"] + family["pairs_total"], family["family_total"])
    check("cells by regime", family["cells_partial"] + family["cells_none"], family["cells_total"])
    check("cells by index", 2 * (family["cells_partial_per_index"] + family["cells_none_per_index"]), family["cells_total"])
    check("pairs by regime", 2 * family["pairs_per_regime"], family["pairs_total"])
    check("detections by type", family["cells_detected"] + family["pairs_detected"], 22)
    return pd.DataFrame(controls)


def write_receipt(path, producer, digests, table, checks):
    """Record the inputs, the exported table and the number of controls beside a table of quantities."""
    receipt = {
        "study_version": "corrected", "producer": producer, "inputs": digests,
        "table": {"file": path.name, "sha256": file_digest(path), "rows": len(table),
                  "new": int(table["kind"].eq("new").sum()), "controls": int(table["kind"].eq("control").sum())},
        "controls_passed": checks,
    }
    path.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    return receipt


def export_descriptive_numbers(root):
    """Compute, check and write the table of descriptive quantities and its receipt."""
    study = study_outputs(root, "corrected")
    predictions, predictions_digest = _read_corrected(study, PREDICTIONS)
    contrasts, contrasts_digest = _read_corrected(study, CONTRASTS)
    digests = {PREDICTIONS: predictions_digest, CONTRASTS: contrasts_digest}
    skill, family = regime_skill(predictions), family_composition(contrasts)
    controls = run_controls(skill, family)
    if not controls["matches"].all():
        failed = controls.loc[~controls["matches"], "control"].tolist()
        raise ValueError(f"The descriptive quantities do not match the article: {failed}")
    table = build_table(skill, family, digests)
    path = article_output(root, TABLE)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    receipt = write_receipt(path, PRODUCER, digests, table, len(controls))
    return {"table": table, "controls": controls, "skill": skill, "family": family, "receipt": receipt}
