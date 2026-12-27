"""Build the supplementary tables of the article from the published results."""

import re

import pandas as pd

from .article_data import MODELS, REGIMES
from .results import read_result


REGISTER = "config/supplement_tables.csv"
WORDING = "config/supplement_wording.csv"
REGIONS = {f"R{number:02d}": f"R{number}" for number in range(1, 9)}
LEVELS = {"regional": "Regions", "station": "Stations"}
CLASSES = {
    "superiority": "Superiority", "equivalence": "Equivalence", "inconclusive": "Inconclusive",
    "small_precise_difference": "Small but precise difference",
}
# Contrasts of the confirmatory family that the main text quotes from Table S6.
ADDITIONAL_CONTRASTS = [
    ("none", "E1", "E6"), ("none", "E2", "E6"), ("none", "E5", "E6"), ("none", "E5", "sarima"),
    ("none", "damped_persistence", "sarima"), ("partial", "E3", "lightgbm"), ("partial", "E5", "catboost"),
]
LOW, HIGH = "95% interval, low", "95% interval, high"


def _wording(root, table):
    """Apply the wording of the article to a text table. The numbers must stay the same."""
    changes = pd.read_csv(root / WORDING, keep_default_na=False).set_index("original")["published"]

    def reword(text):
        if not isinstance(text, str):
            return text
        published = changes.get(text, text)
        if re.findall(r"\d+", published) != re.findall(r"\d+", text):
            raise ValueError(f"The wording of a table changes its numbers: {text}")
        return published

    return table.map(reword)


def station_counts(root):
    data = _wording(root, read_result(root, "tables/tab01.csv"))
    counts = data[["SPI stations", "SPEI stations"]].astype("Int64")
    return pd.DataFrame({"Stage": data["stage"], **counts, "Criterion": data["criterion"]})


def information_use(root):
    data = _wording(root, read_result(root, "tables/tabs04.csv"))
    data.columns = ["Component", "Information", "Scope"]
    added = pd.DataFrame([
        ("Regionalization", "1985–2015", "Station descriptors use the complete record"),
        ("Index fitting, sensitivity", "Through December 2010", "Distributions fitted without the test period"),
        ("Regionalization, sensitivity", "Through December 2010", "Station descriptors computed without the test period"),
    ], columns=data.columns)
    return pd.concat([data.iloc[:2], added.iloc[:1], data.iloc[2:], added.iloc[1:]], ignore_index=True)


def partition_diagnostics(root):
    data = _wording(root, read_result(root, "tables/tabs02.csv"))
    data.columns = ["Partition", "Silhouette", "Calinski–Harabasz", "Davies–Bouldin", "Stability"]
    return data


def aggregation_rules(root):
    data = _wording(root, read_result(root, "tables/tabs01.csv"))
    data.columns = ["Aggregation", "Definition", "Use"]
    added = pd.DataFrame([
        ("Mean configuration-level skill", "Form the skill of each configuration from its pooled error, then average "
         "across configurations", "Skill budget and share reproduced by memory"),
        ("Skill from the canonical RMSE", "Subtract from one the squared ratio between the canonical RMSE of a forecast "
         "and that of climatology", "Descriptive check on the aggregation order"),
    ], columns=data.columns)
    return pd.concat([data, added], ignore_index=True)


def model_settings(root):
    data = _wording(root, read_result(root, "tables/tabs03.csv"))
    data.columns = ["Model", "Global benchmark and attribution", "Confirmatory comparison"]
    return data


def additional_contrasts(root):
    data = read_result(root, "analysis/test_contrasts.parquet")
    data = data.loc[data["block_months"].eq(12)]
    rows = pd.DataFrame(ADDITIONAL_CONTRASTS, columns=["regime", "model_a", "model_b"])
    rows = rows.merge(data, on=list(rows.columns), how="left", validate="one_to_one")
    return pd.DataFrame({
        "Window": rows["regime"].map(REGIMES), "Forecast A": rows["model_a"].map(MODELS),
        "Forecast B": rows["model_b"].map(MODELS), "RMSE difference, A minus B": rows["rmse_difference"],
        LOW: rows["ci95_low"], HIGH: rows["ci95_high"], "Holm p, superiority": rows["superiority_holm_p"],
        "Holm p, equivalence": rows["equivalence_holm_p"], "Classification": rows["classification"].map(CLASSES),
    })


def observed_month_contrasts(root):
    data = read_result(root, "observed_months/contrasts.csv")
    return pd.DataFrame({
        "Period": data["period"], "Forecast": data["forecast"], "Block (months)": data["block length (months)"],
        "RMSE, forecast": data["RMSE of the forecast"], "RMSE, regression": data["RMSE of the regression"],
        "RMSE difference": data["difference"], LOW: data["95% CI low"], HIGH: data["95% CI high"],
        "Holm p, superiority": data["Holm p for superiority"], "Holm p, equivalence": data["Holm p for equivalence"],
        "Classification": data["classification"],
    })


def skill_by_fraction(root):
    data = read_result(root, "observed_months/by_fraction.csv")
    return pd.DataFrame({
        "Period": data["period"], "Observed fraction": data["observed fraction"].str.replace("All", "All levels"),
        "Configurations": data["configurations"], "Squared fraction (%)": data["squared fraction (%)"],
        "Fraction (%)": data["fraction (%)"], "Damped persistence (%)": data["skill of damped persistence (%)"],
        "Observed months only (%)": data["skill of the observed months only (%)"],
        "Observed-months regression (%)": data["skill of the observed-months regression (%)"],
        "Convex-weight ensemble (%)": data["skill of the convex-weight ensemble (%)"],
        "RMSE difference": data["RMSE difference, ensemble minus regression"],
        LOW: data["95% CI low"], HIGH: data["95% CI high"],
        "Holm p, superiority": data["Holm p for superiority"], "Classification": data["classification"],
    })


def regional_skill(root):
    """Join the regional skill with the number of cells whose difference the Holm adjustment detected."""
    data = read_result(root, "tables/tabs05.csv")
    cells = read_result(root, "analysis/paired_contrasts.parquet")
    cells = cells.loc[cells["type"].eq("cell") & cells["block_months"].eq(12)]
    detected = cells["classification_400"].ne("inconclusive")
    better = cells["difference"].lt(0)
    ensemble = cells["model_a"].isin(["E5", "E6"])
    keys = [cells["index"], cells["regime"].map(REGIMES).rename("regime"), cells["region_a"].rename("region")]
    counts = pd.DataFrame({
        "Detected, ensemble": detected & better & ensemble,
        "Detected, individual model": detected & better & ~ensemble,
        "Detected, damped persistence": detected & ~better,
    }).groupby(keys).sum().reset_index()
    data = data.merge(counts, on=["index", "regime", "region"], how="left", validate="one_to_one")
    return pd.DataFrame({
        "Index": data["index"], "Window": data["regime"], "Region": data["region"].map(REGIONS),
        "Ensemble": data["model"].map(MODELS), "Skill": data["skill"], **data[counts.columns[3:]],
    })


def episode_detection(root):
    data = read_result(root, "tables/tabs07.csv")
    return pd.DataFrame({
        "Index": data["index"], "Support": data["level"].map(LEVELS), "Window": data["regime"].map(REGIMES),
        "Forecast": data["role"].map(MODELS), "Observed episodes": data["observed_episodes"],
        "Forecast episodes": data["predicted_episodes"], "POD": data["probability_of_detection"],
        "FAR": data["false_alarm_ratio"], "CSI": data["critical_success_index"],
    })


def distribution_scores(root):
    data = read_result(root, "tables/tabs08.csv")
    return pd.DataFrame({
        "Index": data["index"], "Window": data["regime"].map(REGIMES), "Forecast": data["role"].map(MODELS),
        "CRPS": data["crps"], "Coverage, 80% interval": data["coverage_80"], "Coverage, 95% interval": data["coverage_95"],
        "Width, 95% interval": data["width_95"],
    })


def block_length_detections(root):
    """Place the three block lengths in columns and add the total of both window regimes."""
    data = read_result(root, "tables/tabs06.csv")
    total = data.groupby(["family", "block_months"], as_index=False)[["contrasts", "detected"]].sum()
    data = pd.concat([data.assign(window=data["regime"].map(REGIMES)), total.assign(window="Both")])
    table = data.pivot(index=["family", "window", "contrasts"], columns="block_months", values="detected")
    table = table.reindex([*REGIMES.values(), "Both"], level="window").reset_index()
    table.columns = ["Family size", "Window", "Contrasts", *(f"Detected, {months} months" for months in (12, 24, 36))]
    return table


def external_support(root):
    data = read_result(root, "tables/tabs09.csv").sort_values(["index", "end_year"], ascending=[False, True])
    regions = data["regions"].str.split("+").map(lambda codes: ", ".join(REGIONS[code] for code in codes))
    years = data["start_year"].astype(str) + "–" + data["end_year"].astype(str)
    table = pd.DataFrame({"Index": data["index"], "Years": years, "Stations": data["stations"], "Regions": regions})
    return table.reset_index(drop=True)


BUILDERS = {
    "Table S1": station_counts, "Table S2": information_use, "Table S3": partition_diagnostics,
    "Table S4": aggregation_rules, "Table S5": model_settings, "Table S6": additional_contrasts,
    "Table S7": observed_month_contrasts, "Table S8": skill_by_fraction, "Table S9": regional_skill,
    "Table S10": episode_detection, "Table S11": distribution_scores, "Table S12": block_length_detections,
    "Table S13": external_support,
}


def _cell(column, value):
    """Format one value: three decimals, one for percentages, a true minus sign and NA for missing values."""
    if pd.isna(value):
        return "NA"
    if isinstance(value, str):
        return value
    if pd.api.types.is_integer(value):
        return f"{value:,}"
    if column.startswith("Holm p") and value < 0.001:
        return "< 0.001"
    text = f"{value:.1f}" if column.endswith("(%)") else f"{value:.3f}"
    return text.replace("-", "\u2212") if float(text) else text.lstrip("-")


def formatted_table(table):
    """Return the table as printed, with the limits of each interval in one column."""
    shown = pd.DataFrame({column: [_cell(column, value) for value in table[column]] for column in table})
    if LOW in shown:
        limits = [low if low == "NA" else f"{low} to {high}" for low, high in zip(shown[LOW], shown[HIGH], strict=True)]
        shown.insert(shown.columns.get_loc(LOW), "95% interval", limits)
        shown = shown.drop(columns=[LOW, HIGH])
    return shown


def supplementary_tables(root):
    """Build every registered table with its title and note."""
    register = pd.read_csv(root / REGISTER, keep_default_na=False)
    if register["label"].tolist() != list(BUILDERS):
        raise ValueError(f"The list {REGISTER} must follow the numbering of the supplement.")
    return {row.label: (BUILDERS[row.label](root), row.title, row.note) for row in register.itertuples(index=False)}


def export_tables(root, folder):
    """Write one full-precision CSV per table and a formatted version of all of them."""
    text, files = ["# Supplementary tables"], []
    for label, (table, title, note) in supplementary_tables(root).items():
        path = folder / f"{label.replace(' ', '_')}.csv"
        table.to_csv(path, index=False, lineterminator="\n")
        files.append((path, len(table)))
        shown = formatted_table(table)
        text += ["", f"**{label}.** {title}", "", "| " + " | ".join(shown.columns) + " |", "|" + "---|" * shown.shape[1]]
        text += ["| " + " | ".join(row) + " |" for row in shown.itertuples(index=False, name=None)]
        text += ["", f"*Note.* {note}"] if note else []
    path = folder / "supplementary_tables.md"
    path.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    return [*files, (path, None)]
