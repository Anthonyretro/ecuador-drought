"""Draw the fifteen supplementary figures from their registered panel tables."""

from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter

from .article_data import DRIVERS, MODELS, PERIODS, REGION_METHODS, REGIMES
from .article_figures import INDICES, INK, map_frame, model_style, plot_regions, show_grid, style_line
from .figure_style import annotation_colors, figure_size, grid_image, panel_title, signed_limits


VARIANTS = {"reference": "Full fit", "restricted_fit": "Restricted fit"}
ROLE_ORDER = ("nominal_individual", "nominal_ensemble")


def alternative_regions(panels, profile, world):
    fig, axes = plt.subplots(1, 3, figsize=figure_size(profile, 79))
    for number, (method, name) in enumerate(REGION_METHODS.items()):
        axis = axes[number]
        map_frame(axis, world, labels=number == 0)
        stations = panels["regions"].loc[panels["regions"]["method"].eq(method)]
        plot_regions(axis, stations, profile)
        panel_title(axis, number, name)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=8,
               columnspacing=0.7, handletextpad=0.15)
    return fig


def affinity_projection(panels, profile, world):
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 91), sharey=True, sharex=True)
    data = panels["projection"]
    for number, network in enumerate(("reference", "SPI")):
        axis = axes[number]
        for key, style in profile["regions"].items():
            rows = data.loc[data["region"].eq(key)]
            stations = rows.loc[rows["network"].eq(network)]
            axis.scatter(stations["pc1"], stations["pc2"], s=17, marker=style["marker"], color=style["color"],
                         edgecolor=INK, linewidth=0.38, label=key)
            centers = rows.loc[rows["network"].eq("centroid")]
            axis.scatter(centers["pc1"], centers["pc2"], marker="+", color=INK, s=39, linewidth=1.2, zorder=4)
        if network == "SPI":
            uncertainty = data.loc[data["network"].eq("SPI") & data["uncertain_region"].eq(True)]
            axis.scatter(uncertainty["pc1"], uncertainty["pc2"], s=40, facecolor="none", edgecolor=INK, linewidth=0.62)
        axis.axhline(0, linewidth=0.55, color="#8A8A8A")
        axis.axvline(0, linewidth=0.55, color="#8A8A8A")
        axis.set_xlabel(f"PC1 ({data['pc1_variance'].iloc[0]:.1%})")
        panel_title(axis, number, "Reference stations" if number == 0 else "SPI transfer")
    axes[0].set_ylabel(f"PC2 ({data['pc2_variance'].iloc[0]:.1%})")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.extend([
        Line2D([], [], linestyle="", marker="+", color=INK),
        Line2D([], [], linestyle="", marker="o", color=INK, markerfacecolor="none"),
    ])
    labels.extend(["Centroid", "Uncertain assignment"])
    fig.legend(handles, labels, loc="outside lower center", ncols=5, columnspacing=0.8, handletextpad=0.25)
    return fig


def selection_transfer(panels, profile, world):
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 83))
    data = panels["scores"]
    for number, (regime, name) in enumerate(REGIMES.items()):
        axis = axes[number]
        frame = data.loc[data["regime"].eq(regime)].pivot(index="model", columns="period", values="skill")
        lower, upper = float(frame.min().min()), float(frame.max().max())
        pad = max((upper - lower) * 0.06, 0.02)
        axis.plot([lower - pad, upper + pad], [lower - pad, upper + pad], color="#777777", linestyle=":", linewidth=1)
        choices = {
            "E5": ("*", "#3F3C75"), "lightgbm": ("D", "#009E73"),
            "damped_persistence": ("^", INK),
        }
        for model, row in frame.iterrows():
            shape, color = choices.get(model, ("s", "#0072B2") if model.startswith("E") else ("o", "#858585"))
            axis.scatter(row["selection"], row["test"], s=26 if model in choices else 14, color=color,
                         marker=shape, linewidth=0.32, edgecolor=INK)
        axis.set(xlim=(lower - pad, upper + pad), ylim=(lower - pad, upper + pad),
                 xlabel="Selection MSE skill score", ylabel="Confirmation MSE skill score")
        axis.set_xscale("symlog", linthresh=0.1)
        axis.set_yscale("symlog", linthresh=0.1)
        show_grid(axis, "both")
        panel_title(axis, number, name)
    names = [(MODELS["E5"], "*"), ("LightGBM", "D"), ("Damped persistence", "^"), ("Other ensemble", "s"), ("Other candidate", "o")]
    fig.legend(handles=[Line2D([], [], linestyle="", marker=shape, color=INK, label=name, markersize=4) for name, shape in names],
               loc="outside lower center", ncols=3)
    return fig


def fitting_sensitivity(panels, profile, world):
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 69), sharey=True, sharex=True)
    order = ["climatology", "persistence", "damped_persistence", "lightgbm"]
    for number, (regime, name) in enumerate(REGIMES.items()):
        axis = axes[number]
        data = panels["sensitivity"].loc[panels["sensitivity"]["regime"].eq(regime)]
        scores = data.pivot(index="model", columns="index_variant", values="rmse").reindex(order)
        rows = np.arange(len(order))
        axis.hlines(rows, scores["reference"], scores["restricted_fit"], color="#A0A0A0", linewidth=1)
        for variant, symbol, color in (("reference", "o", "#0072B2"), ("restricted_fit", "s", "#D55E00")):
            axis.scatter(scores[variant], rows, marker=symbol, s=21, color=color, edgecolor=INK, linewidth=0.45, label=VARIANTS[variant])
        axis.set(yticks=rows, yticklabels=[MODELS[name] for name in order], xlabel="Canonical RMSE")
        show_grid(axis, "x")
        panel_title(axis, number, name)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def regional_stability(panels, profile, world):
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 58))
    frame = panels["stability"].set_index("index").reindex(["SPI", "SPEI", "all"])
    labels = ["SPI", "SPEI", "Combined"]
    for number, (column, ylabel, face) in enumerate((
        ("adjusted_rand", "Adjusted Rand index", "#56B4E9"),
        ("share_reassigned", "Reassigned stations", "#E69F00"),
    )):
        axis = axes[number]
        values = frame[column]
        bars = axis.bar(labels, values, width=0.55, color=face, linewidth=0.45, edgecolor=INK)
        axis.bar_label(bars, labels=[f"{item:.3f}" for item in values] if number == 0 else [
            f"{row.share_reassigned:.1%}\n{row.reassigned}/{row.stations}" for row in frame.itertuples()],
                       padding=3, fontsize=7)
        axis.set(ylabel=ylabel, ylim=(0, 1.08 if number == 0 else max(values) * 1.38))
        if number:
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            axis.yaxis.set_major_locator(MultipleLocator(0.05))
        show_grid(axis)
        panel_title(axis, number, "Partition agreement" if number == 0 else "Aligned reassignments")
    return fig


def extreme_support(panels, profile, world):
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 65), sharey=True)
    data = panels["extremes"]
    for number, (regime, title) in enumerate(REGIMES.items()):
        axis = axes[number]
        frame = data.loc[data["regime"].eq(regime)].set_index("index_variant").reindex(VARIANTS)
        for offset, (name, color, hatch) in enumerate((("observed", "#0072B2", ""), ("predicted", "#E69F00", "//"))):
            bars = axis.bar(np.arange(2) + (offset - 0.5) * 0.33, frame[name], width=0.30,
                            color=color, hatch=hatch, linewidth=0.43, edgecolor=INK, label=name.title())
            axis.bar_label(bars, padding=2, fontsize=7)
        axis.set(xticks=range(2), xticklabels=list(VARIANTS.values()), ylabel="Cases at or below −2")
        axis.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        axis.margins(y=0.18)
        show_grid(axis)
        panel_title(axis, number, title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def temporal_stability(panels, profile, world):
    fig, axes = plt.subplots(2, 2, figsize=figure_size(profile, 123))
    data = panels["scores"]
    x, y = "skill_damped_persistence_selection", "skill_damped_persistence_test"
    for number, (role, regime) in enumerate(product(ROLE_ORDER, REGIMES)):
        axis = axes.flat[number]
        frame = data.loc[data["regime"].eq(regime) & data["role"].eq(role)]
        lower = min(frame[x].min(), frame[y].min(), -0.05)
        upper = max(frame[x].max(), frame[y].max(), 0.12)
        padding = (upper - lower) * 0.06
        limits = (lower - padding, upper + padding)
        axis.fill_between([limits[0], 0], 0, limits[1], color="#EDEDED")
        axis.fill_between([0, limits[1]], limits[0], 0, color="#EDEDED")
        axis.plot(limits, limits, linestyle=":", color="#5F5F5F", linewidth=0.8)
        for index, marker, color in (("SPI", "o", "#0072B2"), ("SPEI", "^", "#D55E00")):
            rows = frame.loc[frame["index"].eq(index)]
            axis.scatter(rows[x], rows[y], s=12, marker=marker, color=color, edgecolor=INK, linewidth=0.32, label=index)
        axis.set(xlim=limits, ylim=limits, xlabel="Selection skill", ylabel="Confirmation skill")
        axis.text(0.97, 0.05, f"Same sign {frame['same_sign'].sum()}/{len(frame)}", ha="right", va="bottom",
                  transform=axis.transAxes, fontsize=7,
                  bbox={"boxstyle": "square,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})
        panel_title(axis, number, f"{role.removeprefix('nominal_').title()} | {REGIMES[regime]}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def block_lengths(panels, profile, world):
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 64), sharey=True)
    data = panels["contrasts"]
    for number, (regime, title) in enumerate(REGIMES.items()):
        axis = axes[number]
        frame = data.loc[data["regime"].eq(regime)]
        sizes = sorted(frame["block_months"].unique())
        for offset, (family, paint, hatch) in enumerate(((312, "#A7A7A7", ".."), (400, "#0072B2", "//"))):
            counts = frame.loc[frame["family"].eq(family)].set_index("block_months").reindex(sizes)
            bars = axis.bar(np.arange(len(sizes)) + (offset - 0.5) * 0.32, counts["detected"], width=0.29,
                            color=paint, edgecolor=INK, linewidth=0.45, hatch=hatch, label=f"{family} contrasts")
            axis.bar_label(bars, padding=2, fontsize=7)
        axis.set(xticks=range(len(sizes)), xticklabels=sizes, xlabel="Block length (months)", ylabel="Adjusted detections")
        axis.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        axis.margins(y=0.17)
        show_grid(axis)
        panel_title(axis, number, title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def station_distribution(panels, profile, world):
    fig, axes = plt.subplots(2, 2, figsize=figure_size(profile, 121), sharey=True)
    data = panels["scores"]
    order = list(profile["regions"])
    for number, (index, regime) in enumerate(product(INDICES, REGIMES)):
        axis = axes.flat[number]
        frame = data.loc[data["index"].eq(index) & data["regime"].eq(regime)]
        for position, region in enumerate(order):
            rows = frame.loc[frame["region"].eq(region)].sort_values("station")
            values = rows["skill"].dropna()
            style = profile["regions"][region]
            shift = np.linspace(-0.22, 0.22, len(values)) if len(values) > 1 else np.zeros(len(values))
            axis.scatter(position + shift, values, s=11, marker=style["marker"],
                         color=style["color"], edgecolor=INK, linewidth=0.34)
            axis.hlines(values.median(), position - 0.23, position + 0.23, color=INK, linewidth=1.6, zorder=3)
        axis.axhline(0, color="#686868", linestyle=":", linewidth=0.7)
        axis.set(xticks=range(len(order)), xticklabels=order, ylabel="Station skill", xlabel="Region")
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        show_grid(axis)
        panel_title(axis, number, f"{index} | {REGIMES[regime]}")
    return fig


def regional_pairs(panels, profile, world):
    fig, axes = plt.subplots(2, 2, figsize=figure_size(profile, 114))
    data = panels["pairs"]
    regions = list(profile["regions"])
    norm = signed_limits(data["difference"], -data["difference"])
    for number, (index, regime) in enumerate(product(INDICES, REGIMES)):
        axis = axes.flat[number]
        frame = data.loc[data["index"].eq(index) & data["regime"].eq(regime)]
        matrix = frame.pivot(index="region_a", columns="region_b", values="difference").reindex(index=regions, columns=regions)
        matrix = matrix.combine_first(-matrix.T).fillna(0.0)
        image = grid_image(axis, matrix, profile, norm=norm, signed=True)
        for row in frame.loc[frame["classification_400"].ne("inconclusive")].itertuples():
            a, b = regions.index(row.region_a), regions.index(row.region_b)
            axis.scatter([b, a], [a, b], marker="s", s=28, facecolor="none", edgecolor=INK, linewidth=0.9)
        panel_title(axis, number, f"{index} | {REGIMES[regime]}")
    fig.colorbar(image, ax=list(axes.flat), fraction=0.04, label="Skill difference (row minus column)")
    fig.legend(handles=[
        Line2D([], [], linestyle="", marker="_", color=INK, label="Negative difference"),
        Line2D([], [], linestyle="", marker="s", markerfacecolor="none", color=INK, label="Adjusted detection"),
    ], loc="outside lower center", ncols=2)
    return fig


def climate_regions(panels, profile, world):
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 77))
    data = panels["permutation"]
    norm = signed_limits(data["rmse_change"])
    drivers = ("enso", "climate_pdo", "climate_dmi", "climate_tna")
    for number, (stage, title) in enumerate(PERIODS.items()):
        axis = axes[number]
        frame = data.loc[data["stage"].eq(stage)].pivot(index="region", columns="group", values="rmse_change")
        frame = frame.reindex(index=profile["regions"], columns=drivers).rename(columns=DRIVERS)
        image = grid_image(axis, frame, profile, norm=norm, signed=True)
        panel_title(axis, number, title)
        axis.set_xlabel("Climate group")
    fig.colorbar(image, ax=list(axes), fraction=0.047, label="Permutation change in RMSE",
                 ticks=norm.inverse(np.linspace(0, 1, 5)), format="%.3f")
    fig.legend(handles=[Line2D([], [], linestyle="", marker="_", color=INK, label="Negative change")],
               loc="outside lower center")
    return fig


def local_effects(panels, profile, world):
    fig, axes = plt.subplots(2, 2, figsize=figure_size(profile, 107))
    names = {
        "oni": "Oceanic Niño Index", "nino34_ersstv5": "Niño 3.4", "nino12_ersstv5": "Niño 1+2",
        "mei_v2": "Multivariate ENSO Index", "soi": "Southern Oscillation Index",
        "tna": "Tropical North Atlantic index", "pdo": "Pacific Decadal Oscillation", "dmi": "Dipole Mode Index",
    }
    for number, (_, frame) in enumerate(panels["effects"].groupby("panel", sort=True)):
        axis = axes.flat[number]
        header = frame.iloc[0]
        feature, lag = header["feature"].removeprefix("climate_").split("_lag_")
        axis.fill_between(frame["predictor"], frame["low"], frame["high"], color="#DBEBF3", label="Fold range")
        axis.plot(frame["predictor"], frame["mean"], marker="o", markersize=2.7, color="#0072B2", label="Fold mean")
        axis.axhline(0, color="#555555", linestyle=":", linewidth=0.75)
        span = "month" if int(lag) == 1 else "months"
        axis.set(xlabel=f"{names[feature]} (lag {int(lag)} {span})", ylabel="Accumulated effect")
        panel_title(axis, number, f"{header['index']}-{header['scale']} | Lead {header['lead']} | {MODELS[header['model']]}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def leads_and_scales(panels, profile, world):
    fig, axes = plt.subplots(2, 3, figsize=figure_size(profile, 111), sharex=True, sharey=True)
    data = panels["rmse"]
    for number, (index, scale) in enumerate(product(INDICES, (3, 6, 12))):
        axis = axes.flat[number]
        frame = data.loc[data["index"].eq(index) & data["scale"].eq(scale)]
        if scale <= 6:
            axis.axvspan(scale, 6.5, color="#EAEAEA")
        for role in profile["roles"]:
            rows = frame.loc[frame["role"].eq(role)].sort_values("lead")
            style_line(axis, rows["lead"], rows["rmse"], model_style(role, profile), label=MODELS[role])
        axis.set(xticks=[1, 3, 6], xlim=(0.75, 6.5))
        if number % 3 == 0:
            axis.set_ylabel("Mean regional RMSE")
        if number >= 3:
            axis.set_xlabel("Forecast lead (months)")
        show_grid(axis)
        panel_title(axis, number, f"{index} | {scale}-month scale")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def oceanic_conditions(panels, profile, world):
    fig, axes = plt.subplots(2, 2, figsize=figure_size(profile, 107))
    data = panels["conditional"]
    norm = signed_limits(data["skill_damped_persistence"])
    columns = ("cold", "neutral", "warm")
    for number, (index, regime) in enumerate(product(INDICES, REGIMES)):
        axis = axes.flat[number]
        frame = data.loc[data["index"].eq(index) & data["regime"].eq(regime)]
        score = frame.pivot(index="region", columns="condition_value", values="skill_damped_persistence")
        score = score.reindex(index=profile["regions"], columns=columns).rename(columns=str.title)
        cases = frame.pivot(index="region", columns="condition_value", values="cases")
        cases = cases.reindex(index=profile["regions"], columns=columns)
        image = grid_image(axis, score, profile, norm=norm, signed=True, sign_marks=False)
        for row, col in product(range(len(score)), range(len(columns))):
            if np.isfinite(cases.iat[row, col]):
                rgb = image.cmap(norm(score.iat[row, col]))[:3]
                ink = annotation_colors(rgb).item()
                axis.text(col + 0.07, row, str(int(cases.iat[row, col])), ha="center", va="center",
                          color=ink, fontsize=7)
                if score.iat[row, col] < 0:
                    axis.scatter(col - 0.32, row - 0.18, marker="v", s=11, facecolor=ink,
                                 edgecolor="none", zorder=3)
        panel_title(axis, number, f"{index} | {REGIMES[regime]}")
    fig.colorbar(image, ax=list(axes.flat), fraction=0.04, label="Conditional MSE skill score")
    fig.legend(handles=[Line2D([], [], linestyle="", marker="v", color=INK, label="Negative skill. Numbers show evaluated cases.")],
               loc="outside lower center")
    return fig


def regional_calibration(panels, profile, world):
    fig, axes = plt.subplots(2, 2, figsize=figure_size(profile, 110), sharex=True)
    levels = [("coverage_80", 0.80, "o", "#D55E00", ":"), ("coverage_95", 0.95, "s", "#0072B2", "--")]
    regions = list(profile["regions"])
    for number, (index, regime) in enumerate(product(INDICES, REGIMES)):
        axis = axes.flat[number]
        data = panels["calibration"]
        frame = data.loc[data["index"].eq(index) & data["regime"].eq(regime)].set_index("region").reindex(regions)
        positions = np.arange(len(regions))
        for item, (column, target, marker, color, line) in enumerate(levels):
            axis.axvline(target, color=color, linestyle=line, linewidth=0.9)
            axis.scatter(frame[column], positions + (item - 0.5) * 0.31, marker=marker, color=color,
                         s=20, linewidth=0.36, edgecolor=INK, label=f"Nominal {target:.0%}")
        axis.set(yticks=positions, yticklabels=regions)
        if number >= 2:
            axis.set_xlabel("Empirical coverage")
        axis.invert_yaxis()
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        show_grid(axis, "x")
        panel_title(axis, number, f"{index} | {REGIMES[regime]}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


SUPPLEMENT_FIGURES = {
    "figs01": alternative_regions, "figs02": affinity_projection, "figs03": selection_transfer, "figs04": fitting_sensitivity,
    "figs05": regional_stability, "figs06": extreme_support, "figs07": temporal_stability, "figs08": block_lengths,
    "figs09": station_distribution, "figs10": regional_pairs, "figs11": climate_regions, "figs12": local_effects,
    "figs13": leads_and_scales, "figs14": oceanic_conditions, "figs15": regional_calibration,
}
