"""Draw the nine main figures using prepared article panel tables."""

from itertools import product

import geopandas as gpd
import matplotlib.colors as colors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .article_data import BASE_MODELS, DRIVERS, MODELS, OBSERVED_FRACTION, PERIODS, REGIMES
from .figure_style import annotation_colors, figure_size, grid_image, panel_title, signed_limits


INDICES = ("SPI", "SPEI")
COUNTRY_BOUNDS = (-81.25, -74.72, -5.22, 1.72)
GRID = "#E5E5E5"
INK = "#202020"
GLOBAL_ORDER = ("climatology", "persistence", "damped_persistence", *BASE_MODELS, "stacking")


def open_country_map(path):
    """Limit Natural Earth geometry to the continental study area."""
    west, east, south, north = COUNTRY_BOUNDS
    world = gpd.read_file(path, columns=["ADMIN"], bbox=(west, south, east, north))
    if world.crs is None or not world["ADMIN"].eq("Ecuador").any():
        raise ValueError("A geographic Natural Earth map including Ecuador is required.")
    return world.to_crs("EPSG:4326").clip((west, south, east, north))


def map_frame(axis, world, *, labels=True, terrain=None):
    country = world.loc[world["ADMIN"].eq("Ecuador")]
    country.plot(ax=axis, color="#F0F0F0", edgecolor="none", zorder=0)
    if terrain is not None:
        surface, extent = terrain
        axis.imshow(surface, extent=extent, cmap="gray", vmin=0, vmax=1, interpolation="bilinear", zorder=1)
    country.boundary.plot(ax=axis, color="#555C60", linewidth=0.62, zorder=2)
    west, east, south, north = COUNTRY_BOUNDS
    axis.set(xlim=(west, east), ylim=(south, north), aspect="equal")
    axis.set_xticks([-81, -78, -75], ["81°W", "78°W", "75°W"])
    axis.set_yticks([-4, -2, 0], ["4°S", "2°S", "0°"])
    if not labels:
        axis.tick_params(labelleft=False)
    axis.tick_params(length=2, pad=2)


def plot_regions(axis, frame, profile):
    for region, style in profile["regions"].items():
        rows = frame.loc[frame["region"].eq(region)]
        axis.scatter(rows["longitude"], rows["latitude"], s=14, marker=style["marker"],
                     color=style["color"], edgecolor=INK, linewidth=0.35, label=region, zorder=3)


def model_style(model, profile):
    """Use stable marker, line and color encodings across figures."""
    if model in profile["roles"]:
        return profile["roles"][model]
    if model in profile["base_models"]:
        style = profile["base_models"][model]
        return {"color": style["color"], "marker": style["marker"], "line": style.get("line", "--")}
    return {"color": "#3F3C75", "marker": "*", "line": "-"}


def style_line(axis, x, y, style, *, label=None):
    axis.plot(x, y, color=style["color"], marker=style["marker"], linestyle=style["line"],
              markersize=3.4, markeredgecolor=INK, markeredgewidth=0.35, label=label)


def show_grid(axis, direction="y"):
    axis.grid(axis=direction, color=GRID, linewidth=0.55)
    axis.set_axisbelow(True)


def network_figure(panels, profile, world, *, terrain=None):
    fig = plt.figure(figsize=figure_size(profile, 140))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.22, 1], width_ratios=[1, 1, 0.86])
    support = panels["support"]
    for number, index in enumerate(INDICES):
        axis = fig.add_subplot(grid[0, number])
        map_frame(axis, world, labels=number == 0, terrain=terrain)
        # Hold each map at the top of its cell so the panel titles share one baseline with the bar chart.
        axis.set_anchor("N")
        plot_regions(axis, panels["stations"].loc[panels["stations"]["index"].eq(index)], profile)
        n = support.loc[support["index"].eq(index), "stations"].sum()
        panel_title(axis, number, f"{index} network (n = {n})")
        if number == 0:
            # A 0.90° east–west span is 100 km at this latitude to the shown precision.
            # The bar sits in the empty south-east corner, outside the country and away from any station.
            x0, x1, y = -76.35, -75.45, -4.76
            axis.plot([x0, x1], [y, y], color=INK, linewidth=1.35, zorder=5, solid_capstyle="butt")
            axis.text((x0 + x1) / 2, y + 0.11, "100 km", ha="center", va="bottom", fontsize=6.8, zorder=5,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 0.5})
            region_handles, region_names = axis.get_legend_handles_labels()
    axis = fig.add_subplot(grid[0, 2])
    wide = support.pivot(index="region", columns="index", values="stations").reindex(profile["regions"])
    positions = np.arange(len(wide))
    for number, index in enumerate(INDICES):
        axis.barh(positions + (number - 0.5) * 0.36, wide[index], height=0.30,
                  color=("#0072B2", "#E9BC5D")[number], edgecolor=INK,
                  linewidth=0.35, hatch=("", "//")[number], label=index)
    axis.set(yticks=positions, yticklabels=wide.index, xlabel="Stations")
    axis.invert_yaxis()
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    axis.legend(loc="lower right", fontsize=7)
    show_grid(axis, "x")
    panel_title(axis, 2, "Station support")

    axis = fig.add_subplot(grid[1, :])
    calendar = panels["calendar"].set_index("period")
    order = ["Observations", *calendar.index[calendar.index.str.startswith("Fold ")], "Selection", "Confirmation"]
    start_obs = pd.Timestamp(calendar.at["Observations", "first_target"])
    names = []
    for position, period in enumerate(order):
        start = pd.Timestamp(calendar.at[period, "first_target"])
        end = pd.Timestamp(calendar.at[period, "last_target"]) + pd.offsets.MonthBegin()
        if period.startswith("Fold"):
            axis.barh(position, (start - start_obs).days, left=mdates.date2num(start_obs),
                      height=0.65, color="#E9EDF0", edgecolor="#9DAAB0", linewidth=0.3)
            face, hatch = "#536F7C", "\\\\"
        elif period == "Observations":
            face, hatch = "#9AA7AE", ""
        else:
            style = profile["periods"][period.lower()]
            face, hatch = style["color"], style["hatch"]
        axis.barh(position, (end - start).days, left=mdates.date2num(start),
                  height=0.65, color=face, edgecolor=INK, linewidth=0.35, hatch=hatch)
        names.append(period.replace("Fold", "Validation"))
    axis.set(yticks=range(len(order)), yticklabels=names, xlabel="Target year")
    axis.invert_yaxis()
    axis.xaxis.set_major_locator(mdates.YearLocator(5))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    last_obs = pd.Timestamp(calendar.at["Observations", "last_target"])
    axis.set_xlim(start_obs - pd.DateOffset(months=4), last_obs + pd.DateOffset(months=4))
    axis.set_ylim(len(order) - 0.45, -1.34)
    axis.legend(handles=[Patch(facecolor="#E9EDF0", edgecolor="#9DAAB0", label="Pre-validation history"),
                         Patch(facecolor="#536F7C", edgecolor=INK, hatch="\\", label="Validation block")],
                loc="upper right", fontsize=7, ncols=2, borderaxespad=0.15)
    panel_title(axis, 3, "Expanding-window validation and confirmation")
    fig.legend(region_handles, region_names, loc="outside lower center", ncols=8, columnspacing=1.05, handletextpad=0.23)
    return fig


def overlap_figure(panels, profile, world):
    fig, axes = plt.subplots(1, 3, figsize=figure_size(profile, 89), gridspec_kw={"width_ratios": [0.75, 1, 1]})
    matrix = panels["windows"].pivot(index="scale", columns="lead", values="observed_fraction")
    image = grid_image(axes[0], matrix, profile, norm=colors.Normalize(0, 1))
    for row, col in product(range(len(matrix.index)), range(len(matrix.columns))):
        fraction = matrix.iat[row, col]
        axes[0].text(col, row, f"{fraction:.0%}", ha="center", va="center",
                     color=annotation_colors(image.cmap(fraction)[:3]).item(), fontsize=7)
    axes[0].set(xlabel="Forecast lead (months)", ylabel="Index scale (months)")
    panel_title(axes[0], 0, OBSERVED_FRACTION)
    for axis, value, label, panel in (
        (axes[1], "rmse", "Canonical RMSE", "Forecast error"),
        (axes[2], "skill", "MSE skill vs damped persistence", "Benchmark skill"),
    ):
        for model in GLOBAL_ORDER:
            scores = panels["scores"].loc[panels["scores"]["model"].eq(model)].sort_values("observed_fraction")
            style_line(axis, scores["observed_fraction"], scores[value], model_style(model, profile), label=MODELS[model])
        axis.set(xlabel=OBSERVED_FRACTION, ylabel=label)
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        show_grid(axis)
        panel_title(axis, 1 if value == "rmse" else 2, panel)
    axes[2].set_yscale("symlog", linthresh=0.1)
    axes[2].axhline(0, color=INK, linewidth=0.6)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def decomposition_figure(panels, profile, world):
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 83), sharex=True)
    maximum = float(panels["decomposition"]["rmse"].max())
    for number, (regime, label) in enumerate(REGIMES.items()):
        axis = axes[number]
        frame = panels["decomposition"].loc[panels["decomposition"]["regime"].eq(regime)]
        positions = np.arange(len(frame))
        for row, (model, rmse) in enumerate(zip(frame["model"], frame["rmse"], strict=True)):
            style = model_style(model, profile)
            axis.barh(row, rmse, height=0.68, color=style["color"], edgecolor=INK, linewidth=0.32)
            axis.text(rmse + 0.012, row, f"{rmse:.3f}", va="center", fontsize=7)
        axis.set(yticks=positions, yticklabels=frame["model"].map(MODELS), xlim=(0, maximum + 0.12), xlabel="Canonical RMSE")
        axis.invert_yaxis()
        show_grid(axis, "x")
        panel_title(axis, number, label)
    share = panels["decomposition"].loc[panels["decomposition"]["regime"].eq("partial"), "memory_share"].dropna().iloc[-1]
    fig.supxlabel(f"With partial overlap, memory reproduces {share:.1%} of stacking skill", fontsize=8)
    return fig


def comparison_figure(panels, profile, world):
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 145), sharey=True, sharex=True)
    order = (*GLOBAL_ORDER[:-1], *[f"E{i}" for i in range(1, 10)], "R0", "R1", "R2")
    steps = np.arange(len(order))
    for number, (regime, label) in enumerate(REGIMES.items()):
        axis = axes[number]
        rows = panels["scores"].loc[panels["scores"]["regime"].eq(regime)]
        values = rows.pivot(index="model", columns="period", values="rmse").reindex(order)
        axis.hlines(steps, values["selection"], values["test"], color="#A9A9A9", linewidth=0.8)
        selection, confirmation = (profile["periods"][period] for period in ("selection", "confirmation"))
        axis.scatter(values["selection"], steps, s=20, facecolor="white", edgecolor=selection["color"],
                     marker=selection["marker"], linewidth=0.9, label="Selection")
        axis.scatter(values["test"], steps, s=17, color=confirmation["color"], edgecolor=INK, linewidth=0.25,
                     marker=confirmation["marker"], label="Confirmation", zorder=3)
        axis.axvline(values.at["damped_persistence", "test"], color="#3A3A3A", linestyle=":", linewidth=1)
        axis.set(yticks=steps, yticklabels=[MODELS.get(model, model) for model in order], xlabel="Canonical RMSE")
        show_grid(axis, "x")
        panel_title(axis, number, label)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def ensemble_figure(panels, profile, world):
    fig, axes = plt.subplots(2, 2, figsize=figure_size(profile, 169), gridspec_kw={"height_ratios": [0.8, 1.2]})
    intervals = panels["contrasts"]
    candidates = profile["panels"]["ensemble_contrasts"]
    limit = (intervals["lower"].min() - 0.012, intervals["upper"].max() + 0.012)
    for number, (regime, label) in enumerate(REGIMES.items()):
        axis = axes[0, number]
        margin = profile["panels"]["equivalence_margin"]
        axis.axvspan(-margin, margin, color="#EAEAEA", zorder=0)
        axis.axvline(0, color=INK, linewidth=0.75)
        for period, offset, style_name in (("selection", -0.12, "selection"), ("test", 0.12, "confirmation")):
            style = profile["periods"][style_name]
            rows = intervals.loc[intervals["regime"].eq(regime) & intervals["period"].eq(period)].set_index("candidate")
            for position, candidate in enumerate(candidates):
                row = rows.loc[candidate]
                line_color = style["color"]
                face = line_color if row["classification"] != "inconclusive" else "white"
                axis.errorbar(row["difference"], position + offset, fmt=style["marker"], color=line_color,
                              mfc=face, mec=line_color, markersize=4, linewidth=1, capsize=2,
                              xerr=[[row["difference"] - row["lower"]], [row["upper"] - row["difference"]]])
        axis.set(yticks=range(len(candidates)), yticklabels=[MODELS[key] for key in candidates],
                 xlabel="RMSE difference vs damped persistence", xlim=limit, ylim=(len(candidates) - 0.55, -0.45))
        if number:
            axis.tick_params(labelleft=False)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        panel_title(axis, number, label)
    periods = [
        Line2D([], [], linestyle="-", marker=style["marker"], color=style["color"], label=name.title(), markersize=4)
        for name, style in profile["periods"].items()
    ]
    axes[0, 1].legend(handles=periods, loc="lower right", fontsize=7, ncols=1)

    axis = axes[1, 0]
    correlations = panels["correlations"]
    for position, regime in enumerate(REGIMES):
        values = correlations.loc[correlations["regime"].eq(regime), "correlation"].to_numpy()
        axis.scatter(position + np.linspace(-0.14, 0.14, len(values)), values, s=15,
                     marker=("o", "s")[position], color=("#696969", "#0072B2")[position], edgecolor=INK, linewidth=0.35)
    axis.set(xticks=[0, 1], xticklabels=list(REGIMES.values()), ylabel="Pearson correlation", xlim=(-0.36, 1.36))
    show_grid(axis)
    panel_title(axis, 2, "Base forecast errors")

    axis = axes[1, 1]
    weights = panels["weights"].pivot(index=["observed_fraction", "index", "scale", "lead"], columns="feature", values="weight")
    weights = weights.sort_index()
    left = np.zeros(len(weights))
    for model in BASE_MODELS:
        style = profile["base_models"][model]
        values = weights[model].to_numpy()
        axis.barh(range(len(weights)), values, left=left, height=0.72, label=MODELS[model],
                  color=style["color"], hatch=style["hatch"], edgecolor=INK, linewidth=0.3)
        left += values
    axis.set(yticks=range(len(weights)), yticklabels=[f"{index}-{scale}/{lead}" for _, index, scale, lead in weights.index],
             xlim=(0, 1), xlabel="Convex weight")
    axis.tick_params(labelsize=7)
    axis.invert_yaxis()
    axis.axhline(sum(weights.index.get_level_values("observed_fraction") == 0) - 0.5, color=INK, linewidth=0.65)
    panel_title(axis, 3, "Ensemble composition")
    fig.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def climate_figure(panels, profile, world):
    fig = plt.figure(figsize=figure_size(profile, 112))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    axis = fig.add_subplot(grid[0, :])
    leads = [1, 3, 6]
    x = np.arange(3)
    data = panels["permutation"]
    for number, group in enumerate(profile["panels"]["climate_permutation_groups"]):
        rows = data.loc[data["group"].eq(group)].pivot(index="lead", columns="stage", values="rmse_change").reindex(leads)
        position = x + (number - 1) * 0.24
        axis.bar(position, rows["validation"], width=0.22, hatch=("/", ".", "x")[number],
                 color=("#A7A7A7", "#E69F00", "#56B4E9")[number], edgecolor=INK, linewidth=0.38, label=DRIVERS[group])
        axis.scatter(position, rows["test"], marker="D", s=19, facecolor="white", edgecolor=INK, linewidth=0.8,
                     label="Test" if number == 0 else None, zorder=3)
    axis.set(xticks=x, xticklabels=leads, xlabel="Forecast lead (months)", ylabel="Change in RMSE")
    axis.axhline(0, color=INK, linewidth=0.65)
    axis.set_ylim(bottom=min(0, data["rmse_change"].min()) - 0.025)
    axis.legend(loc="upper right", ncols=2, fontsize=7)
    panel_title(axis, 0, "Grouped permutation")
    ablation = panels["ablation"]
    for number, group in enumerate(("all_climate", "enso"), 1):
        axis = fig.add_subplot(grid[1, number - 1])
        values = ablation.loc[ablation["ablation"].eq(group)].pivot(index="lead", columns="stage", values="rmse_change")
        plotted = leads if group == "all_climate" else [profile["panels"]["climate_atlas_lead"]]
        positions = np.arange(len(plotted))
        for item, (stage, name) in enumerate(PERIODS.items()):
            style = profile["periods"]["selection" if item == 0 else "confirmation"]
            axis.bar(positions + (item - 0.5) * 0.34, values.reindex(plotted)[stage], width=0.31,
                     color=style["color"], hatch=style["hatch"], edgecolor=INK, linewidth=0.38, label=name)
        axis.axhline(0, color=INK, linewidth=0.65)
        if len(plotted) == 1:
            axis.set_xlim(-0.75, 0.75)
        axis.set(xticks=positions, xticklabels=plotted, xlabel="Forecast lead (months)", ylabel="RMSE change after ablation")
        if number == 1:
            fig.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncols=2)
        panel_title(axis, number, "Climate block ablation" if number == 1 else "ENSO ablation")
    return fig


def atlas_figure(panels, profile, world):
    fig, axes = plt.subplots(2, 2, figsize=figure_size(profile, 121))
    fig.get_layout_engine().set(hspace=0.10)
    data = panels["atlas"].copy()
    roles = ("nominal_individual", "nominal_ensemble")
    order = data[["regime", "scale", "lead"]].drop_duplicates().sort_values(["regime", "scale", "lead"])
    column = [f"{row.scale}/{row.lead}" for row in order.itertuples()]
    data["configuration"] = data["scale"].astype(str) + "/" + data["lead"].astype(str)
    norm = signed_limits(data["skill_damped_persistence"])
    for number, (index, role) in enumerate(product(INDICES, roles)):
        axis = axes.flat[number]
        rows = data.loc[data["index"].eq(index) & data["role"].eq(role)]
        skill = rows.pivot(index="region", columns="configuration", values="skill_damped_persistence")
        skill = skill.reindex(index=profile["regions"], columns=column)
        detected = rows.pivot(index="region", columns="configuration", values="classification_400").reindex_like(skill)
        image = grid_image(axis, skill, profile, norm=norm, signed=True)
        mask = detected.notna() & detected.ne("inconclusive")
        row, col = np.nonzero(mask.to_numpy())
        faces = annotation_colors(image.cmap(norm(skill.to_numpy()[row, col]))[:, :3])
        axis.scatter(col + 0.25, row - 0.22, marker="o", s=16, facecolor="none", edgecolor=faces, linewidth=0.9)
        count = panels["support"].loc[panels["support"]["index"].eq(index)].set_index("region")["stations"]
        axis.set_yticks(range(len(skill)), [f"{region} ({int(count[region])})" for region in skill.index])
        axis.axvline(sum(order["regime"].eq("none")) - 0.5, linewidth=1.2, color=INK)
        axis.tick_params(axis="x", labelsize=7.3, pad=2)
        if number >= 2:
            axis.set_xlabel("Scale / lead (months)")
        panel_title(axis, number, f"{index} / {role.removeprefix('nominal_').title()}")
    fig.colorbar(image, ax=list(axes.flat), fraction=0.034, label="MSE skill score")
    fig.legend(handles=[
        Line2D([], [], linestyle="", marker="_", color=INK, label="Negative skill"),
        Line2D([], [], linestyle="", marker="o", markerfacecolor="none", color=INK, label="Adjusted detection"),
    ], loc="outside lower center", ncols=2)
    return fig


def spatial_figure(panels, profile, world):
    fig = plt.figure(figsize=figure_size(profile, 106))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.15, 0.9])
    norm = signed_limits(panels["skill"]["skill"])
    map_axes = []
    for number, (index, regime) in enumerate(product(INDICES, REGIMES)):
        axis = fig.add_subplot(grid[0, number])
        map_axes.append(axis)
        map_frame(axis, world, labels=number == 0)
        skills = panels["skill"].loc[panels["skill"]["index"].eq(index) & panels["skill"]["regime"].eq(regime)]
        points = panels["locations"].loc[panels["locations"]["index"].eq(index)].merge(skills[["region", "skill"]], on="region", validate="many_to_one")
        for negative, marker in ((True, "s"), (False, "o")):
            frame = points.loc[points["skill"].lt(0).eq(negative)]
            plot = axis.scatter(frame["longitude"], frame["latitude"], c=frame["skill"], cmap=profile["export"]["diverging"],
                                norm=norm, marker=marker, s=16, edgecolor=INK, linewidth=0.34)
        name = REGIMES[regime]
        panel_title(axis, number, f"{index}\n{name}")
        axis.tick_params(labelsize=6.8)
    fig.colorbar(plot, ax=map_axes, fraction=0.045, label="Regional MSE skill score",
                 ticks=norm.inverse(np.linspace(0, 1, 5)), format="%.2f")
    axis = fig.add_subplot(grid[1, :])
    frame = panels["confidence"]
    frame = frame.loc[frame["index"].eq("SPI") & frame["criterion"].eq("affinity_confidence")]
    groups = list(product(REGIMES, ("high", "medium", "low")))
    labels = []
    for number, (regime, group) in enumerate(groups):
        picked = frame.loc[frame["regime"].eq(regime) & frame["group"].eq(group)].set_index("role")
        labels.append(f"{group.title()}\n(n={int(picked['stations'].iloc[0])})")
        for offset, role in enumerate(profile["roles"]):
            style = profile["roles"][role]
            axis.scatter(number + (offset - 2) * 0.12, picked.at[role, "skill_damped_persistence"], marker=style["marker"],
                         color=style["color"], s=17, edgecolor=INK, linewidth=0.35, label=MODELS[role] if number == 0 else None)
    axis.axhline(0, color=INK, linewidth=0.65)
    axis.axvline(2.5, color="#A1A1A1", linewidth=0.8, linestyle="--")
    axis.set(xticks=range(len(groups)), xticklabels=labels, ylabel="Station MSE skill score",
             xlabel="Entirely future (left) and partly observed (right)")
    show_grid(axis)
    panel_title(axis, 4, "SPI assignment confidence")
    handles, names = axis.get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle="", marker="s", color=INK, markerfacecolor="none", markersize=4))
    names.append("Negative map skill")
    fig.legend(handles, names, loc="outside lower center", ncols=3)
    return fig


def episodes_figure(panels, profile, world):
    fig, axes = plt.subplots(2, 2, figsize=figure_size(profile, 111))
    episodes = panels["episodes"]
    for number, index in enumerate(INDICES):
        axis = axes[0, number]
        series = episodes.loc[episodes["index"].eq(index)].set_index(["regime", "level", "role"])
        groups = list(product(REGIMES, ("regional", "station")))
        for group_number, (regime, level) in enumerate(groups):
            for offset, role in enumerate(profile["roles"]):
                style = profile["roles"][role]
                axis.scatter(group_number + (offset - 2) * 0.12, series.at[(regime, level, role), "probability_of_detection"],
                             marker=style["marker"], color=style["color"], edgecolor=INK, linewidth=0.4,
                             s=18, label=MODELS[role] if group_number == 0 else None)
        axis.set(xticks=range(4), xticklabels=["Region", "Station", "Region", "Station"],
                 xlabel="Entirely future (left), partly observed (right)", ylim=(-0.03, 1.02), ylabel="Detection probability")
        axis.axvline(1.5, color="#888888", linewidth=0.65, linestyle="--")
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        show_grid(axis)
        panel_title(axis, number, f"{index} episodes")
    probability = panels["probability"]
    for number, (key, label) in enumerate((("crps", "Continuous ranked probability score"), ("width_95", "95% interval width")), 2):
        axis = axes[1, number - 2]
        for index, regime in product(INDICES, REGIMES):
            frame = probability.loc[probability["index"].eq(index) & probability["regime"].eq(regime)]
            marker = "o" if index == "SPI" else "s"
            axis.scatter(frame[key], frame["coverage_95"], marker=marker, s=17, linewidth=0.75,
                         edgecolor="#0072B2", facecolor="white" if regime == "none" else "#0072B2")
            ensemble = frame.loc[frame["role"].eq("nominal_ensemble")]
            axis.scatter(ensemble[key], ensemble["coverage_95"], marker=marker, s=42, linewidth=0.7,
                         facecolor="none", edgecolor=INK, zorder=3)
        axis.axhline(0.95, color=INK, linewidth=0.75, linestyle="--")
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        axis.set(xlabel=label, ylabel="Empirical 95% coverage")
        show_grid(axis)
        panel_title(axis, number, "Coverage and accuracy" if number == 2 else "Coverage and width")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    return fig


ARTICLE_FIGURES = {
    "fig01": network_figure, "fig02": overlap_figure, "fig03": decomposition_figure,
    "fig04": comparison_figure, "fig05": ensemble_figure, "fig06": climate_figure,
    "fig07": atlas_figure, "fig08": spatial_figure, "fig09": episodes_figure,
}
