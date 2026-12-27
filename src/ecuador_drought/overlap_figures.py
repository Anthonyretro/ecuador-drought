"""Draw the evaluation framework, the skill budget and the analysis by observed fraction."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, PercentFormatter

from .article_data import MODELS, OBSERVED_FRACTION
from .article_figures import INK, show_grid
from .figure_style import figure_size, panel_title


MEMORY = "#17617C"
PALE = "#D8E7EE"
ADDED = "#B65224"
NEUTRAL = "#EDF0F2"
RULE = "#BCC7CC"


def _arrow(axis, start, end, y):
    axis.annotate("", (end, y), (start, y),
                  arrowprops={"arrowstyle": "-|>", "color": "#61747C", "lw": 0.8})


def _window(axis, scale, lead):
    """Show the months in a single target window and mark the issue boundary."""
    known = max(scale - lead, 0)
    for month in range(scale):
        observed = month < known
        axis.add_patch(Rectangle((month + 0.06, 0.42), 0.88, 0.26,
                                 facecolor=MEMORY if observed else NEUTRAL,
                                 edgecolor=MEMORY if observed else "#708088",
                                 hatch="" if observed else "///", lw=0.55))
    axis.axvline(known, ymin=0.35, ymax=0.75, color=INK, lw=0.85)
    axis.text(known / 2, 0.78, "Observed months",
              ha="center", fontsize=8, color=MEMORY)
    axis.text((scale + known) / 2, 0.78, "Future months",
              ha="center", fontsize=8)
    axis.text(known, 0.24, "Forecast issue", ha="center", fontsize=8)
    axis.set(xlim=(-0.12, scale + 0.12), ylim=(0, 1))
    axis.set_axis_off()


def framework_figure(panels, profile, _world):
    """Summarize the workflow, window geometry and the separation of skill."""
    fig = plt.figure(figsize=figure_size(profile, 117))
    grid = fig.add_gridspec(2, 3, height_ratios=[0.45, 1.25], width_ratios=[1.05, 1.18, 0.83])
    process = fig.add_subplot(grid[0, :])
    panel_title(process, 0, "Evaluation design")
    process.set_axis_off()
    steps = ["Monthly station\nobservations", "Regional drought\nindices", "Forecasts from\nissue-time inputs",
             "Paired comparison\non matched cases"]
    centers = np.linspace(0.125, 0.875, len(steps))
    for index, (center, label) in enumerate(zip(centers, steps, strict=True)):
        process.add_patch(Rectangle((center - 0.105, 0.23), 0.21, 0.62, transform=process.transAxes,
                                    facecolor=PALE if index == 3 else NEUTRAL, edgecolor="none"))
        process.text(center, 0.54, label, transform=process.transAxes, ha="center", va="center", fontsize=8.5)
        if index < len(steps) - 1:
            _arrow(process, center + 0.107, centers[index + 1] - 0.107, 0.54)

    axis = fig.add_subplot(grid[1, 0])
    panel_title(axis, 1, "Accumulation window")
    example = panels["window"].iloc[0]
    _window(axis, int(example.scale), int(example.lead))
    axis.text(0.5, 0.12, r"$\phi=\max(k-h,0)/k$", transform=axis.transAxes, ha="center", fontsize=9.5)
    axis.text(0.5, 0.93, r"$k$ months ending at $t+h$", transform=axis.transAxes, ha="center", fontsize=8)
    axis.text(0.5, 0.018, r"$k$ = index scale   $h$ = lead", transform=axis.transAxes, ha="center", fontsize=7.5)

    axis = fig.add_subplot(grid[1, 1])
    panel_title(axis, 2, "Benchmark ladder")
    axis.set_axis_off()
    levels = [
        ("Climatology", "Standardized mean"),
        ("Damped persistence", r"Index memory, $\rho_h$"),
        ("Seasonal memory", "Index history and season"),
        ("Memory + climate ridge", "Add climate predictors"),
        ("Candidate forecasts", "Compare with each reference"),
    ]
    axis.plot([0.06, 0.06], [0.10, 0.89], lw=1, color=RULE, transform=axis.transAxes)
    for pos, (label, detail) in zip(np.linspace(0.88, 0.11, len(levels)), levels, strict=True):
        face = MEMORY if label == "Damped persistence" else ADDED if label == "Candidate forecasts" else "#64767E"
        axis.scatter(0.06, pos, s=19, color=face, transform=axis.transAxes, zorder=3, clip_on=False)
        axis.text(0.13, pos + 0.028, label, fontsize=8.0, weight="bold", transform=axis.transAxes, va="center")
        axis.text(0.13, pos - 0.066, detail, fontsize=7, color="#405157", transform=axis.transAxes, va="center")

    axis = fig.add_subplot(grid[1, 2])
    panel_title(axis, 3, "Skill budget")
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    axis.text(0.04, 0.86, "Climatology reference", fontsize=7.5)
    axis.axvline(0.04, ymin=0.28, ymax=0.82, color=RULE, lw=0.8)
    axis.text(0.04, 0.69, "Damped persistence", fontsize=8)
    axis.barh(0.58, 0.52, left=0.04, height=0.115, color=MEMORY)
    axis.text(0.04, 0.41, "Candidate", fontsize=8)
    axis.barh(0.30, 0.52, left=0.04, height=0.115, color=PALE, edgecolor=MEMORY, lw=0.5)
    axis.barh(0.30, 0.28, left=0.56, height=0.115, color=ADDED, hatch="//", edgecolor="#7F381A", lw=0.5)
    axis.annotate("Change beyond\nmemory", (0.70, 0.24), (0.51, 0.045), fontsize=7.5, ha="center",
                  arrowprops={"arrowstyle": "-", "color": "#7F381A", "lw": 0.7})
    return fig


def skill_budget_figure(panels, profile, _world):
    """Plot the saved configuration-mean skill for the two window regimes."""
    data = panels["decomposition"]
    order = data.loc[data["regime"].eq("none"), "model"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=figure_size(profile, 75), sharex=True, sharey=True)
    for number, (axis, regime, title) in enumerate(zip(
        axes, ("none", "partial"), (r"Entirely future ($\phi=0$)", r"Partly observed ($\phi>0$)"), strict=True,
    )):
        rows = data.loc[data["regime"].eq(regime)].set_index("model").reindex(order)
        memory = rows.at["damped_persistence", "skill"]
        axis.axvline(0, color="#83898E", linewidth=0.6)
        axis.axvline(memory, color=MEMORY, linestyle=":", linewidth=1)
        for row, model in enumerate(order):
            skill = rows.at[model, "skill"]
            color = MEMORY if model == "damped_persistence" else ADDED if model == "stacking" else "#516067"
            marker = "D" if model == "damped_persistence" else "s" if model == "stacking" else "o"
            axis.hlines(row, min(0, skill), max(0, skill), color=RULE, lw=1.0)
            axis.scatter(skill, row, color=color, marker=marker, s=27 if marker != "o" else 16,
                         edgecolor=INK, linewidth=0.35, zorder=3)
        axis.set(yticks=range(len(order)), yticklabels=[MODELS[model] for model in order],
                 ylim=(len(order) - 0.5, -0.65), xlim=(-0.045, 0.735))
        axis.xaxis.set_major_locator(MultipleLocator(0.2))
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_xlabel("Mean MSE skill vs climatology")
        show_grid(axis, "x")
        panel_title(axis, number, title)
        if regime == "partial":
            share = rows.at["stacking", "memory_share"]
            axis.text(0.98, 0.98, f"{share:.1%} of stack skill\nmatched by damped persistence",
                      ha="right", va="top", fontsize=7.5, transform=axis.transAxes,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
    return fig


def observed_fraction_figure(panels, profile, _world):
    """Plot the ensemble contrasts and the memory curve against the observed fraction."""
    fig, (gain, memory) = plt.subplots(1, 2, figsize=figure_size(profile, 88))
    margin = profile["panels"]["equivalence_margin"]
    contrasts = panels["contrasts"]
    gain.axvspan(0, 0.5, facecolor="#F4F4F4", linewidth=0, zorder=0)
    gain.axhspan(-margin, margin, color="#E4E4E4", linewidth=0, zorder=0.5)
    handles = []
    for period, style_name, offset in (("selection", "selection", -0.012), ("test", "confirmation", 0.012)):
        style = profile["periods"][style_name]
        rows = contrasts.loc[contrasts["period"].eq(period)].sort_values("observed_fraction")
        x, y = rows["observed_fraction"] + offset, rows["rmse_difference"]
        gain.errorbar(x, y, yerr=[y - rows["ci95_low"], rows["ci95_high"] - y], fmt="none",
                      ecolor=style["color"], elinewidth=1.0, capsize=2)
        filled = rows["classification"].eq("superiority")
        for mask, face in ((filled, style["color"]), (~filled, "white")):
            gain.scatter(x[mask], y[mask], marker=style["marker"], s=26, facecolor=face,
                         edgecolor=style["color"], linewidth=1.05, zorder=4)
        handles.append(Line2D([], [], color=style["color"], marker=style["marker"], label=style_name.title()))
    gain.set_ylabel("RMSE difference vs damped persistence")
    gain.legend(handles=handles, loc="upper right", ncols=2, fontsize=7.2)
    panel_title(gain, 0, "Convex-weight ensemble")
    scales = {3: ("#00826D", "^"), 6: ("#A64A7B", "s"), 12: ("#5D4F88", "o")}
    for (index, scale), rows in panels["curve"].groupby(["index", "scale"], sort=True):
        rows = rows.sort_values("observed_fraction", kind="stable")
        color, marker = scales[scale]
        open_marker = index == "SPEI"
        memory.plot(rows["observed_fraction"], rows["skill_damped_persistence"], color=color, linewidth=0.8,
                    linestyle="--" if open_marker else "-")
        memory.scatter(rows["observed_fraction"], rows["skill_damped_persistence"], marker=marker, s=17,
                       facecolor="white" if open_marker else color, edgecolor=color, linewidth=0.8, zorder=3)
    x = np.linspace(0, 1, 101)
    memory.plot(x, x ** 2, color=INK, linestyle=":", label=r"$\phi^2$")
    scale_legend = [Line2D([], [], color=color, marker=marker, label=f"{scale} mo")
                    for scale, (color, marker) in scales.items()]
    type_legend = [Line2D([], [], color=INK, linestyle=line, marker="o", markerfacecolor=face, label=name)
                   for name, line, face in (("SPI", "-", INK), ("SPEI", "--", "white"))]
    phi_line, = memory.get_legend_handles_labels()[0]
    memory.legend(handles=[*scale_legend, *type_legend, phi_line], loc="upper left", ncols=2, fontsize=7.2)
    memory.set_ylabel("Damped persistence skill vs climatology")
    panel_title(memory, 1, "Index memory")
    for axis in (gain, memory):
        axis.axhline(0, color=INK, linewidth=0.65)
        axis.set(xlim=(-0.045, 1.018), xticks=[0, 0.25, 0.5, 0.75, 1], xlabel=OBSERVED_FRACTION)
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        show_grid(axis)
    return fig
