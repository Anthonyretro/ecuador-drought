"""Draw the graphical abstract from the published results, with every mark placed in millimetres."""

import re
from fractions import Fraction
from itertools import combinations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Circle, Polygon, Rectangle

# Canvas in millimetres, with a 5:2 ratio.
WIDTH, HEIGHT = 130.0, 52.0
MEMORY = "#17617C"        # observed months and damped persistence
ADDED = "#B65224"         # skill added by models, always drawn with hatching or a square mark
ADDED_EDGE = "#7F381A"
ADDED_PALE = "#F3DDD2"
FUTURE = "#EDF0F2"        # months that are not observed at issue time
FUTURE_EDGE = "#708088"
RULE = "#BCC7CC"
INK = "#202020"
MUTED = "#47575E"
# Liberation Sans and Arimo have the same metrics as Arial.
FONTS = ("Arial", "Liberation Sans", "Arimo")
MIN_FONT_PT = 6.0

SKILL_TICKS = (0, 25, 50, 75)
RMSE_TICKS = (0.5, 0.7, 0.9)
EXAMPLES = ((6, 3), (3, 3))       # index scale and lead of the two example windows


def resolve_font():
    """Use the first installed family of the preferred list."""
    for family in FONTS:
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        return family
    raise ValueError("The graphical abstract needs Arial, Liberation Sans or Arimo. A wider font does not fit the layout.")


def abstract_style():
    """Plot settings for the image. Variables are set in the italic form of the same family as the text.

    The context must stay active while the figure is drawn and again while it is saved,
    because Matplotlib parses the math text each time it renders.
    """
    family = resolve_font()
    return mpl.rc_context({
        "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold", "mathtext.bfit": f"{family}:italic:bold", "hatch.linewidth": 0.5,
        # Every mark is placed by hand. Saving would otherwise restore a layout engine from the shared profile.
        "figure.constrained_layout.use": False,
    })


def _math(text, bold=False):
    """Set the variables k, h and phi in math italics, with bold italics inside bold labels."""
    wrap = (lambda name: rf"$\mathbfit{{{name}}}$") if bold else (lambda name: f"${name}$")
    text = re.sub(r"\b([kh])\b", lambda match: wrap(match.group(1)), text)
    return text.replace("φ", wrap(r"\varphi"))


def _percent(value):
    return f"{value:.1f}%"


def abstract_panels(windows, decomposition, scores, ablation):
    """Select the results behind the image and list each number it will print."""
    examples = pd.DataFrame(EXAMPLES, columns=["scale", "lead"]).merge(
        windows, on=["scale", "lead"], how="left", validate="one_to_one")
    if examples["observed_fraction"].isna().any() or not np.allclose(examples["observed_fraction"], [0.5, 0.0]):
        raise ValueError("The example windows must have observed fractions of 1/2 and 0.")
    budget = decomposition.loc[decomposition["regime"].eq("partial") & decomposition["model"].isin(
        ["climatology", "damped_persistence", "stacking"]), ["regime", "model", "skill", "memory_share"]]
    rmse = scores.loc[scores["period"].eq("test") & scores["model"].isin(["damped_persistence", "E5"]),
                      ["regime", "model", "rmse"]]
    if len(budget) != 3 or len(rmse) != 4 or len(ablation) != 54 or ablation["reject"].any():
        raise ValueError("The results behind the graphical abstract do not have the expected coverage.")
    ablation = ablation[["model", "index", "scale", "lead", "rmse_change", "bh_q", "reject"]]

    skill = budget.set_index("model")
    cut = rmse.query("regime == 'partial'").set_index("model")["rmse"]
    values = {
        "memory_skill": 100 * skill.at["damped_persistence", "skill"],
        "stack_skill": 100 * skill.at["stacking", "skill"],
        "memory_share": 100 * skill.at["stacking", "memory_share"],
        "rmse_cut": 100 * (1 - cut["E5"] / cut["damped_persistence"]),
        "ablation_tests": len(ablation),
        "ablation_rejections": int(ablation["reject"].sum()),
    }
    rows = [(key, _percent(value) if key.endswith(("skill", "share", "cut")) else str(value), value, "result")
            for key, value in values.items()]
    for number, row in enumerate(examples.itertuples(index=False)):
        fraction = Fraction(float(row.observed_fraction)).limit_denominator(12)
        rows.append((f"example_{number}", f"k = {row.scale}, h = {row.lead}", float(row.scale), "design"))
        rows.append((f"example_{number}_fraction", f"φ = {fraction}", float(row.observed_fraction), "design"))
    rows += [(f"step_{step}", str(step), float(step), "label") for step in (1, 2, 3)]
    rows += [(f"tick_{tick}", str(tick), float(tick), "tick") for tick in SKILL_TICKS]
    rows += [(f"rmse_tick_{tick}", f"{tick:.1f}", tick, "tick") for tick in RMSE_TICKS]
    numbers = pd.DataFrame(rows, columns=["key", "text", "value", "kind"])
    return {"windows": examples, "budget": budget, "rmse": rmse, "ablation": ablation, "numbers": numbers}


def _measure(fig, texts):
    """Return each text box in millimetres, from its rendered extent."""
    renderer = fig.canvas.get_renderer()
    scale = 25.4 / fig.dpi
    boxes = []
    for text in texts:
        box = text.get_window_extent(renderer)
        boxes.append((box.x0 * scale, box.y0 * scale, box.x1 * scale, box.y1 * scale))
    return boxes


def _problems(fig, texts):
    """List text that leaves the canvas, falls below the smallest allowed size or collides with other text."""
    found = [f"Text below {MIN_FONT_PT} pt: {t.get_text()!r}" for t in texts if t.get_fontsize() < MIN_FONT_PT]
    boxes = _measure(fig, texts)
    for text, (x0, y0, x1, y1) in zip(texts, boxes, strict=True):
        if x0 < 0.8 or y0 < 0.6 or x1 > WIDTH - 0.8 or y1 > HEIGHT - 0.4:
            found.append(f"Text outside the canvas: {text.get_text()!r}")
    for (a, box_a), (b, box_b) in combinations(zip(texts, boxes, strict=True), 2):
        wide = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
        high = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
        if wide > 0.1 and high > 0.1:
            found.append(f"Overlapping labels: {a.get_text()!r} and {b.get_text()!r}")
    return found


def graphical_abstract_figure(panels, profile, _world):
    """Draw the three steps of the argument from left to right.

    Call this inside abstract_style() and keep that context active while saving the figure.
    """
    numbers = panels["numbers"].set_index("key")["text"]
    family = resolve_font()
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.set_axis_off()
    renderer = fig.canvas.get_renderer()
    texts = []

    def put(x, y, text, size=6.6, weight="normal", color=INK, ha="left", va="baseline"):
        item = ax.text(x, y, text, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, fontfamily=family)
        texts.append(item)
        return item

    def right_edge(item):
        """Right end of a placed text in millimetres, to chain the next text after it."""
        return item.get_window_extent(renderer).x1 * 25.4 / fig.dpi

    def line(xs, ys, width=0.5, color=INK):
        ax.plot(xs, ys, color=color, linewidth=width, solid_capstyle="butt")

    def month(x, y, w, h, observed):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=MEMORY if observed else FUTURE,
                               edgecolor=MEMORY if observed else FUTURE_EDGE, hatch="" if observed else "////",
                               linewidth=0.5))

    def chevron(x, y):
        ax.add_patch(Polygon([(x - 1.0, y - 2.4), (x + 1.0, y), (x - 1.0, y + 2.4)], closed=True,
                             facecolor="#8A999F", edgecolor="none"))

    def zone_title(x, digit, title):
        ax.add_patch(Circle((x + 1.9, 48.7), 1.9, facecolor=INK, edgecolor="none"))
        put(x + 1.9, 48.7, digit, 7.2, "bold", "white", "center", "center_baseline")
        put(x + 4.8, 47.7, title, 7.4, "bold")

    left1, left2, left3 = 2.0, 39.5, 86.0
    chevron(37.0, 25)
    chevron(83.3, 25)

    # Step 1. The observed fraction of an accumulated window.
    zone_title(left1, numbers["step_1"], "Observed fraction")
    put(left1, 44.4, "SPI and SPEI in Ecuador", 6.4, color=MUTED)
    pitch, origin = 4.9, left1 + 1.2
    issue = origin + 3 * pitch - 0.25
    for row, (top, observed) in enumerate(zip((35.6, 23.6), (3, 0))):
        put(origin, top + 6.2, _math(numbers[f"example_{row}"]), 6.6)
        put(origin + 6 * pitch - 0.5, top + 6.2, _math(numbers[f"example_{row}_fraction"], bold=True), 7.2,
            "bold", ha="right")
        for step in range(6):
            if row == 1 and step < 3:
                continue
            month(origin + step * pitch, top, pitch - 0.5, 4.8, step < observed)
    line([issue, issue], [22.0, 42.0], 0.7)
    put(issue, 18.8, "forecast issued", 6.4, ha="center")
    month(origin, 10.8, 3.0, 2.6, True)
    put(origin + 4.0, 11.2, "observed", 6.4)
    month(origin + 16.4, 10.8, 3.0, 2.6, False)
    put(origin + 20.4, 11.2, "future", 6.4)
    put(issue, 6.8, _math("φ = max(k − h, 0) / k"), 6.9, ha="center")
    put(issue, 3.4, _math("k: scale, h: lead (months)"), 6.3, color=MUTED, ha="center")

    # Step 2. Damped persistence reproduces most of the ensemble skill.
    zone_title(left2, numbers["step_2"], "Memory supplies most skill")
    put(left2, 44.4, _math("Partly observed windows (φ > 0)"), 6.4, color=MUTED)
    budget = panels["budget"].set_index("model")
    zero, unit = left2 + 1.0, 0.40
    memory = 100 * budget.at["damped_persistence", "skill"]
    for label, model, top, key in (("Damped persistence", "damped_persistence", 35.2, "memory_skill"),
                                   ("Stacked ensemble", "stacking", 25.6, "stack_skill")):
        put(zero, top + 5.6, label, 6.8)
        skill = 100 * budget.at[model, "skill"]
        ax.add_patch(Rectangle((zero, top), unit * min(skill, memory), 4.0, facecolor=MEMORY,
                               edgecolor=MEMORY, linewidth=0.5))
        if skill > memory:
            ax.add_patch(Rectangle((zero + unit * memory, top), unit * (skill - memory), 4.0,
                                   facecolor=ADDED_PALE, edgecolor=ADDED_EDGE, hatch="////", linewidth=0.5))
            put(zero + unit * (memory + skill) / 2, top + 5.6, "added", 6.4, color=ADDED_EDGE, ha="center")
        put(zero + unit * skill + 1.0, top + 0.8, numbers[key], 7.0, "bold")
    base = 22.4
    line([zero, zero + unit * SKILL_TICKS[-1]], [base, base])
    for tick in SKILL_TICKS:
        line([zero + unit * tick] * 2, [base, base - 0.8])
        put(zero + unit * tick, base - 3.4, numbers[f"tick_{tick}"], 6.4, ha="center")
    put(zero + unit * 37.5, base - 6.4, "MSE skill vs climatology (%)", 6.4, ha="center", color=MUTED)
    put(zero - 0.2, 6.6, numbers["memory_share"], 19, "bold", MEMORY)
    put(zero + 20.0, 12.0, "of ensemble skill", 6.6)
    put(zero + 20.0, 8.8, "reproduced by", 6.6)
    put(zero + 20.0, 5.6, "damped persistence", 6.6)

    # Step 3. Models and climate predictors add limited value beyond memory.
    zone_title(left3, numbers["step_3"], "Added value beyond memory")
    put(left3, 44.4, "Confirmation, convex-weight ensemble", 6.4, color=MUTED)
    rmse = panels["rmse"].set_index(["regime", "model"])["rmse"]
    axis_left, per_unit = left3 + 10.0, 62.0
    axis_right = axis_left + 0.5 * per_unit

    def position(value):
        return axis_left + (value - 0.45) * per_unit

    # Each pair sits on two rows, the ensemble above and damped persistence below, so the marks never cover each other.
    ax.add_patch(Rectangle((left3 + 0.2, 40.6), 1.7, 1.7, facecolor=ADDED, edgecolor=INK, linewidth=0.35))
    legend = put(left3 + 2.8, 41.0, "ensemble", 6.4)
    ax.add_patch(Circle((right_edge(legend) + 3.4, 41.45), 0.9, facecolor=MEMORY, edgecolor=INK, linewidth=0.35))
    put(right_edge(legend) + 5.0, 41.0, "damped persistence", 6.4)
    for regime, text_y, middle in (("partial", 36.2, 33.2), ("none", 27.2, 24.2)):
        memory_x, model_x = position(rmse[(regime, "damped_persistence")]), position(rmse[(regime, "E5")])
        upper, lower = middle + 1.15, middle - 1.15
        line([model_x, memory_x], [upper, lower], 0.8, "#8A999F")
        ax.add_patch(Rectangle((model_x - 0.85, upper - 0.85), 1.7, 1.7, facecolor=ADDED, edgecolor=INK,
                               linewidth=0.35, zorder=3))
        ax.add_patch(Circle((memory_x, lower), 0.9, facecolor=MEMORY, edgecolor=INK, linewidth=0.35, zorder=3))
        if regime == "partial":
            put(left3 + 0.2, middle - 0.8, _math("φ > 0", bold=True), 6.8, "bold")
            number = put(axis_left - 0.4, text_y, numbers["rmse_cut"], 12.5, "bold", ADDED_EDGE)
            put(right_edge(number) + 1.6, text_y, "lower RMSE", 6.6)
        else:
            put(left3 + 0.2, middle - 0.8, _math("φ = 0", bold=True), 6.8, "bold")
            put(axis_left - 0.4, text_y, "No confirmed gain", 7.0, "bold")
    base = 20.4
    line([axis_left - 0.4, axis_right + 0.4], [base, base])
    for tick in RMSE_TICKS:
        line([position(tick)] * 2, [base, base - 0.8])
        put(position(tick), base - 3.2, numbers[f"rmse_tick_{tick}"], 6.4, ha="center")
    put(left3 + 0.2, base - 3.2, "RMSE", 6.4, color=MUTED)
    put(left3 + 0.2, 13.6, "Climate predictors, validation", 6.8, "bold")
    for index in range(len(panels["ablation"])):
        row, column = divmod(index, 9)
        ax.add_patch(Rectangle((left3 + 0.2 + column * 1.7, 10.3 - row * 1.55), 1.3, 1.25, facecolor="white",
                               edgecolor=INK, linewidth=0.4))
    put(left3 + 17.4, 7.8, f"{numbers['ablation_rejections']} of {numbers['ablation_tests']}", 12.5, "bold")
    put(left3 + 17.4, 4.9, "ablation tests", 6.6)
    put(left3 + 17.4, 2.2, "show added skill", 6.6)

    fig.canvas.draw()
    problems = _problems(fig, texts)
    if problems:
        raise ValueError("Layout problems in the graphical abstract: " + "; ".join(problems))
    return fig
