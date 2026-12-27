"""Shared print and accessibility settings for the article figures."""

import string
import tomllib

import matplotlib as mpl
import numpy as np


# Full-severity transforms from Machado, Oliveira and Fernandes (2009).
# The supplementary data are transcribed in the ColorSpacious reference implementation.
CVD_MATRICES = {
    "protanopia": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
    "deuteranopia": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
    "tritanopia": (
        (1.255528, -0.076749, -0.178779),
        (-0.078411, 0.930809, 0.147602),
        (0.004733, 0.691367, 0.303900),
    ),
}


def read_figure_profile(root):
    """Load the shared paper dimensions, typography and accessible encodings."""
    with (root / "config/article_figure_profile.toml").open("rb") as stream:
        return tomllib.load(stream)


def publication_style(profile):
    """Apply export and font settings within one plotting context."""
    options = profile["export"]
    return mpl.rc_context({
        "font.family": options["font_family"], "font.size": options["font_size"],
        "axes.labelsize": options["label_size"], "axes.titlesize": options["panel_size"],
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": options["background"], "axes.facecolor": options["background"],
        "figure.dpi": options["dpi"], "savefig.dpi": options["dpi"],
        "axes.linewidth": 0.65, "lines.linewidth": options["line_width"],
        "legend.frameon": False, "legend.fontsize": options["font_size"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.constrained_layout.use": True,
    })


def figure_size(profile, height_mm, *, wide=True):
    """Convert the selected publication dimensions from millimetres to inches."""
    width = "double_column_mm" if wide else "single_column_mm"
    return profile["export"][width] / 25.4, height_mm / 25.4


def panel_title(axis, index, label):
    """Use a consistent left-aligned panel letter and descriptive label."""
    axis.set_title(f"({string.ascii_lowercase[index]}) {label}", loc="left", fontweight="bold", pad=7)


def signed_limits(*matrices):
    """Use a common color midpoint at zero and retain outliers at either end."""
    values = np.concatenate([np.asarray(matrix, dtype=float).ravel() for matrix in matrices])
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("A signed color scale requires at least one finite score.")
    # Keep zero at the midpoint even when all available cells have the same sign.
    spread = max(np.abs(finite).max(), 1e-6)
    lower = min(finite.min(), -spread * 0.05)
    upper = max(finite.max(), spread * 0.05)
    return mpl.colors.TwoSlopeNorm(vmin=lower, vcenter=0.0, vmax=upper)


def grid_image(axis, matrix, profile, *, norm=None, signed=False, sign_marks=True):
    """Draw labelled cells with a second sign cue and a distinct missing state."""
    options = profile["export"]
    colors = mpl.colormaps[options["diverging"] if signed else options["sequential"]].copy()
    colors.set_bad(options["missing"])
    values = matrix.to_numpy(dtype=float)
    x = np.arange(len(matrix.columns) + 1) - 0.5
    y = np.arange(len(matrix.index) + 1) - 0.5
    image = axis.pcolormesh(x, y, values, cmap=colors, norm=norm, shading="flat")
    axis.set(xlim=(x[0], x[-1]), ylim=(y[-1], y[0]))
    axis.set_xticks(range(len(matrix.columns)), matrix.columns)
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    if signed and sign_marks:
        row, column = np.nonzero(np.isfinite(values) & (values < 0))
        # A contrasting minus distinguishes negative cells independently of hue.
        minus = annotation_colors(image.cmap(image.norm(values[row, column]))[..., :3])
        axis.scatter(column, row, marker="_", s=16, color=minus, linewidth=1.0)
    row, column = np.nonzero(~np.isfinite(values))
    axis.scatter(column, row, marker="x", s=11, color="#4B4B4B", linewidth=0.7)
    return image


def annotation_colors(colors):
    """Choose the higher-contrast ink for each cell background."""
    gray = simulate_srgb(colors, "grayscale")[..., 0]
    return np.where(gray < 0.46, "#FFFFFF", "#141414")


def simulate_srgb(colors, mode):
    """Transform encoded sRGB values into a grayscale or color-vision review view."""
    colors = np.asarray(colors, dtype=float)
    if colors.ndim == 0 or colors.shape[-1] != 3 or not np.isfinite(colors).all() or (colors < 0).any() or (colors > 1).any():
        raise ValueError("Supply encoded sRGB triples between zero and one.")
    if mode == "standard":
        return colors
    linear = np.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4)
    if mode == "grayscale":
        luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
        modified = np.repeat(luminance[..., None], 3, axis=-1)
    else:
        modified = (linear @ np.asarray(CVD_MATRICES[mode]).T).clip(0, 1)
    return np.where(modified <= 0.0031308, 12.92 * modified, 1.055 * modified ** (1 / 2.4) - 0.055)
