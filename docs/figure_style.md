# Figure style

Notebook 99 reads the style of every figure from [article_figure_profile.toml](../config/article_figure_profile.toml) and the list of figures, with file names, widths and captions, from [article_figures.csv](../config/article_figures.csv).

- **Size.** Figures are 190 or 140 mm wide. The graphical abstract measures 130 × 52 mm.
- **Formats.** Each figure is written as a vector PDF with embedded fonts and as a 300 dpi PNG. The graphical abstract is a vector PDF and a 600 dpi TIFF.
- **Color.** Regions, models and periods have a marker, line style or hatch as well as a color, so no panel depends on color alone. Signed scores use a diverging scale centered at zero. Panels that are compared share their limits.
- **Checks.** The notebook writes a grayscale copy of each figure and three simulations of color vision deficiency. The simulations use the full-severity matrices of [Machado et al. (2009)](https://doi.org/10.1109/TVCG.2009.113), as transcribed in [ColorSpacious](https://github.com/njsmith/colorspacious/blob/master/colorspacious/cvd.py).
- **Maps.** Country boundaries come from [Natural Earth](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/). The terrain of Figure 2 comes from the Copernicus elevation model, whose notice must accompany the figure. Notebook 99 writes that notice to `relief_notice.txt`.

Exact pixels depend on the versions of Matplotlib, FreeType and Pillow. `environment.yml` pins the versions used for the article.
