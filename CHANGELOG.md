# Changelog

## 1.0.0

First public version. The figures and supplementary tables of the article can now be reproduced without the station records.

### Added

- `results/`: the published results behind the figures, the tables and the numbers of the text, with checksums.
- `examples/synthetic/`: synthetic data, the script that generates them and a short forecast, run by `scripts/run_synthetic_example.py`.
- Notebook 09, skill by observed fraction. Notebook 10, comparison with a regression on the observed months. Notebook 11, check of the published results. Notebook 98, quantities quoted in the text.
- `scripts/regenerate_article.py`, which draws the figures and writes Tables S1 to S13 with one command.
- `scripts/export_ecuador_relief_gee.js`, which exports the terrain of Figure 2.
- Licenses: BSD 3-Clause for the code, CC BY 4.0 for the synthetic data, the results and the documentation.

### Changed

- The climate index file had the Pacific Decadal Oscillation of January and February 2001 as 60.00 and 29.00, because the values without a leading zero were misread. It now has 0.60 and 0.29, as in the NOAA file, and the study was run again with the corrected file.
- Notebook 99 reads `results/` and draws the 26 figures and the graphical abstract of the article.
- The availability statement and the data guide direct data requests to INAMHI. The authors do not distribute copies of the records.
- `environment.yml` pins Rasterio, Pillow, FreeType and fontTools, because they affect the figure files.
- The maps accept another copy of the country boundaries and warn that it is not the one used in the article.

### Removed

- The previous figure export (`article_export.py`, `config/figures.csv`, `config/article_tables.csv` and `config/figure_profile.toml`).

Notebooks 00 to 08 and 90 are the same as in version 0.1.0.

## 0.1.0

First version of the workflow: preparation of the observations, drought indices, regions, forecasts, evaluation, climate attribution and sensitivity analyses. It was not published.
