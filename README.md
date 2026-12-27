# Meteorological drought forecasting in continental Ecuador

This repository holds the code, the configuration and the published results of a study that forecasts two drought indices for eight regions of continental Ecuador: the Standardized Precipitation Index (SPI) and the Standardized Precipitation Evapotranspiration Index (SPEI). The forecasts cover accumulation scales of 3, 6 and 12 months at lead times of 1, 3 and 6 months. The study measures how much a forecast adds to the information that the index already holds when the forecast is issued.

The forecasts are retrospective. This is research code and not an operational warning system.

## What you can run

| Task | Data | Command | Time |
| --- | --- | --- | --- |
| [Redraw the figures and tables](#redraw-the-figures-and-tables) | Published results, included in this repository, and two public maps | `python scripts/regenerate_article.py` | 2 minutes |
| [Run the synthetic example](#run-the-synthetic-example) | Included in this repository | `python scripts/run_synthetic_example.py` | 2 minutes |
| [Repeat the study](#repeat-the-study) | Station records from the national weather service of Ecuador and public climate indices | Notebooks 00 to 11 | About 14 hours of computing, 10 of them in notebook 07 |

The repository contains no station observations and no series calculated from them. [Code and data availability](docs/data_availability.md) explains how to request them.

The times were measured on a laptop with an eight-core processor (Intel Core i7-11800H) and 16 GB of memory. No graphics card is needed.

## Set up

Install [Miniforge](https://conda-forge.org/download/) or another distribution of conda, open a terminal in the folder of this repository and create the environment. It is enough for the first two tasks.

```sh
conda env create --file environment.yml
conda activate ecuador-drought
```

The environment takes about 2.6 GB of disk space. Jupyter and other libraries can print warnings in the terminal while the scripts run. They do not affect the results.

## Redraw the figures and tables

The folder [results](results/README.md) holds the numbers behind every figure and table of the article. The maps also need two public files, which are not included.

1. Create the folder `data/maps`.
2. **Country boundaries, required.** Download [ne_10m_admin_0_countries.zip](https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip) (Natural Earth, version 5.1.1, 5 MB). Save it, without extracting it, as `data/maps/natural_earth_admin0_10m.zip`.
3. **Terrain of Figure 2, optional.** Run [export_ecuador_relief_gee.js](scripts/export_ecuador_relief_gee.js) in the [Google Earth Engine code editor](https://code.earthengine.google.com/), which requires a registered account. Save the exported file as `data/maps/ecuador_continental_glo30_2024_1_250m.tif` (46 MB). Without this file, Figure 2 is drawn without terrain in the folder `previews/` and the other figures are complete.

Then run one command:

```sh
python scripts/regenerate_article.py
```

The script writes to `outputs/article/`:

- `figures/` and `graphical_abstract/`, the 26 figures as PDF and 300 dpi PNG, and the graphical abstract as PDF and 600 dpi TIFF.
- `tables/`, the supplementary tables S1 to S13 as CSV files, with a formatted version in `supplementary_tables.md`.
- `figure_data/`, the numbers of each panel, and `captions.md`, the captions.
- `manifest.json`, the checksum of every file and the results it comes from.

In this environment on Windows, the figures and tables are identical to those of the article. Other systems were not tested and can draw the text slightly differently.

Table S14 of the article is a literature review and does not come from this code. The graphical abstract is set in Arial. Without that font it uses Liberation Sans or Arimo, and its appearance changes slightly.

## Run the synthetic example

> **The data of this example are synthetic. The stations do not exist, and the results have no scientific value and do not reproduce the article.**

The [synthetic example](examples/synthetic/README.md) runs the workflow without the station records. It covers the drought indices, the regions, the forecast inputs, three reference forecasts and a small random forest.

```sh
python scripts/run_synthetic_example.py
```

The script runs notebooks 00 to 03 without changes and then a short forecast. It prints the scores and compares them with the recorded ones. The results are written to `examples/synthetic/outputs/corrected/`.

## Repeat the study

This task needs the station records. The [data guide](data/README.md) lists the files, their layout and where to place them. The notebooks stop when a file differs from the copy used in the study, and the guide explains how to run them with other files.

The model environment fixes the versions of the libraries that fitted the forecasts. Install the package and register a kernel in each environment to open the notebooks in Jupyter.

```sh
conda activate ecuador-drought
python -m pip install --no-deps -e .
python -m ipykernel install --user --name ecuador-drought --display-name "Ecuador drought comparison"

conda env create --file environment-models.yml
conda activate ecuador-drought-models
python -m pip install --no-deps -e .
python -m ipykernel install --user --name ecuador-drought-models --display-name "Ecuador drought models"
```

Run the notebooks in this order.

| Notebook | Environment | Purpose |
| --- | --- | --- |
| [00 Check inputs](notebooks/00_check_inputs.ipynb) | Comparison | Check the files, their layout and their version |
| [01 Prepare observations](notebooks/01_prepare_observations.ipynb) | Comparison | Calculate the station indices from the monthly series or from the original records |
| [02 Indices and regions](notebooks/02_indices_and_regions.ipynb) | Comparison | Average the station indices of each region and, optionally, repeat the regionalization |
| [03 Forecast inputs](notebooks/03_forecast_inputs.ipynb) | Comparison | Build the forecast cases and the training limits |
| [04 Global benchmark](notebooks/04_global_benchmark.ipynb) | Models, then comparison | Fit five model families and compare them with the three references |
| [05 Confirmatory comparison](notebooks/05_confirmatory_comparison.ipynb) | Models, then comparison | Select candidates chronologically and compare them in the test period |
| [06 Regional evaluation](notebooks/06_regional_evaluation.ipynb) | Comparison | Evaluate regions, stations, drought episodes and probabilities |
| [07 Climate attribution](notebooks/07_climate_attribution.ipynb) | Models | Measure the use and the value of the climate indices |
| [08 Index sensitivity](notebooks/08_index_sensitivity.ipynb) | Models | Compare fitting periods and regional assignments |
| [90 Verify reproduction](notebooks/90_verify_reproduction.ipynb) | Comparison | Compare the main numbers with those of the study |
| [09 Observed fraction](notebooks/09_observed_fraction_analysis.ipynb) | Comparison | Relate skill to the part of the target window that is already observed |
| [10 Observed months](notebooks/10_observed_months_reference.ipynb) | Comparison | Compare the forecasts with a regression on the observed months |
| [98 Article numbers](notebooks/98_article_numbers.ipynb) | Comparison | Calculate the descriptive quantities quoted in the text |
| [11 Published results](notebooks/11_published_results.ipynb) | Comparison | Rebuild the tables of `results/` and compare them |
| [99 Figures and tables](notebooks/99_article_figures_tables.ipynb) | Comparison | Draw the figures and write the supplementary tables |

### Settings

Set these variables in the terminal that starts Jupyter. In PowerShell, use `$env:NAME = 'value'`. In Linux and macOS, use `export NAME=value`.

| Variable | Use |
| --- | --- |
| `ECUADOR_DROUGHT_DATA_DIR` | Folder of the input files. The default is `data` |
| `ECUADOR_DROUGHT_OUTPUT_DIR` | Folder of the outputs. The default is `outputs`, with the study files in `outputs/corrected` |
| `ECUADOR_DROUGHT_BENCHMARK_STEP` | `fit` or `compare`, for notebooks 04 and 05. Run `fit` in the model environment and then `compare` in the comparison environment |
| `ECUADOR_DROUGHT_INDEX_SOURCE` | `recomputed` makes notebook 02 use the station indices of notebook 01 |
| `ECUADOR_DROUGHT_REGION_SOURCE` | `recomputed` makes notebook 02 repeat the regionalization |
| `ECUADOR_DROUGHT_INDEX_VARIANT` | `reference`, `restricted_fit` or `full_fit_unbounded`, for notebook 01. Notebook 08 needs the three |
| `ECUADOR_DROUGHT_ATTRIBUTION_STAGE` | `validation` or `test`, for notebook 07. Complete the validation first |
| `ECUADOR_DROUGHT_ATTRIBUTION_SECTION` | `use`, `effects` or `ablation`, for notebook 07. Run them in this order |
| `ECUADOR_DROUGHT_ATTRIBUTION_WORKERS` | Number of parallel processes of notebook 07, up to eight |

To run a notebook without opening Jupyter, use a command like this one and change the kernel to `ecuador-drought-models` where the table says so.

```sh
python -m nbconvert --execute --to notebook notebooks/00_check_inputs.ipynb --ExecutePreprocessor.kernel_name=ecuador-drought --ExecutePreprocessor.timeout=-1 --output-dir outputs/executions
```

The model fits are saved as they finish. Run the notebook again with the same settings to continue after an interruption. The reference numbers come from Windows with eight threads for SARIMA(X) and two for the other models. Another operating system or numerical library can change the fitted forecasts slightly, and notebook 90 reports the differences.

The block `[published]` of `config/study.toml` keeps the values of an earlier version of the study. Only the historical check of notebook 90 uses it, with forecast archives that are not included. The values of the article are in `results/`.

[Forecast protocols](docs/forecast_protocols.md) describes the training limits, the scores and the comparisons.

## Contents

| Folder | Content |
| --- | --- |
| `config/` | Study settings, model hyperparameters, figure list and table wording |
| `data/` | List of inputs with checksums. The input files are placed here and are not included |
| `docs/` | Availability, forecast protocols and figure style |
| `examples/synthetic/` | Synthetic example and the script that generates its data |
| `notebooks/` | The workflow, from the station records to the figures |
| `results/` | Published results behind the figures, the tables and the numbers of the text |
| `scripts/` | Commands to redraw the figures, run the example and export the terrain |
| `src/` | Python package `ecuador_drought`, used by the notebooks |

## License and citation

The code is released under the [BSD 3-Clause License](LICENSE). It covers `src/`, `scripts/`, `notebooks/`, `config/` and the scripts and notebook of the example. The synthetic data, the published results and the documentation are released under the [Creative Commons Attribution 4.0 International License](LICENSE-CC-BY-4.0.txt). The station records, the climate indices and the maps belong to their providers and are not included.

Cite the version you used. Version 1.0.0 is archived in Zenodo as [10.5281/zenodo.25677041](https://doi.org/10.5281/zenodo.25677041), and [CITATION.cff](CITATION.cff) holds the complete reference. [CHANGELOG.md](CHANGELOG.md) lists the changes between versions.
