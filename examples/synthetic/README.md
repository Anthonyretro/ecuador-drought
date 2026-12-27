# Synthetic example

> **These data are synthetic. The stations do not exist, and the results have no scientific value and do not reproduce the article.**

The station records of the study are not included here. This example has the same layout, so the code can be run and read without them.

## Run it

Create the environment described in the [main guide](../../README.md) and run this command from the root of the repository. It takes about two minutes.

```sh
python scripts/run_synthetic_example.py
```

| Step | Notebook | Result |
| --- | --- | --- |
| Check the files | `notebooks/00_check_inputs.ipynb` | Layout and checksum of the six input files |
| Calculate the drought indices | `notebooks/01_prepare_observations.ipynb` | SPI and SPEI of each station |
| Group the stations | `notebooks/02_indices_and_regions.ipynb` | Three regions and their monthly series |
| Prepare the forecasts | `notebooks/03_forecast_inputs.ipynb` | Forecast cases and training limits |
| Forecast and compare | `examples/synthetic/short_forecast.ipynb` | Three references and a random forest of 100 trees |

The first four notebooks are those of the study, without changes. The last one uses fixed hyperparameters and eight combinations of index, scale and lead. It compares its scores with [expected_scores.csv](expected_scores.csv) and stops if they differ by more than 0.01. The terminal can show warnings from Jupyter, pandas and threadpoolctl. They do not affect the results.

## How the data were made

[generate_data.py](generate_data.py) draws every value from the distributions below with a fixed seed. It reads no observation.

| Element | Rule |
| --- | --- |
| Period | 372 months, from January 1985 to December 2015 |
| Stations | 18 with rainfall, 9 of them also with temperature, on a regular grid of invented coordinates in three invented zones |
| Expected rainfall | 80 to 120 mm per month by zone, with an annual cycle of 20 to 80 % of the mean |
| Dry months | Their probability is exp(−expected rainfall / 20 mm), so they concentrate in the dry season |
| Rainfall of the other months | Gamma distribution with shape 2 |
| Mean temperature | 26 °C at sea level, 5.5 °C less per kilometer of elevation, an annual cycle of ±0.8 °C and departures with a standard deviation of 0.5 °C |
| Maximum and minimum temperature | Mean plus and minus half of a daily range of 10 °C, with a standard deviation of 1 °C |
| Dependence in time | Correlation between consecutive months of 0.2 for rainfall and 0.6 for temperature |
| Dependence between stations | Part of the variation is common to all stations and part to each zone: 15 % and 40 % for rainfall, 40 % and 20 % for temperature |
| Climate indices | Eight simulated series with the column names of the study, independent of the rainfall |

The values are round numbers that describe a whole network. None was estimated from one station, and no real record was perturbed, resampled or reordered. The regional membership is calculated from these series with the functions of the study.

We compared the example with the monthly series of the study. The median of 15 statistics, such as the share of dry months, the annual cycle and the dependence between stations, falls within the central 90 % of the real stations. No synthetic series copies a real one: the largest correlation between monthly anomalies is 0.37, for any pair of series and any shift of up to 36 months.

## Files

| File | Content |
| --- | --- |
| `data/corrected/curated_*.parquet` | Monthly rainfall and temperature, one column per station |
| `data/corrected/station_regions.parquet` | Region of each station |
| `data/observations/station_metadata.csv` | Station codes and invented coordinates, with the column names of the original source |
| `data/indices/climate_indices.parquet` | Simulated climate indices |
| `data/input_manifest.json` | Layout and checksum of each file |
| `config/study.toml` | Settings of the study with three regions, the small network and another seed |
| `config/random_forest_parameters.csv` | Fixed hyperparameters of the random forest |

To check that the files come from the generator, run `python examples/synthetic/generate_data.py --check`. To use your own series, copy this folder, replace the files and write the manifest in the same way. The [data guide](../../data/README.md) describes the columns.

The synthetic data are released under the [CC BY 4.0 license](../../LICENSE-CC-BY-4.0.txt) and the scripts under the [BSD 3-Clause License](../../LICENSE).
