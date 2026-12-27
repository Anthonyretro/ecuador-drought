# Input data

The repository does not include the input files. This guide says what each task needs, where to get it and where to place it. [input_manifest.json](input_manifest.json) records the path, layout and checksum of every file used in the study.

- **To redraw the figures and tables**, you only need the [maps](#maps).
- **To run the synthetic example**, you need nothing from this folder. Its data are in [examples/synthetic](../examples/synthetic/README.md).
- **To repeat the study**, you need the [station records](#station-records) and the [climate indices](#climate-indices).

## Maps

| File | Path in this folder | Source |
| --- | --- | --- |
| Country boundaries | `maps/natural_earth_admin0_10m.zip` | [Natural Earth](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/), Admin 0 countries at 1:10 million, version 5.1.1. [Direct download](https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip) |
| Terrain of Figure 2 | `maps/ecuador_continental_glo30_2024_1_250m.tif` | [Copernicus GLO-30](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30_2024_1), version 2024_1, exported at 250 m with [export_ecuador_relief_gee.js](../scripts/export_ecuador_relief_gee.js) |

The checksum of the boundaries was `ce1ac7036499a0edd641fbc093cd209a98f96a49d2eca8480aaacad35138a7f6` in the study and in the public file of December 2026. The script warns you if your copy of either map is different and draws the figures with it. [copernicus_relief.json](copernicus_relief.json) records the attribution and the terms of the terrain.

## Station records

The rainfall and temperature records belong to the Instituto Nacional de Meteorología e Hidrología (INAMHI), the national weather service of Ecuador. They must be requested from INAMHI at datos@inamhi.gob.ec. Ask for these records of the conventional stations of continental Ecuador, from 1985 to 2015:

- precipitation at the observation hours of 07:00, 13:00 and 19:00,
- air temperature at the same hours,
- daily maximum and minimum temperature,
- the code, name, latitude, longitude, elevation and type of each station.

The count of stations after 2015 (Table S13) also needs precipitation and the two temperature extremes from 2016 to 2022.

### Layout of the files

| File | Layout |
| --- | --- |
| `observations/precipitation.parquet` and `observations/temperature_instant.parquet` | One row per observation, one column per station code. The index stores the time of the observation in UTC |
| `observations/temperature_max.parquet` and `observations/temperature_min.parquet` | One row per day, one column per station code. The index stores the date |
| `observations/station_metadata.csv` | Columns `codigo`, `punto_obs`, `latitud`, `longitud`, `altitud` and `tipo_estacion` |

Precipitation is in millimeters, temperature in degrees Celsius and elevation in meters.

### Starting points

The workflow has three starting points. Notebook 00 checks the files of the one you set in `ECUADOR_DROUGHT_INPUT_ROUTE`. Notebook 01 takes the first or the second from `ECUADOR_DROUGHT_OBSERVATION_CHECKPOINT`, and the second is its default.

| Starting point | Files | First notebook |
| --- | --- | --- |
| `corrected_observations` | The original records, the climate indices and the review decisions | 01, with R |
| `corrected_curated_checkpoint` | The five reviewed monthly matrices and the station list | 01 |
| `corrected_indices`, the default of notebook 00 | The station indices, the regional membership and the climate indices | 02 |

The files of the last two starting points are calculated from the station records, so they are not included either. The synthetic example starts from the second one and shows its layout.

### What new records can and cannot reproduce

The notebooks stop when a file differs from the copy used in the study. New records from INAMHI have another format and can have other values. To run the workflow with them, prepare the files with the layout above and write a manifest for them, as [generate_data.py](../examples/synthetic/generate_data.py) does for the example. Expect numbers close to those of the article, not identical ones.

The table `corrected/curation_decisions.csv` holds 277 decisions about unusual monthly values, by station and month. It is not included because some of its reasons quote observed values. Without it, set `ECUADOR_DROUGHT_OBSERVATION_CHECKPOINT` to `observations`. Notebook 01 then homogenizes the series and calculates the indices without that review, in `outputs/calendar_audit/`.

### R packages

Only the starting point `corrected_observations` uses R. It needs R 4.5.0 with Arrow 24.0.0, missForest 1.6.1 and climatol 4.5-0. [renv.lock](../config/renv.lock) records these versions and their dependencies. Set `ECUADOR_DROUGHT_RSCRIPT` to the path of `Rscript` if it is not on the search path, set `ECUADOR_DROUGHT_R_LIB` to a folder for the packages, and restore them from the root of the repository:

```r
install.packages("renv", repos = "https://cloud.r-project.org")
lib <- Sys.getenv("ECUADOR_DROUGHT_R_LIB")
stopifnot(nzchar(lib))
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
renv::restore(lockfile = "config/renv.lock", library = lib, prompt = FALSE, retry = FALSE)
```

The [Arrow installation guide](https://arrow.apache.org/docs/r/articles/install.html) explains what to do if the package has to be compiled.

## Climate indices

`indices/climate_indices.parquet` has one row per month from January 1985 to December 2015, a column `fecha` with the first day of the month and the columns below. The files come from the US National Oceanic and Atmospheric Administration (NOAA) and were downloaded in 2026.

| Column | Index | Source file |
| --- | --- | --- |
| `oni` | Oceanic Niño Index | [oni.ascii.txt](https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt), assigned to the central month of each season |
| `nino12_ersstv5` | Niño 1+2 anomaly | [nina1.anom.data](https://psl.noaa.gov/data/correlation/nina1.anom.data) |
| `nino34_ersstv5` | Niño 3.4 anomaly | [nina34.anom.data](https://psl.noaa.gov/data/correlation/nina34.anom.data) |
| `soi` | Southern Oscillation Index | [soi.data](https://psl.noaa.gov/data/correlation/soi.data) |
| `mei_v2` | Multivariate ENSO Index, version 2 | [meiv2.data](https://psl.noaa.gov/data/correlation/meiv2.data) |
| `pdo` | Pacific Decadal Oscillation | [pdo.data](https://psl.noaa.gov/data/correlation/pdo.data) |
| `dmi` | Dipole Mode Index | [dmi.had.long.data](https://psl.noaa.gov/data/timeseries/month/data/dmi.had.long.data) |
| `tna` | Tropical Northern Atlantic Index | [tna.data](https://psl.noaa.gov/data/correlation/tna.data) |

NOAA revises these series, so a new download can differ from the copy of the study. The file of the Pacific Decadal Oscillation writes some values without a leading zero, for example .60 and .29 for January and February 2001. Read them as 0.60 and 0.29.

## Other names and earlier versions

If your files have other names, set `ECUADOR_DROUGHT_INPUT_MAP` to a JSON file that maps the identifiers of the manifest to paths inside the data folder.

An earlier version of the preparation shifted the monthly labels by one month. The manifest keeps its files under the starting points `indices`, `curated_checkpoint`, `historical_curation` and `daily_checkpoint`, and `ECUADOR_DROUGHT_STUDY_VERSION=historical` selects them. Notebook 90 can also compare the results with the forecasts of that version, which it calls the R7 archive. None of these files is needed for the article, and none is included.
