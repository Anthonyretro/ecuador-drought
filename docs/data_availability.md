# Code and data availability

## Included in this repository

| Content | Folder | License |
| --- | --- | --- |
| Code, notebooks and settings | `src/`, `notebooks/`, `scripts/`, `config/` | [BSD 3-Clause](../LICENSE) |
| Published results: errors, skill scores, contrasts, counts, weights and station coordinates rounded to two decimals | `results/` | [CC BY 4.0](../LICENSE-CC-BY-4.0.txt) |
| Synthetic example | `examples/synthetic/` | CC BY 4.0 for the data, BSD 3-Clause for the scripts |
| Documentation | `docs/` and the README files | CC BY 4.0 |

With this content and two public maps, anyone can redraw the 26 figures and the graphical abstract and write Tables S1 to S13. The synthetic example runs the first steps of the workflow and a short forecast. It does not reproduce the numbers of the article.

## Not included

**Station records.** The rainfall and temperature records belong to the Instituto Nacional de Meteorología e Hidrología (INAMHI), the national weather service of Ecuador. The repository contains neither these records nor the series calculated from them: station indices, regional indices, forecast inputs and monthly forecasts. The records must be requested from INAMHI at datos@inamhi.gob.ec. The [data guide](../data/README.md#station-records) lists the records to request and the layout that the notebooks expect.

**Review decisions.** The table with the decisions about unusual monthly values is not included, because some of its reasons quote observed values.

**Climate indices.** They are public series of the US National Oceanic and Atmospheric Administration (NOAA). The [data guide](../data/README.md#climate-indices) links each file. NOAA revises these series, so a new download can differ from the copy used in the study.

**Maps.** The country boundaries come from Natural Earth and the terrain from the Copernicus elevation model. The [data guide](../data/README.md#maps) explains how to obtain both.

## Exact reproduction

The article can be reproduced exactly only with the same input files. [input_manifest.json](../data/input_manifest.json) records their checksums, so anyone who holds a file can tell whether it is the copy used in the study. With new records from INAMHI, the same notebooks repeat the method and the numbers can change.
