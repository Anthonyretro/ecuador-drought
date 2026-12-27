# Published results

These files hold the results behind every figure and table of the article. Notebook 99 reads them to draw the figures and to write the supplementary tables, so neither step needs the station records.

The files contain errors, skill scores, contrasts, counts, weights and station coordinates rounded to two decimals. They contain no observations, no index series and no forecasts for individual months. `manifest.json` records the checksum and the number of rows of each file. The license is [CC BY 4.0](../LICENSE-CC-BY-4.0.txt).

Models appear under short identifiers. E1 is the equal-weight mean of the five base models, E2 their median, E3 a ridge stack, E4 a ridge stack with the index history and E5 the convex-weight ensemble. E6 to E9 average LightGBM with SARIMA(X), the LSTM, damped persistence and CatBoost. R0 to R2 are the regional ridge models. `none` marks entirely future windows and `partial` marks partly observed windows.

## Panel tables of the figures

| File | Content | Used in | Notebook |
|---|---|---|---|
| `figure_data/fig01_stations.csv` | Stations of the regional networks, with region and rounded coordinates | Fig. 2 | 11 |
| `figure_data/fig01_support.csv` | Stations by index and region | Fig. 2 | 11 |
| `figure_data/fig01_calendar.csv` | Target-month limits of each period | Fig. 2 | 11 |
| `figure_data/fig02_windows.csv` | Observed fraction by scale and lead | Figs. 1 and 3 and the graphical abstract | 11 |
| `figure_data/fig02_scores.csv` | Global benchmark scores by observed fraction | Fig. 3 | 11 |
| `figure_data/fig04_scores.csv` | Canonical RMSE of the candidates in selection and confirmation | Fig. S4 and the graphical abstract | 11 |
| `figure_data/fig05_contrasts.csv` | Paired contrasts with damped persistence | Fig. 5 | 11 |
| `figure_data/fig05_correlations.csv` | Correlations between base model errors | Fig. 5 | 11 |
| `figure_data/fig05_weights.csv` | Convex weights of the ensembles | Fig. 5 | 11 |
| `figure_data/fig06_permutation.csv` | Change in RMSE after permuting groups of inputs | Fig. 7 | 11 |
| `figure_data/fig06_ablation.csv` | Change in RMSE after removing climate inputs | Fig. 7 | 11 |
| `figure_data/fig07_atlas.csv` | Regional scores and adjusted detections by configuration | Fig. 8 | 11 |
| `figure_data/fig07_support.csv` | Stations by index and region | Fig. 8 | 11 |
| `figure_data/fig08_locations.csv` | Stations of the regional networks, with region and rounded coordinates | Fig. S10 | 11 |
| `figure_data/fig08_skill.csv` | Regional ensemble skill relative to damped persistence | Fig. S10 | 11 |
| `figure_data/fig08_confidence.csv` | Station skill by assignment confidence | Fig. S10 | 11 |
| `figure_data/fig09_episodes.csv` | Episode counts and detection measures | Fig. 9 | 11 |
| `figure_data/fig09_probability.csv` | Scores and coverage of the empirical predictive distributions | Fig. 9 | 11 |
| `figure_data/figs01_regions.csv` | Station groups under the three partitions | Fig. S1 | 11 |
| `figure_data/figs02_projection.csv` | Principal components of the affinity descriptors | Fig. S2 | 11 |
| `figure_data/figs13_rmse.csv` | Mean regional RMSE by scale and lead | Fig. S3 | 11 |
| `figure_data/figs03_scores.csv` | Candidate skill in selection and confirmation | Fig. S5 | 11 |
| `figure_data/figs11_permutation.csv` | Change in regional RMSE after permuting climate inputs | Fig. S6 | 11 |
| `figure_data/figs12_effects.csv` | Accumulated local effects of four climate predictors | Fig. S7 | 11 |
| `figure_data/figs14_conditional.csv` | Regional ensemble skill by ENSO condition at issue time | Fig. S8 | 11 |
| `figure_data/figs10_pairs.csv` | Contrasts between pairs of regions | Fig. S9 | 11 |
| `figure_data/figs09_scores.csv` | Station skill of the regional forecasts | Fig. S11 | 11 |
| `figure_data/figs15_calibration.csv` | Regional coverage of the predictive intervals | Fig. S12 | 11 |
| `figure_data/figs04_sensitivity.csv` | Scores under the full and restricted index fits | Fig. S13 | 11 |
| `figure_data/figs05_stability.csv` | Agreement of the station assignments | Fig. S14 | 11 |
| `figure_data/figs08_contrasts.csv` | Adjusted detections by block length and family size | Fig. S15 | 11 |
| `figure_data/figs06_extremes.csv` | Observed and predicted cases at or below -2 | Fig. S16 | 11 |
| `figure_data/figs07_scores.csv` | Regional skill in selection and confirmation | Fig. S17 | 11 |

## Analyses behind the figures and tables

| File | Content | Used in | Notebook |
|---|---|---|---|
| `analysis/skill_decomposition.csv` | Mean configuration-level skill along the reference ladder | Fig. 4 and the graphical abstract | 04 |
| `analysis/ablation_inference.csv` | Validation tests of the climate ablations | Graphical abstract | 07 |
| `analysis/corrected_values.csv` | Thirteen control quantities of the study | Consistency check of notebook 99 | 90 |
| `analysis/test_contrasts.parquet` | Paired contrasts between candidates in the test period | Table S6 | 05 |
| `analysis/paired_contrasts.parquet` | Regional contrasts for three block lengths | Table S9 | 06 |

## Analysis by observed fraction

| File | Content | Used in | Notebook |
|---|---|---|---|
| `observed_fraction/rmse_by_fraction.csv` | RMSE and skill by observed fraction | Text | 09 |
| `observed_fraction/contrasts.csv` | Contrasts with damped persistence by observed fraction | Fig. 6 | 09 |
| `observed_fraction/memory_curve.csv` | Skill of damped persistence at leads of 1 to 12 months | Fig. 6 | 09 |
| `observed_fraction/drought_uses.csv` | Application contexts and the contrasts that support them | Table 3 | 09 |

## Regression on the observed months

| File | Content | Used in | Notebook |
|---|---|---|---|
| `observed_months/contrasts.csv` | Contrasts with the observed-months regression | Table S7 | 10 |
| `observed_months/by_fraction.csv` | Skill and contrasts by observed fraction | Table S8 | 10 |

## Quantities quoted in the text

| File | Content | Used in | Notebook |
|---|---|---|---|
| `numbers/descriptive_numbers.csv` | Descriptive quantities quoted in the text | Text | 98 |
| `numbers/observed_months_numbers.csv` | Quantities of the observed-months regression quoted in the text | Text | 10 |

## Tables computed or written with the study

| File | Content | Used in | Notebook |
|---|---|---|---|
| `tables/tab01.csv` | Station counts through screening and regional assignment | Table S1 | 11 |
| `tables/tabs04.csv` | Information used by each step of the workflow | Table S2 | 11 |
| `tables/tabs02.csv` | Internal diagnostics of the three partitions | Table S3 | 11 |
| `tables/tabs01.csv` | Weighting and aggregation of the errors | Table S4 | 11 |
| `tables/tabs03.csv` | Model fitting choices by protocol | Table S5 | 11 |
| `tables/tabs05.csv` | Regional ensemble skill relative to damped persistence | Table S9 | 11 |
| `tables/tabs07.csv` | Episode detection by region and station | Table S10 | 11 |
| `tables/tabs08.csv` | Scores and coverage of the empirical predictive distributions | Table S11 | 11 |
| `tables/tabs06.csv` | Adjusted regional detections by block length and family size | Table S12 | 11 |
| `tables/tabs09.csv` | Stations and regions with complete external windows | Table S13 | 11 |
