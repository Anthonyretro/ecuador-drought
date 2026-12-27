# Forecast protocols

The study forecasts the Standardized Precipitation Index (SPI) and the Standardized Precipitation Evapotranspiration Index (SPEI) for eight regions of continental Ecuador. A configuration is one combination of index, scale (3, 6 or 12 months) and lead (1, 3 or 6 months). A case is one configuration in one region and one target month. All comparisons use the same cases for every model.

The article explains the reasons behind these choices. This page lists the rules that the notebooks apply.

## Calendar and target

- Each daily observation belongs to its local calendar month in Ecuador.
- The target month is the issue month plus the lead.
- The observed fraction of the target window is `max(scale - lead, 0) / scale`. A window is partly observed when the fraction is above zero and entirely future when it is zero. The result files call these two groups `partial` and `none`.
- Each station index is fitted by scale and calendar month, and the Bayesian information criterion chooses the distribution. The reference fit uses 1985 to 2015.
- The regional index is the mean of the stations of a region, standardized with the mean and the sample standard deviation of the months through December 2010.

The monthly series and the reference fit use the whole record, so the forecasts are retrospective.

## Global benchmark

- **Blocks.** Five validation blocks of three years cover 1996 to 2010, and the test period covers 2011 to 2015.
- **Training limit.** The last training target of a block is its first target month minus the scale, so no accumulated window is shared.
- **Models.** Climatology, persistence and damped persistence are the references. The five model families are SARIMA(X), random forest, LightGBM, CatBoost and a long short-term memory (LSTM) network. The files of `config/` record their orders and hyperparameters. The climate regressors of SARIMA(X) lag the target month by seven months.
- **Stacked ensemble.** One of six combination rules is chosen for each configuration from the mean validation error, with one block left out at a time. The chosen rule is fitted to the five blocks before the test period is forecast.
- **Scores.** Squared errors are pooled within each configuration, and the root mean squared errors (RMSE) of the configurations are averaged with equal weight. Skill is one minus the ratio of mean squared errors, calculated by configuration and then averaged.
- **Decomposition.** Damped persistence is also compared with a seasonal memory model and with a regional regression that adds climate indices. Six contrasts resample whole years for all regions together.

## Confirmatory comparison

- **Training limit.** The earlier of two dates: the limit of the global benchmark and the first issue month of the block.
- **Periods.** Candidates are selected with the targets from January 2005 to January 2010 and confirmed with 2011 to 2015. February to December 2010 is kept as a separate diagnostic period.
- **Candidates.** There are 20: the three references, the five models, three regional ridge regressions (`R0` to `R2`) and nine ensembles (`E1` to `E9`). [results/README.md](../results/README.md) defines these identifiers.
- **Learned weights.** Ensembles `E3`, `E4` and `E5` learn from earlier out-of-block forecasts whose target dates also meet the training limit.
- **Contrasts.** The 108 contrasts of the test period and the equivalence margin of 0.020 were fixed before the test results were examined. Target months are resampled in blocks of 12, 24 and 36 months, shared by all regions and candidates. The Holm procedure adjusts the p values within each family.
- **Seed of the LSTM.** The seed comes from the text `20260513:lstm_oof:<index>:<scale>:<lead>:<partition>`. The first eight hexadecimal digits of its SHA-256 are read as an integer, reduced modulo 1,000,000 and added to 20260513.

## Regional, station and episode evaluation

- One individual model and one ensemble were chosen for each group of windows before the test results were examined. They are compared with damped persistence in every region.
- The standardized forecast of a region is rescaled with the statistics of the training period and assigned to each of its stations. The comparison measures how well a region represents its stations.
- A drought episode is a run of months with an index at or below −1. Observed and forecast episodes are matched by their largest overlap. A second summary leaves out the episodes cut by the limits of the test period.
- The predictive distributions add the 61 errors of the selection period to each point forecast of the same region and configuration. Coverage and scores are calculated on the original scale of the index.
- The external coverage counts the stations with complete months in each window after 2015, under the rules of the study.

## Climate attribution

- The use of the predictors is measured in two ways: by exchanging dates of a group of predictors while keeping the calendar month, and with TreeSHAP values.
- The two predictor lags of the local effect curves are chosen in validation and reused in the test period.
- The value of the climate indices is measured by removing them and fitting the models again with the same hyperparameters. The 54 validation contrasts resample the five blocks and control the false discovery rate.

## Sensitivity to the index and the regions

- `restricted_fit` ends the fit of the index distributions in December 2010. LightGBM and the three references are fitted again with these series.
- `full_fit_unbounded` keeps the full fit and removes the limit on the lowest and highest probabilities. It shows the effect of that limit.
- The regionalization is repeated with data through 2010, and its labels are aligned before the assignments are compared.
