"""Fit the regional memory, climate and interaction specifications."""

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .baselines import training_calendar
from .predictions import CASE, CONFIG, validate_predictions
from .trees import tree_features


def _design(data, config):
    memory = ["target_lag_00", "target_lag_01", "target_lag_02", "one_month_lag_00"]
    seasonal = ["target_month_sin", "target_month_cos"]
    climate = [name for name in tree_features(config) if name.startswith("climate_")]
    oni = [name for name in climate if name.startswith("climate_oni_")]
    regions = sorted(data["region"].unique())
    codes = pd.Categorical(data["region"], categories=regions)
    dummies = pd.get_dummies(codes, prefix="region", drop_first=True)
    dummies.index = data.index
    interaction = {
        f"{name}_by_{feature}": dummies[name] * data[feature]
        for name in dummies for feature in oni
    }
    combined = pd.concat([data, dummies, pd.DataFrame(interaction, index=data.index)], axis=1)
    reference = [*memory, *seasonal, *dummies]
    return combined, {"R0": reference, "R1": [*reference, *climate], "R2": [*reference, *climate, *interaction]}


def fit_regional_ridge(data, parameters, config, variant):
    """Refit the three regional regressions on the confirmatory forecast blocks."""
    table, specifications = _design(data, config)
    preset = parameters.set_index([*CONFIG, "model"])["alpha"]
    calendar = training_calendar(config, "confirmatory")
    calendar = calendar.loc[~calendar["partition"].isin(["fold_1", "fold_2"])]
    seed = config["study"]["seed"]
    rows = []
    for key, cases in table.groupby(CONFIG, observed=True):
        _, scale, lead = key
        blocks = calendar.loc[calendar["scale"].eq(scale) & calendar["lead"].eq(lead)]
        for block in blocks.itertuples(index=False):
            train = cases.loc[cases["target_date"].le(block.last_training_target)]
            target = cases.loc[cases["partition"].eq(block.partition)]
            if train.empty or target.empty:
                raise ValueError(f"Missing cases for regional ridge in {key}, {block.partition}.")
            for model, fields in specifications.items():
                scaler = StandardScaler().fit(train[fields])
                fitted = Ridge(alpha=float(preset.loc[(*key, model)]), random_state=seed)
                fitted.fit(scaler.transform(train[fields]), train["target"])
                rows.append(target[CASE].assign(
                    variant=variant, protocol="confirmatory", model=model, observed=target["target"],
                    predicted=fitted.predict(scaler.transform(target[fields])),
                ))
    return validate_predictions(pd.concat(rows, ignore_index=True))
