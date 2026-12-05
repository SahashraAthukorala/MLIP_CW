"""
features_v3.py - Richer features and category handling for model v3 (notebook 03).

Builds on features.FeatureBuilder (v1/v2 features are unchanged) and adds:
    * interaction ("crossed") categories that combine two columns, e.g. station x hour,
      origin -> destination, route x station, station x weekday, station x month;
    * cyclical hour (sin / cos), weekend flag, missing-dwell-time flag.

Only the 26 raw inputs the API already accepts (config.MODEL_INPUT_COLUMNS) are used,
so a v3 model can be served by app/api.py without changing the request schema.

Two preprocessors:
    * build_native_preprocessor() - for HistGradientBoosting: categories are ordinal-coded
      and passed to the model as *native categorical* features (no one-hot); the crossed
      categories are target-encoded (sklearn's TargetEncoder cross-fits internally, so
      the encoding of a training row never uses that row's own label = no leakage);
      numeric columns pass through (the model handles missing values itself).
    * build_onehot_te_preprocessor() - for Random Forest: v1's imputation + one-hot
      encoding, plus the same target-encoded crosses.

Coursework questions in this file:
    Q3.3  Feature crossing ........ FeatureBuilderV3 (interaction categories, cyclical hour, flags)
    Q3.2  Encoding ................ target encoding (cross-fitted) and native categorical coding
    Q3.1  Missing data ............ dwell_missing flag; gradient boosting handles NaN natively
    Q4.1  Reproducible pipeline ... build_pipeline_v3()

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from src import config
from src.features import FeatureBuilder

RANDOM_STATE = config.RANDOM_STATE

# column pairs that are combined into one crossed category
CROSSES = {
    "x_location_hour": ("location", "location_hour"),
    "x_origin_dest": ("origin", "dest"),
    "x_route_location": ("train_route_id", "location"),
    "x_location_day": ("location", "day"),
    "x_location_month": ("location", "month"),
    "x_service_location": ("train_service", "location"),
}
CROSS_FEATURES = list(CROSSES)
EXTRA_NUMERIC = ["hour_sin", "hour_cos", "is_weekend", "dwell_missing"]
# native categoricals for gradient boosting: v1 categoricals (all have < 255 levels)
NATIVE_CATEGORICAL = list(config.CATEGORICAL_FEATURES)
NUMERIC_V3 = list(config.NUMERIC_FEATURES) + EXTRA_NUMERIC


# CW Q3.3 · Feature crossing (v3): interaction categories + extra features
class FeatureBuilderV3(FeatureBuilder):
    """v1 features (temperature fix + 5 crossed numeric features) plus the v3 additions.
    Stateless: learns nothing in fit()."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = super().transform(X)
        for name, (a, b) in CROSSES.items():
            X[name] = X[a].astype(str) + "|" + X[b].astype(str)
        hour = X["location_hour"].astype(float)
        X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        X["is_weekend"] = X["day"].isin(["Saturday", "Sunday"]).astype(int)
        X["dwell_missing"] = X["dwell_time"].isna().astype(int)
        return X


# CW Q3.2 · Encoding (v3): target encoding, cross-fitted so a row never sees its own label
def _target_encoder() -> TargetEncoder:
    return TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=RANDOM_STATE)


# CW Q3.1 / Q3.2 · Preprocessing for gradient boosting: native categories, NaN kept
def build_native_preprocessor(use_crosses: bool = True) -> ColumnTransformer:
    """Native-categorical layout for HistGradientBoosting.
    Output column order: [native categoricals][target-encoded crosses][numerics];
    the first len(NATIVE_CATEGORICAL) columns are the categorical ones."""
    parts = [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                    encoded_missing_value=np.nan), NATIVE_CATEGORICAL)]
    if use_crosses:
        parts.append(("te", _target_encoder(), CROSS_FEATURES))
    parts.append(("num", "passthrough", NUMERIC_V3 if use_crosses else list(config.NUMERIC_FEATURES)))
    return ColumnTransformer(parts, remainder="drop")


# CW Q3.1 / Q3.2 · Preprocessing for the Random Forest: imputation + one-hot + target encoding
def build_onehot_te_preprocessor() -> ColumnTransformer:
    """v1 preprocessing (median impute + scale, mode impute + one-hot) + target-encoded crosses."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                     min_frequency=20, sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUMERIC_V3), ("cat", categorical, config.CATEGORICAL_FEATURES),
                              ("te", _target_encoder(), CROSS_FEATURES)], remainder="drop")


# CW Q4.1 · Reproducible ML pipeline (v3)
def build_pipeline_v3(model, layout: str = "native", use_crosses: bool = True) -> Pipeline:
    """FeatureBuilderV3 -> preprocessor -> model.  layout: 'native' (HGB) or 'onehot' (RF)."""
    pre = build_native_preprocessor(use_crosses) if layout == "native" else build_onehot_te_preprocessor()
    return Pipeline([("features", FeatureBuilderV3()), ("preprocess", pre), ("model", model)])


def n_native_categorical() -> int:
    return len(NATIVE_CATEGORICAL)
