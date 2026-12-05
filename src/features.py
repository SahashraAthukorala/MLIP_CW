"""
features.py - Feature engineering and the preprocessing part of the ML pipeline.

Covers coursework task 3 (feature engineering and transformation) and Q4.1:
    * FeatureBuilder        -> Q3.3 feature crossing: 5 derived features
                               (+ the Q1.5 temperature consistency fix, repeated for API inputs)
    * build_preprocessor()  -> Q3.1 missing-data imputation, Q3.2 encoding and scaling,
                               Q3.4 feature selection (only the listed columns are passed through)
    * build_pipeline()      -> Q4.1 the reproducible pipeline: features -> preprocessing -> model

Everything here is a scikit-learn transformer, so it is fitted on the TRAINING data
only and re-applied identically inside cross-validation, on the test set and in the
deployed API. This is what prevents data leakage (Week 4).

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

PEAK_HOURS = {7, 8, 9, 16, 17, 18, 19}   # UK commuter peaks


# CW Q3.3 · Feature crossing: new features justified by domain insight
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Adds domain-driven features. Stateless: it learns nothing in fit().

    New features (feature crossing):
      load_ratio     = on_train_bookings / (on_train_forecast + 1)
                       -> more people booked than forecast = unexpected crowding,
                          which lengthens boarding and dwell time.
      passenger_flow = on_train_bookings + off_train_bookings
                       -> total people moving through the doors at this stop.
      feels_gap      = temp - feels_like
                       -> wind-chill / humidity effect; harsh conditions slow
                          boarding and stress equipment.
      bad_weather    = 1 if rain or snow fell in the last hour or wind > 10 m/s
      is_peak        = 1 if the stop happens in a commuter peak hour
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # Consistency fix repeated here so raw API inputs get the same treatment
        if {"temp", "temp_min", "temp_max"}.issubset(X.columns):
            bad = (X["temp"] < X["temp_min"] - 0.01) | (X["temp"] > X["temp_max"] + 0.01)
            X.loc[bad, "temp"] = (X.loc[bad, "temp_min"] + X.loc[bad, "temp_max"]) / 2
        X["load_ratio"] = X["on_train_bookings"] / (X["on_train_forecast"] + 1)
        X["passenger_flow"] = X["on_train_bookings"] + X["off_train_bookings"]
        X["feels_gap"] = X["temp"] - X["feels_like"]
        X["bad_weather"] = (
            (X["rain_1h"] > 0) | (X["snow_1h"] > 0) | (X["wind_speed"] > 10)
        ).astype(int)
        X["is_peak"] = X["location_hour"].isin(PEAK_HOURS).astype(int)
        return X

    def get_feature_names_out(self, input_features=None):  # needed for sklearn set_output
        return np.asarray(list(input_features or []) +
                          ["load_ratio", "passenger_flow", "feels_gap", "bad_weather", "is_peak"])


# CW Q3.1 missing data · CW Q3.2 encoding & scaling · CW Q3.4 feature selection
def build_preprocessor() -> ColumnTransformer:
    """Imputation + scaling for numeric columns, imputation + one-hot for categoricals.

    * Numeric: median imputation (dwell_time is right-skewed, so the median is more
      robust than the mean) then StandardScaler (logistic regression needs features
      on a common scale; random forests are unaffected).
    * Categorical: most-frequent imputation (safety net for missing values arriving
      through the API) then OneHotEncoder. Categories seen fewer than 20 times
      (e.g. 'Tornado' appears once) are grouped into an 'infrequent' bucket, and
      unknown categories at prediction time are ignored instead of crashing.
    * remainder='drop' means every column not listed in config is removed - this is
      where the feature-selection decisions in config.DROP_COLUMNS take effect.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, config.NUMERIC_FEATURES),
         ("cat", categorical, config.CATEGORICAL_FEATURES)],
        remainder="drop",
        verbose_feature_names_out=True,
    )


# CW Q4.1 · Reproducible ML pipeline
def build_pipeline(model) -> Pipeline:
    """The full, reproducible pipeline: raw rows in -> probability out."""
    return Pipeline([
        ("features", FeatureBuilder()),
        ("preprocess", build_preprocessor()),
        ("model", model),
    ])
