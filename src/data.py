"""
data.py - Data ingestion, overview, quality analysis, cleaning and splitting.

Covers coursework section 1 (problem formulation, data ingestion and preparation):
    * load_data()         -> reproducible ingestion from data/raw
    * validate_schema()   -> input schema check (also used by the tests and the API)
    * data_overview()     -> dimensions + feature data types
    * quality_report()    -> % missing per feature, duplicates, inconsistencies
    * clean_data()        -> consistency fix for impossible temperatures + text tidy-up
    * split_data()        -> stratified 80/20 train/test split

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def load_data(path: Path | str = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw TNR CSV and check that it has the expected columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found at {path}. Put TNR_Data.csv in data/raw/."
        )
    df = pd.read_csv(path)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame, required: list[str] | None = None) -> None:
    """Raise a clear error if any required column is missing (input schema check)."""
    required = required or config.EXPECTED_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")


def file_md5(path: Path | str = config.RAW_DATA_PATH) -> str:
    """MD5 hash of the data file - stored with the model so we know which data trained it."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Overview & quality
# ---------------------------------------------------------------------------
def data_overview(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: data type, non-null count, number of unique values, example."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_null": df.notna().sum(),
        "n_unique": df.nunique(),
        "example": df.iloc[0],
    })


def quality_report(df: pd.DataFrame) -> dict:
    """Quantify data quality problems.

    Returns a dict with:
      missing_pct      - % of missing values per column (only columns with any missing)
      n_duplicates     - fully duplicated rows (ignoring the row-index column)
      temp_inconsistent- rows where temp lies outside [temp_min, temp_max]
      bookings_gt_forecast - rows where bookings exceed the forecast (plausible, kept)
      constant_columns - columns with a single value
    """
    content_cols = [c for c in df.columns if c != "Unnamed: 0"]
    temp_bad = (df["temp"] < df["temp_min"] - 0.01) | (df["temp"] > df["temp_max"] + 0.01)
    return {
        "missing_pct": (df.isna().mean() * 100).round(2).loc[lambda s: s > 0].to_dict(),
        "n_duplicates": int(df.duplicated(subset=content_cols).sum()),
        "temp_inconsistent": int(temp_bad.sum()),
        "temp_inconsistent_max": float(df.loc[temp_bad, "temp"].max()) if temp_bad.any() else None,
        "bookings_gt_forecast": int((df["on_train_bookings"] > df["on_train_forecast"]).sum()),
        "constant_columns": [c for c in df.columns if df[c].nunique(dropna=False) <= 1],
    }


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def fix_temperature(df: pd.DataFrame) -> pd.DataFrame:
    """Consistency fix: the hourly temperature must lie between that hour's min and max.

    974 rows break this rule (e.g. temp = 109 C while temp_max = 23 C), which is a
    sensor/recording error. We replace those values with the mid-point of the
    recorded min and max, which is the best estimate available for that hour.
    """
    df = df.copy()
    bad = (df["temp"] < df["temp_min"] - 0.01) | (df["temp"] > df["temp_max"] + 0.01)
    df.loc[bad, "temp"] = (df.loc[bad, "temp_min"] + df.loc[bad, "temp_max"]) / 2
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning steps that do NOT learn from the data (safe before the split)."""
    df = fix_temperature(df)
    # Tidy text: strip stray spaces so 'KGX ' and 'KGX' cannot become two categories
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    # Remove exact duplicate events (none in the current file, kept as a safeguard)
    content_cols = [c for c in df.columns if c != "Unnamed: 0"]
    df = df.drop_duplicates(subset=content_cols).reset_index(drop=True)
    # Target as 0/1 integers - what scikit-learn metrics expect
    df[config.TARGET] = df[config.TARGET].astype(int)
    return df


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame):
    """Stratified 80/20 split so train and test keep the same 14.6% incident rate."""
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
