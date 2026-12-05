"""
data.py - Data ingestion, overview, quality analysis, cleaning and splitting.

Covers coursework task 1 (problem formulation, data ingestion and preparation):
    * Q1.2 load_data()         -> reproducible ingestion from data/raw
    * Q1.2 validate_schema()   -> input schema check (also used by the Q4.5 tests and the API)
    * Q1.3 data_overview()     -> dimensions + feature data types
    * Q1.4 quality_report()    -> % missing per feature, duplicates, inconsistencies
    * Q1.5 clean_data()        -> consistency fix for impossible temperatures + text tidy-up
    *      split_data()        -> stratified 80/20 train/test split (made before anything is fitted)
    * Q4.1 save_processed()    -> write the split to data/processed (hand-over to notebook 02)
    * Q4.1 load_processed()    -> read it back, checking it came from the current raw file

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


# ---------------------------------------------------------------------------
# CW Q1.2 · Data ingestion (+ input schema check, also used by the Q4.5 tests)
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
# CW Q1.3 · Data overview
# ---------------------------------------------------------------------------
def data_overview(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: data type, non-null count, number of unique values, example."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_null": df.notna().sum(),
        "n_unique": df.nunique(),
        "example": df.iloc[0],
    })


# ---------------------------------------------------------------------------
# CW Q1.4 · Data quality analysis: % missing, duplicates, inconsistencies
# ---------------------------------------------------------------------------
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
# CW Q1.5 · Data cleaning: consistency fix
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
# Stratified train/test split (made once, before anything is fitted: no leakage)
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame):
    """Stratified 80/20 split so train and test keep the same 14.6% incident rate."""
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )


# ---------------------------------------------------------------------------
# CW Q4.1 · Reproducible hand-over between notebooks: the prepared, split data
# ---------------------------------------------------------------------------
TRAIN_FILE = config.PROCESSED_DIR / "train.parquet"
TEST_FILE = config.PROCESSED_DIR / "test.parquet"
MANIFEST_FILE = config.PROCESSED_DIR / "manifest.json"


def save_processed(X_train, X_test, y_train, y_test) -> dict:
    """Save the cleaned train/test split (parquet keeps dtypes, NaNs and row order exactly)
    plus a manifest recording where it came from, so later steps can verify it."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{config.TARGET: y_train}).to_parquet(TRAIN_FILE)
    X_test.assign(**{config.TARGET: y_test}).to_parquet(TEST_FILE)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_file": config.RAW_DATA_PATH.relative_to(config.ROOT_DIR).as_posix(),
        "raw_md5": file_md5(),
        "cleaning": ["temperature consistency fix (mid-point of temp_min/temp_max)",
                     "strip spaces from text", "drop exact duplicates", "target -> 0/1"],
        "split": {"method": "stratified train_test_split", "test_size": config.TEST_SIZE,
                  "random_state": config.RANDOM_STATE},
        "rows": {"train": len(X_train), "test": len(X_test)},
        "incident_rate": {"train": float(y_train.mean()), "test": float(y_test.mean())},
        "columns": list(X_train.columns),
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_processed(check_raw: bool = True):
    """Return X_train, X_test, y_train, y_test as saved by notebook 01.
    Raises if the raw CSV has changed since (re-run notebook 01 in that case)."""
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError("No prepared data found - run notebooks/01_data_preparation.ipynb first.")
    manifest = json.loads(MANIFEST_FILE.read_text())
    if check_raw and manifest["raw_md5"] != file_md5():
        raise ValueError("data/raw has changed since the split was saved - re-run notebook 01.")
    train, test = pd.read_parquet(TRAIN_FILE), pd.read_parquet(TEST_FILE)
    return (train.drop(columns=[config.TARGET]), test.drop(columns=[config.TARGET]),
            train[config.TARGET], test[config.TARGET])
