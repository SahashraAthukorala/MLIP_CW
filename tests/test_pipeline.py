"""
test_pipeline.py - Basic automated tests (coursework Q4.5 "Tests").

Run from the project root:   python -m pytest -v

    1. Input schema check          - the raw CSV has every expected column
    2. Schema check rejects bad data - a missing column raises a clear error
    3. Consistency fix works       - impossible temperatures are repaired
    4. Preprocessing assertion     - no NaNs after imputation, fixed width output
    5. Prediction shape            - n rows in -> n probabilities in [0, 1] out
    6. API test                    - /health and /predict respond correctly

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.data import clean_data, load_data, validate_schema  # noqa: E402
from src.features import FeatureBuilder, build_preprocessor  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return load_data()


@pytest.fixture(scope="module")
def sample(raw):
    return clean_data(raw).sample(500, random_state=config.RANDOM_STATE)


# CW Q4.5 · Input schema check
def test_input_schema(raw):
    assert list(raw.columns) == config.EXPECTED_COLUMNS
    assert raw[config.TARGET].dropna().isin([True, False]).all()
    assert raw.shape[0] > 0


# CW Q4.5 · Input schema check (bad data is rejected)
def test_schema_check_rejects_missing_column(raw):
    with pytest.raises(ValueError, match="location"):
        validate_schema(raw.drop(columns=["location"]))


# CW Q4.5 · Preprocessing assertion: the Q1.5 cleaning rule works
def test_temperature_consistency_fix(raw):
    cleaned = clean_data(raw)
    assert (cleaned["temp"] <= cleaned["temp_max"] + 0.01).all()
    assert (cleaned["temp"] >= cleaned["temp_min"] - 0.01).all()
    assert cleaned["temp"].max() < 45  # the 109 C sensor errors are gone


# CW Q4.5 · Preprocessing assertion: Q3.1 imputation and Q3.2 encoding
def test_preprocessing_has_no_nans_and_fixed_width(sample):
    X = sample.drop(columns=[config.TARGET])
    assert X["dwell_time"].isna().any(), "sample should contain missing dwell_time"
    feats = FeatureBuilder().transform(X)
    pre = build_preprocessor().fit(feats)
    out = pre.transform(feats)
    assert not np.isnan(out).any()
    # unseen category at prediction time must not crash or change the width
    odd = feats.head(3).copy()
    odd["location"] = "NEW_STATION"
    assert pre.transform(odd).shape[1] == out.shape[1]


# CW Q4.5 · Model predicts the correct shape
def test_model_predicts_correct_shape(sample):
    import joblib
    version = (config.MODELS_DIR / "LATEST").read_text().strip()
    model = joblib.load(config.MODELS_DIR / f"tnr_model_v{version}.joblib")
    X = sample[config.MODEL_INPUT_COLUMNS]
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert ((proba >= 0) & (proba <= 1)).all()


# CW Q4.5 / Q5.6 · The deployed API works and rejects invalid input
def test_api_health_and_predict(sample):
    from fastapi.testclient import TestClient
    from app.api import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    row = sample[config.MODEL_INPUT_COLUMNS].iloc[0].to_dict()
    row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
    r = client.post("/predict", json=row)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["incident_probability"] <= 1
    assert isinstance(body["is_incident"], bool)
    # invalid input (humidity > 100) is rejected by the schema
    bad = {**row, "humidity": 150}
    assert client.post("/predict", json=bad).status_code == 422
