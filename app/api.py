"""
api.py - FastAPI service that serves the chosen model (deployment, Week 8).

Start it from the project root:
    uvicorn app.api:app --reload --port 8000
Then open http://127.0.0.1:8000/docs for the interactive Swagger page.

Endpoints
    GET  /health         -> service status + model version/threshold
    POST /predict        -> one train-stop event  -> incident probability + decision
    POST /predict_batch  -> list of events

Every prediction is appended to logs/predictions.csv; src/monitor.py reads that file
to check for drift (monitoring).

Coursework questions: Q5.6 deployment as an API (this file); every request is logged
for Q5.7 monitoring; input validation repeats the Q1.2 schema check.

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # so "src" is importable when run from anywhere
from src import config                  # noqa: E402
from src.features import FeatureBuilder  # noqa: E402,F401  (needed to unpickle the model)


# ---------------------------------------------------------------------------
# CW Q5.6 · Request schema - pydantic validates types and ranges before the model runs
# ---------------------------------------------------------------------------
class TrainEvent(BaseModel):
    origin: str = Field(..., examples=["KGX"])
    dest: str = Field(..., examples=["EDB"])
    location: str = Field(..., examples=["YRK"])
    dwell_time: Optional[float] = Field(None, ge=0, examples=[4.0],
                                        description="minutes; may be missing")
    on_train_bookings: float = Field(..., ge=0, examples=[120])
    on_train_forecast: float = Field(..., ge=0, examples=[110.5])
    off_train_bookings: float = Field(..., ge=0, examples=[60])
    temp: float = Field(..., examples=[12.3])
    feels_like: float = Field(..., examples=[11.2])
    temp_min: float = Field(..., examples=[11.0])
    temp_max: float = Field(..., examples=[13.4])
    pressure: float = Field(..., examples=[1012])
    humidity: float = Field(..., ge=0, le=100, examples=[80])
    wind_speed: float = Field(..., ge=0, examples=[4.6])
    rain_1h: float = Field(0, ge=0, examples=[0.0])
    snow_1h: float = Field(0, ge=0, examples=[0.0])
    clouds_all: float = Field(..., ge=0, le=100, examples=[75])
    weather_main: str = Field(..., examples=["Clouds"])
    month: str = Field(..., examples=["November"])
    day: str = Field(..., examples=["Friday"])
    location_hour: int = Field(..., ge=0, le=23, examples=[17])
    location_part_of_day: str = Field(..., examples=["Evening"])
    origin_part_of_day: str = Field(..., examples=["Noon"])
    dest_part_of_day: str = Field(..., examples=["Evening"])
    train_route_id: str = Field(..., examples=["E"])
    train_service: int = Field(..., ge=0, examples=[23])


class Prediction(BaseModel):
    incident_probability: float
    is_incident: bool
    threshold: float
    model_version: str


# ---------------------------------------------------------------------------
# CW Q5.6 · Load the live model (Q4.6 registry) once at start-up
# ---------------------------------------------------------------------------
def _load():
    version = (config.MODELS_DIR / "LATEST").read_text().strip()
    model = joblib.load(config.MODELS_DIR / f"tnr_model_v{version}.joblib")
    meta = json.loads((config.MODELS_DIR / f"metadata_v{version}.json").read_text())
    return model, meta


MODEL, META = _load()
app = FastAPI(title="TNR Train Incident Prediction API",
              description="Predicts whether a train-stop event will cause an avoidable delay incident.",
              version=META["model_version"])


# CW Q5.7 · Log every request so the deployed model can be monitored
def _log(rows: pd.DataFrame, proba, labels):
    """Append each request + prediction to logs/predictions.csv (for monitoring)."""
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out = rows.copy()
    out.insert(0, "timestamp_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    out["incident_probability"] = proba
    out["is_incident"] = labels
    out["model_version"] = META["model_version"]
    out.to_csv(config.PREDICTION_LOG, mode="a", index=False,
               header=not config.PREDICTION_LOG.exists(), quoting=csv.QUOTE_MINIMAL)


def _predict(events: List[TrainEvent]) -> List[Prediction]:
    rows = pd.DataFrame([e.model_dump() for e in events])[config.MODEL_INPUT_COLUMNS]
    try:
        proba = MODEL.predict_proba(rows)[:, 1]
    except Exception as exc:  # pragma: no cover - surfaced to the caller as HTTP 422
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")
    labels = proba >= META["threshold"]
    _log(rows, proba, labels)
    return [Prediction(incident_probability=round(float(p), 4), is_incident=bool(l),
                       threshold=META["threshold"], model_version=META["model_version"])
            for p, l in zip(proba, labels)]


# CW Q5.6 · Endpoints
@app.get("/health")
def health():
    return {"status": "ok", "model": META["model_name"], "model_version": META["model_version"],
            "threshold": META["threshold"], "trained_utc": META["created_utc"]}


@app.post("/predict", response_model=Prediction)
def predict(event: TrainEvent):
    return _predict([event])[0]


@app.post("/predict_batch", response_model=List[Prediction])
def predict_batch(events: List[TrainEvent]):
    if not events:
        raise HTTPException(status_code=400, detail="Send at least one event.")
    return _predict(events)
