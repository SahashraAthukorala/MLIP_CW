"""
streamlit_app.py - Simple web front end for the operations team (viva demo).

Start the API first, then in a second terminal:
    streamlit run app/streamlit_app.py
The page sends the form to the FastAPI /predict endpoint and shows the result.
If the API is not running, it falls back to loading the model file directly.

Coursework question: Q5.6 deployment as a web app (front end for the API).

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="TNR Incident Predictor", page_icon="🚆", layout="wide")
st.title("🚆 TNR - Train Delay Incident Predictor")
st.caption("Predicts whether a train-stop event is likely to cause an avoidable delay "
           "incident (each delay minute costs ~£250).")

# Dropdown options come from the training data so users can only pick valid values
@st.cache_data
def options():
    df = pd.read_csv(config.RAW_DATA_PATH, usecols=config.CATEGORICAL_FEATURES)
    return {c: sorted(df[c].dropna().astype(str).unique()) for c in config.CATEGORICAL_FEATURES}

opts = options()

with st.form("event"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Journey")
        origin = st.selectbox("Origin", opts["origin"], index=opts["origin"].index("KGX"))
        dest = st.selectbox("Destination", opts["dest"], index=opts["dest"].index("EDB"))
        location = st.selectbox("Current station", opts["location"], index=opts["location"].index("YRK"))
        route = st.selectbox("Route ID", opts["train_route_id"])
        service = st.number_input("Train service no.", 0, 99, 23)
        dwell = st.number_input("Planned dwell time (min)", 0.0, 30.0, 4.0)
    with c2:
        st.subheader("Passengers & time")
        on_b = st.number_input("Boarding bookings", 0, 1000, 120)
        on_f = st.number_input("Boarding forecast", 0.0, 1000.0, 110.0)
        off_b = st.number_input("Alighting bookings", 0, 1000, 60)
        hour = st.slider("Hour at station", 0, 23, 17)
        part = st.selectbox("Part of day at station", opts["location_part_of_day"])
        opart = st.selectbox("Part of day at origin", opts["origin_part_of_day"])
        dpart = st.selectbox("Part of day at destination", opts["dest_part_of_day"])
        month = st.selectbox("Month", opts["month"])
        day = st.selectbox("Day", opts["day"])
    with c3:
        st.subheader("Weather")
        weather = st.selectbox("Weather", opts["weather_main"], index=opts["weather_main"].index("Clouds"))
        temp = st.number_input("Temperature (°C)", -15.0, 40.0, 12.0)
        feels = st.number_input("Feels like (°C)", -20.0, 40.0, 11.0)
        humidity = st.slider("Humidity (%)", 0, 100, 80)
        pressure = st.number_input("Pressure (hPa)", 950, 1050, 1012)
        wind = st.number_input("Wind speed (m/s)", 0.0, 30.0, 4.5)
        rain = st.number_input("Rain last hour (mm)", 0.0, 50.0, 0.0)
        snow = st.number_input("Snow last hour (mm)", 0.0, 5.0, 0.0)
        clouds = st.slider("Cloud cover (%)", 0, 100, 75)
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    event = dict(origin=origin, dest=dest, location=location, dwell_time=dwell,
                 on_train_bookings=on_b, on_train_forecast=on_f, off_train_bookings=off_b,
                 temp=temp, feels_like=feels, temp_min=temp - 1, temp_max=temp + 1,
                 pressure=pressure, humidity=humidity, wind_speed=wind, rain_1h=rain,
                 snow_1h=snow, clouds_all=clouds, weather_main=weather, month=month, day=day,
                 location_hour=hour, location_part_of_day=part, origin_part_of_day=opart,
                 dest_part_of_day=dpart, train_route_id=route, train_service=service)
    try:
        r = requests.post(f"{API_URL}/predict", json=event, timeout=5)
        r.raise_for_status()
        res = r.json(); source = "FastAPI /predict"
    except Exception:
        # Fallback: load the model directly (so the demo still works without the API)
        import joblib
        from src.features import FeatureBuilder  # noqa: F401
        version = (config.MODELS_DIR / "LATEST").read_text().strip()
        model = joblib.load(config.MODELS_DIR / f"tnr_model_v{version}.joblib")
        meta = json.loads((config.MODELS_DIR / f"metadata_v{version}.json").read_text())
        p = float(model.predict_proba(pd.DataFrame([event])[config.MODEL_INPUT_COLUMNS])[0, 1])
        res = {"incident_probability": p, "is_incident": p >= meta["threshold"],
               "threshold": meta["threshold"], "model_version": meta["model_version"]}
        source = "local model file (API not reachable)"

    p = res["incident_probability"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Incident probability", f"{p:.1%}")
    m2.metric("Decision threshold", f"{res['threshold']:.2f}")
    m3.metric("Model version", res["model_version"])
    if res["is_incident"]:
        st.error("⚠️ HIGH RISK - consider proactive mitigation (extra platform staff, "
                 "early boarding announcements).")
    else:
        st.success("✅ Low risk - no action needed.")
    st.caption(f"Prediction source: {source}")
