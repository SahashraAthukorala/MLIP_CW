"""
config.py - Central configuration for the TNR train-incident project.

Every path, column list and constant lives here so the rest of the code never
hard-codes anything. Paths are built relative to the project root with pathlib,
so the project runs on Windows, macOS or Linux without edits.

Coursework questions in this file (numbering as in the brief):
    Q1.2  Data ingestion ............ paths built with pathlib, relative to the project root
    Q4.1  Reproducible pipeline ..... one random seed, split size and number of CV folds
    Q3.4  Feature selection ......... DROP_COLUMNS (with reasons), NUMERIC/CATEGORICAL_FEATURES
    Q1.1  Problem framing / Q5.5 .... business cost of a missed incident and of a false alarm
    Q5.6  Deployment ................ MODEL_INPUT_COLUMNS = the API request schema
    Q5.7  Monitoring ................ PSI and recall-drop alert thresholds

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# CW Q1.2 · Data ingestion: paths (all relative to the project root folder)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "TNR_Data.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
REPORTS_DIR = ROOT_DIR / "reports"
LOGS_DIR = ROOT_DIR / "logs"
PREDICTION_LOG = LOGS_DIR / "predictions.csv"

# MLflow: a local SQLite file keeps runs, metrics and the model registry.
# View it with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "tnr-incident-prediction"
REGISTERED_MODEL_NAME = "tnr-incident-model"

# ---------------------------------------------------------------------------
# CW Q4.1 · Reproducibility: fixed seed, split and CV settings
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 80 / 20 stratified hold-out split
CV_FOLDS = 5              # stratified k-fold
MODEL_VERSION = "1.0.0"   # bump when the model is retrained

# ---------------------------------------------------------------------------
# CW Q1.2 input schema · CW Q3.4 feature selection (columns kept / dropped, with reasons)
# ---------------------------------------------------------------------------
TARGET = "is_incident"

# The 31 raw input columns the CSV must contain (schema used by tests and the API)
EXPECTED_COLUMNS = [
    "Unnamed: 0", "origin", "dest", "location", "dwell_time",
    "on_train_bookings", "on_train_forecast", "off_train_bookings", "off_train_forecast",
    "temp", "feels_like", "temp_min", "temp_max", "pressure", "humidity", "wind_speed",
    "rain_1h", "snow_1h", "clouds_all", "weather_main", "year", "month", "day",
    "location_hour", "location_part_of_day", "origin_part_of_day", "dest_part_of_day",
    "train_route_id", "train_service", "train_class", "train_amplitude_record", TARGET,
]

# Columns removed during feature selection, with the reason (shown in the report)
DROP_COLUMNS = {
    "Unnamed: 0": "row index exported from pandas - carries no information",
    "train_class": "constant (only 'Azuma') - zero variance",
    "train_amplitude_record": "random noise: unique per row, ROC-AUC = 0.50 vs target",
    "year": "only 2023/2024; future years would be unseen categories in production",
    "temp_min": "r = 0.995 with temp (redundant) - used only for the consistency fix",
    "temp_max": "r = 0.996 with temp (redundant) - used only for the consistency fix",
    "feels_like": "r = 0.991 with temp; information kept via the feels_gap feature",
    "on_train_forecast": "r = 0.982 with on_train_bookings; kept via load_ratio feature",
    "off_train_forecast": "r = 0.974 with off_train_bookings (redundant)",
}

# Features that go into the model (after FeatureBuilder has run)
NUMERIC_FEATURES = [
    "dwell_time", "on_train_bookings", "off_train_bookings", "temp", "pressure",
    "humidity", "wind_speed", "rain_1h", "snow_1h", "clouds_all", "location_hour",
    "train_service",
    # engineered (feature crossing) - created in features.FeatureBuilder
    "load_ratio", "passenger_flow", "feels_gap", "bad_weather", "is_peak",
]
CATEGORICAL_FEATURES = [
    "origin", "dest", "location", "weather_main", "month", "day",
    "location_part_of_day", "origin_part_of_day", "dest_part_of_day", "train_route_id",
]

# ---------------------------------------------------------------------------
# CW Q1.1 / Q5.5 · Business cost assumptions used to choose the decision threshold
# ---------------------------------------------------------------------------
# The brief states each delay minute costs ~GBP 250. We ASSUME an incident that is
# missed causes ~10 minutes of delay (GBP 2,500), while a false alarm costs one
# proactive staff intervention, valued at ~1 delay-minute (GBP 250).
COST_PER_DELAY_MINUTE = 250
ASSUMED_DELAY_MINUTES_PER_INCIDENT = 10
COST_FALSE_NEGATIVE = COST_PER_DELAY_MINUTE * ASSUMED_DELAY_MINUTES_PER_INCIDENT  # 2,500
COST_FALSE_POSITIVE = COST_PER_DELAY_MINUTE * 1                                   # 250

# ---------------------------------------------------------------------------
# CW Q5.7 · Monitoring thresholds
# ---------------------------------------------------------------------------
PSI_WARN = 0.10     # 0.10 - 0.20: moderate shift, watch
PSI_ALERT = 0.20    # > 0.20: significant shift, investigate / retrain
RECALL_DROP_ALERT = 0.10  # alert if recall falls 10 points below the test result

# CW Q5.6 · Raw fields the model needs at prediction time (the API request schema).
# FeatureBuilder uses temp_min/temp_max/feels_like/on_train_forecast to clean and
# derive features, so they are required even though they are not fed to the model.
MODEL_INPUT_COLUMNS = [
    "origin", "dest", "location", "dwell_time", "on_train_bookings", "on_train_forecast",
    "off_train_bookings", "temp", "feels_like", "temp_min", "temp_max", "pressure",
    "humidity", "wind_speed", "rain_1h", "snow_1h", "clouds_all", "weather_main",
    "month", "day", "location_hour", "location_part_of_day", "origin_part_of_day",
    "dest_part_of_day", "train_route_id", "train_service",
]
