# TNR Train Delay Incident Prediction – End-to-end ML pipeline

7DATA001W Machine Learning in Practice – Coursework 1, Case Study 2 (TransNational Railways).

Predicts whether a train-stop event will cause an avoidable delay incident (`is_incident`),
so the operations team can intervene before it happens (each delay minute ≈ £250).

## Quick start (Windows, macOS or Linux)

```bash
# 1. create an environment and install packages (once)
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 2. run the full pipeline: clean -> tune -> evaluate -> save model -> monitor  (~10-15 min)
python -m src.run_pipeline

# 3. run the tests
python -m pytest -v

# 4. start the API  (http://127.0.0.1:8000/docs)
uvicorn app.api:app --reload --port 8000

# 5. in a second terminal, start the web app (http://localhost:8501)
streamlit run app/streamlit_app.py

# 6. monitoring report (uses the model + any requests logged by the API)
python -m src.monitor

# 7. look at every experiment in MLflow  (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The notebook `notebooks/01_TNR_pipeline.ipynb` walks through every coursework task in order
with all outputs; it uses the same `src/` code.

> Always run commands from this project folder (the one containing `src/`).
> If the saved model will not load (different scikit-learn version on your machine),
> simply re-run step 2 to retrain it.

## Project structure

```
data/raw/TNR_Data.csv        raw data (never modified)
notebooks/                   01_TNR_pipeline.ipynb – full walkthrough with outputs
src/config.py                paths, constants, column lists, cost assumptions
src/data.py                  ingestion, schema check, quality report, cleaning, split
src/features.py              FeatureBuilder (crossed features) + preprocessing pipeline
src/train.py                 2 models, GridSearchCV, MLflow logging, versioned saving
src/evaluate.py              metrics, cost-based threshold, plots, fairness by group
src/monitor.py               PSI drift + performance monitoring
src/run_pipeline.py          runs everything end to end
app/api.py                   FastAPI service (/health, /predict, /predict_batch)
app/streamlit_app.py         web front end
tests/test_pipeline.py       schema, cleaning, preprocessing, prediction-shape, API tests
models/                      tnr_model_v1.0.0.joblib + metadata_v1.0.0.json
reports/                     results.json, CV tables, fairness and monitoring CSVs
reports/figures/             every plot used in the report
mlflow.db, mlruns/           MLflow experiment tracking store and artefacts
logs/predictions.csv         every API request (input to monitoring)
```

## Academic integrity

The brief states that any code not created by the student must be clearly commented as such.
This code was developed with AI assistance (Claude, Anthropic); each file carries a note in
its header. Keep or adapt those notes according to your module's AI-use policy, and make sure
you can explain every line in the viva.
