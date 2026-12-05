# TNR Train Delay Incident Prediction – End-to-end ML pipeline

7DATA001W Machine Learning in Practice – Coursework 1, Case Study 2 (TransNational Railways).

Predicts whether a train-stop event will cause an avoidable delay incident (`is_incident`),
so the operations team can intervene before it happens (each delay minute ≈ £250).

## The three notebooks (run in order)

| Notebook | Coursework questions | Reads | Writes | Run time |
|---|---|---|---|---|
| `notebooks/01_data_preparation.ipynb` | Q1.1–Q1.5 · Q2.1–Q2.3 · Q3.1–Q3.5 | `data/raw/TNR_Data.csv` | `data/processed/` train/test split + manifest | < 1 min |
| `notebooks/02_model_training.ipynb` | Q4.1–Q4.4 · Q4.6 · Q5.1–Q5.5 · Q6.1 | `data/processed/` | `models/` v1, v2, v3 + metadata; promotes the best to `models/LATEST` | ~60 min |
| `notebooks/03_production.ipynb` | Q4.5 · Q4.6 · Q5.6 · Q5.7 | `models/LATEST` | prediction log, monitoring report | < 1 min |

Every coursework question has its own cell in the notebooks (its number and the brief's wording),
followed by the cells that answer it; the code in `src/`, `app/` and `tests/` is tagged the same way
(`# CW Q…`). Q6.2–Q6.4 are answered in the report.

Notebook 02 trains in three stages (baseline → hyper-parameter tuning → better features + ensemble),
puts every candidate on one cross-validation leaderboard, saves each stage's winner as a version and
promotes the best. Notebook 03 never trains: it checks the promoted model (release gate + pytest),
serves it through the API and monitors it. The earlier per-version notebooks are kept in
`notebooks/archive/` for reference.

## Quick start (Windows, macOS or Linux)

```bash
# 1. create an environment and install packages (once)
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 2. run the notebooks 01 -> 02 -> 03 (Jupyter / VS Code), or headless:
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_preparation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebooks/02_model_training.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_production.ipynb

# 3. run the tests (they use the live model in models/LATEST)
python -m pytest -v

# 4. start the API  (http://127.0.0.1:8000/docs)
uvicorn app.api:app --reload --port 8000

# 5. in a second terminal, start the web app (http://localhost:8501)
streamlit run app/streamlit_app.py

# 6. monitoring report (uses the live model + any requests logged by the API)
python -m src.monitor

# 7. look at every experiment in MLflow  (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**Google Colab:** see [docs/Colab_Guide.md](docs/Colab_Guide.md) (or open `docs/Colab_Guide.html` in a browser). The project goes in Google Drive,
`colab_setup.py` copies it to the Colab machine and installs `requirements-colab.txt` (the same pinned
versions without the Windows-only packages), and each notebook saves its results back to Drive.

`python -m src.run_pipeline` is a quick script version of the stage-1 baseline (~10 min). It
rebuilds v1.0.0 but does **not** change which model is live.

> Always run commands from this project folder (the one containing `src/`).
> If a saved model will not load (different scikit-learn version on your machine),
> re-run notebooks 01 and 02 to retrain it.

## Switching the live model

```python
from src import registry
registry.list_versions()          # every saved version with its metrics; ★ = live
previous = registry.promote("2.0.0")   # roll back (checks files + input columns first)
registry.promote(previous)        # roll forward again
```
Restart the API afterwards; it reads `models/LATEST` at start-up.

## Project structure

```
data/raw/TNR_Data.csv        raw data (never modified)
data/processed/              train/test split from notebook 01 (parquet) + manifest.json
notebooks/                   01 data preparation · 02 model training · 03 production (archive/ = old versions)
src/config.py                paths, constants, column lists, cost assumptions
src/data.py                  ingestion, schema check, quality report, cleaning, split, save/load processed data
src/features.py              FeatureBuilder (crossed features) + preprocessing pipeline (v1, v2)
src/features_v3.py           FeatureBuilderV3 (interaction features) + native-category / target-encoding pipelines (v3)
src/train.py                 baseline models, GridSearchCV, MLflow logging, versioned saving
src/evaluate.py              metrics, cost-based threshold, plots, fairness by group
src/registry.py              list / load / promote model versions (models/LATEST)
src/monitor.py               PSI drift + performance monitoring
src/run_pipeline.py          script version of the stage-1 baseline
app/api.py                   FastAPI service (/health, /predict, /predict_batch)
app/streamlit_app.py         web front end
tests/test_pipeline.py       schema, cleaning, preprocessing, prediction-shape, API tests
models/                      tnr_model_v<version>.joblib + metadata_v<version>.json, LATEST
reports/                     CV tables, leaderboard, test comparison, fairness and monitoring CSVs
reports/figures/             every plot used in the report (architecture.png = system diagram)
docs/                        TNR_Architecture_and_Models.html (architecture, models, code, metrics), coursework report (.docx), Colab_Guide.md / .html, Model_Versions_Explained.html (v1 vs v2 vs v3)
colab_setup.py               Google Colab helper: copy project from Drive, install pinned libraries, save results back
requirements-colab.txt       pinned versions for Colab/Linux (requirements-lock.txt also has Windows-only packages)
mlflow.db, mlruns/           MLflow experiment tracking store and artefacts
logs/predictions.csv         every API request (input to monitoring)
```

## Academic integrity

The brief states that any code not created by the student must be clearly commented as such.
This code was developed with AI assistance (Claude, Anthropic); each file carries a note in
its header. Keep or adapt those notes according to your module's AI-use policy, and make sure
you can explain every line in the viva.
