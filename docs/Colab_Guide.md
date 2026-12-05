# Running notebooks 01 → 02 → 03 from scratch on Google Colab

This guide runs the whole pipeline on Google Colab, starting from the raw CSV, with no saved models or
processed data. Run the notebooks in order: each one uses the files the previous one created.

| Notebook | What it does | Time on free Colab |
|---|---|---|
| `01_data_preparation.ipynb` | cleaning, EDA, features, saves the train/test split | about 3 min (including installing libraries) |
| `02_model_training.ipynb` | trains 8 candidates in 3 stages, saves v1–v3, promotes the best | **about 2–4 hours** (estimate: 62 min on an 8-core laptop; free Colab has 2 CPU cores) |
| `03_production.ipynb` | release gate, 6 tests, API calls, monitoring | about 3 min |

---

## 0. What you need

- **A Google account** with about **500 MB free in Google Drive**.
- **The project zip:** `MLIP_CW_colab.zip`, in the folder *above* the project
  (`...\Course work\MLIP_CW\MLIP_CW_colab.zip`, 15 MB). It contains the code, the raw data and the
  notebooks. It leaves out the virtual environment, git history, lecture files and all generated outputs
  (models, processed data, MLflow runs, logs), so everything is rebuilt from scratch.
- **A browser** (Chrome or Edge). Keep the computer awake while notebook 02 runs.

**What gets installed:**

- **On your laptop:** nothing.
- **In Colab:** the libraries in `requirements-colab.txt`, at the same versions as on your laptop:
  numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, scipy, pyarrow, matplotlib, seaborn, mlflow, fastapi,
  pydantic, httpx, uvicorn, pytest. Each Colab notebook runs on a fresh machine, so this install happens
  automatically at the start of every notebook (about 2 minutes).
- **Why the versions are pinned:** a model saved with one scikit-learn version may not load with another.
  With the same versions, models trained in Colab also work on your laptop, and the release gate in
  notebook 03 confirms the scikit-learn version matches.

> **How it works.** Colab gives each notebook its own temporary machine, so the project lives in Google
> Drive. The first cell of each notebook copies the project to the machine and installs the libraries.
> The last cell copies that notebook's results back to Drive, where the next notebook picks them up.
> `colab_setup.py` (in the project) does both.

---

## 1. Put the project in Google Drive (once)

1. Open <https://drive.google.com> → **My Drive** → **+ New** → **File upload** → choose `MLIP_CW_colab.zip`.
2. Open <https://colab.research.google.com> → **New notebook**. This is a throwaway notebook, only for unzipping.
3. Paste this into the first cell and press **Shift + Enter**:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   !unzip -q -o /content/drive/MyDrive/MLIP_CW_colab.zip -d /content/drive/MyDrive/MLIP_CW
   !ls /content/drive/MyDrive/MLIP_CW
   ```

4. A pop-up asks *“Permit this notebook to access your Google Drive files?”*. Click **Connect to Google
   Drive**, choose your account and click **Allow**.
5. The listing should show `app  colab_setup.py  data  docs  notebooks  reports  requirements-colab.txt  src  tests ...`.
   Close the throwaway notebook. You can now delete the zip from Drive if you like.

The project must end up at **My Drive / MLIP_CW** (with `src/`, `notebooks/` and `data/` directly inside it).

---

## 2. The two cells to add to each notebook

You add the same two cells to each of the three notebooks.

**First cell** (at the very top):

```python
# Colab only: copy the project from Drive, install the pinned libraries, move into the project folder
from google.colab import drive; drive.mount("/content/drive")
import sys; sys.path.insert(0, "/content/drive/MyDrive/MLIP_CW")
import colab_setup; colab_setup.prepare()
```

**Last cell** (at the very bottom):

```python
# Colab only: copy this notebook's results back to Google Drive for the next notebook
colab_setup.save()
```

**How to add them:**

- **Top cell:** click once on the first cell of the notebook, then press **Ctrl + M**, then **A**. A new
  empty cell appears above it; paste the first cell into it.
- **Bottom cell:** click once on the last cell, then press **Ctrl + M**, then **B**. A new empty cell
  appears below it; paste the last cell into it.

---

## 3. Notebook 01: data preparation

1. In Google Drive open **MLIP_CW → notebooks**. Right-click `01_data_preparation.ipynb` → **Open with** →
   **Google Colaboratory**.
   *If Colaboratory is not in the list:* **Open with → Connect more apps**, search for “Colaboratory”,
   install it, and try again.
   *If Colab says the notebook's kernel (`tnr-py313`) is not available:* choose **Python 3**.
2. **Runtime → Change runtime type** → Runtime type **Python 3**, Hardware accelerator **CPU** → **Save**.
   A GPU does not help, because scikit-learn runs on the CPU.
3. Add the two cells from section 2.
4. **Runtime → Run all**. Allow Google Drive access when asked.
   - **First pass:** the first cell installs the libraries (about 2 minutes) and then restarts the session
     on purpose. Colab may say *“Your session crashed / restarted”*, which is expected. The rest of the
     notebook does not run on this pass.
   - **Second pass:** **Runtime → Run all** again. The first cell now takes a few seconds and the whole
     notebook runs.
5. **Check:**
   - The first cell prints `Python 3.12…` or `3.13…`, then `numpy 2.5.5 | pandas 3.1.2 | scikit-learn 1.9.1`.
   - The notebook prints *Dimensions: 99,998 rows x 32 columns*, *Rows still inconsistent after cleaning: 0* and
     *Reload check passed*.
   - The last cell prints `saved to Drive: data/processed` and `saved to Drive: reports`.
6. **File → Save** (Colab saves the notebook, with its outputs, back to Drive).

---

## 4. Notebook 02: model training (the long one)

1. Open `notebooks/02_model_training.ipynb` the same way, set **Runtime → Change runtime type → CPU**, and
   add the two cells.
2. **Runtime → Run all**. After the restart, **Runtime → Run all** again.
3. **While it runs (about 2–4 hours):**
   - Keep the browser tab open and the computer awake. Set the laptop's sleep setting to *Never* while plugged in.
   - Check the tab now and then. Free Colab can disconnect long-running sessions that look idle, and
     stops any session after about 12 hours.
   - Progress is visible cell by cell, for example *random_forest_v2: 4 settings x 5 folds in …* and
     *hist_gradient_boosting: 8 settings …*.
   - If the session disconnects part-way, reconnect and **Run all** again. It starts over from the
     beginning, because results are only copied to Drive by the last cell.
4. **Check the main results.** They should match the laptop run, apart from possible tiny differences
   in the 4th decimal on a different CPU:

   | Check | Expected |
   |---|---|
   | Leaderboard (Q5.4, “choosing the model to deploy”), best candidate | `ensemble_v3`, CV PR-AUC ≈ 0.4021 |
   | Test PR-AUC of v3.0.0 | ≈ 0.4210 |
   | Promotion message | `models/LATEST: None -> 3.0.0` (*None* because no model existed before this run) |
   | Saving | `saved models/tnr_model_v1.0.0.joblib … reload check passed` (and v2.0.0, v3.0.0) |
   | Last cell | `saved to Drive: models`, `mlruns`, `mlflow.db`, `reports` |

5. **File → Save**.

---

## 5. Notebook 03: production checks

1. Open `notebooks/03_production.ipynb`, set the runtime to **CPU**, add the two cells, then **Run all**,
   and after the restart **Run all** again.
2. **Check:**
   - **Release gate:** all five checks are `True`, followed by *Release gate passed.*
   - **Tests:** `6 passed`.
   - **API:** `GET /health -> {… 'model_version': '3.0.0', 'threshold': 0.14 …}`, a `/predict` result, 300 batch
     predictions, and `POST /predict with humidity=150 -> 422`.
   - **Monitoring:** a table with five batches, the dashboard image, and drift alerts on the 2024 and
     simulated batches.
3. **File → Save**.

The API is tested inside the notebook (FastAPI's `TestClient` behaves like a real HTTP call), so you do
not need to start a server in Colab. For the viva, run the API and the Streamlit app on your laptop
(README, steps 4–5).

---

## 6. Getting the results back to your laptop (optional)

Everything is in **My Drive / MLIP_CW**:

- **Executed notebooks:** `notebooks/`. Right-click → **Download**, or in Colab **File → Download → Download .ipynb**.
- **Models:** `models/` (`tnr_model_v1.0.0.joblib`, `v2.0.0`, `v3.0.0`, metadata files and `LATEST`).
- **Tables and figures:** `reports/`. **Experiment log:** `mlflow.db` and `mlruns/`.

Because the library versions are the same, the models load on your laptop. Before copying anything over
your local project, keep a backup of it.

> **Before submitting:** the Drive copies of the notebooks now contain the two Colab cells. Either delete
> those two cells before downloading, or submit the notebooks from your laptop. The two cells only
> work in Colab.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: Project not found at /content/drive/MyDrive/MLIP_CW` | The folder is in the wrong place or has a different name. It must be **My Drive / MLIP_CW**, with `src/` directly inside. |
| `RuntimeError: Python 3.11 is too old` | Colab's image is older than expected. Run `!python --version` in a new cell. The pinned versions need Python 3.12 or newer. As a fallback, replace `requirements-colab.txt` with `requirements.txt` (unpinned). The notebooks then still run in Colab, but models trained there may not load on your laptop. |
| A red pip message about *dependency conflicts* (for example `google-colab requires pandas==…`) | Safe to ignore. It concerns Colab's own preinstalled packages, which these notebooks do not use. |
| *“Your session crashed”* after the first cell | Expected the first time: the cell restarts the session after installing. Choose **Runtime → Run all** again. |
| `ModuleNotFoundError: No module named 'src'` | The first cell did not run on this pass. Choose **Runtime → Run all** (not *Run after*). |
| Notebook 02 says the processed data or manifest is missing | Notebook 01's last cell (`colab_setup.save()`) did not run. Re-run notebook 01 to the end. |
| Notebook 03 cannot find `models/LATEST` | Notebook 02 did not finish, or its last cell did not run. |
| The Drive pop-up does not appear | Allow pop-ups for colab.research.google.com, then run the first cell again. |
| The session disconnected during notebook 02 | Reconnect and **Run all** again. Colab Pro allows longer sessions, or train on the laptop (about 1 hour) and use Colab only for notebooks 01 and 03. |
