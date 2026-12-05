"""
train.py - Model development, hyper-parameter tuning, experiment logging, versioning.

Covers coursework task 4 (model development, experimentation & reproducible pipeline):
    * Q4.2 two model families: Logistic Regression and Random Forest
    * Q4.4 systematic tuning with GridSearchCV inside Q5.2 stratified 5-fold cross-validation
    * Q4.3 every grid combination logged to MLflow as a child run (experiment tracking)
    * Q5.5 out-of-fold predictions used to choose a cost-based decision threshold
    * Q4.6 saving versioned artefacts (joblib + metadata JSON) and registering in MLflow

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from src import config
from src.features import build_pipeline

# CW Q5.1 · Appropriate evaluation metrics
# Metrics computed in every CV fold. 'average_precision' = PR-AUC, our main metric,
# because with only 14.6% positives accuracy is misleading (always predicting
# "no incident" already scores 85%).
SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "recall": "recall",
    "precision": "precision",
    "balanced_accuracy": "balanced_accuracy",
}
REFIT_METRIC = "pr_auc"


# CW Q4.4 · Choosing the setting: one-standard-error rule
# How "complex" each setting is - used by the one-standard-error rule below.
# Higher tuple = simpler model. RF: bigger leaves, fewer trees, shallower trees.
# LR: smaller C = stronger regularisation = simpler.
def _simplicity(params: dict) -> tuple:
    if "model__min_samples_leaf" in params:
        depth = params.get("model__max_depth") or 10**6
        return (params["model__min_samples_leaf"], -params["model__n_estimators"], -depth)
    return (-params.get("model__C", 1.0),)


def one_std_rule(cv_results: dict) -> int:
    """Choose the SIMPLEST setting whose CV PR-AUC is within one standard deviation of
    the best (Breiman's one-standard-error rule). Differences smaller than the fold-to-
    fold noise are not real, so we prefer the model that over-fits less, trains faster
    and is smaller to deploy."""
    mean = np.asarray(cv_results[f"mean_test_{REFIT_METRIC}"])
    std = np.asarray(cv_results[f"std_test_{REFIT_METRIC}"])
    best = int(np.argmax(mean))
    ok = np.where(mean >= mean[best] - std[best])[0]
    return int(max(ok, key=lambda i: _simplicity(cv_results["params"][i])))


# CW Q4.2 · Two candidate model families (+ their Q4.4 search spaces)
def candidate_models() -> dict:
    """The two model families and their search spaces.

    Logistic Regression - simple, fast, interpretable linear baseline; coefficients
        show the direction of each effect. Search: regularisation strength C and
        whether to re-weight the minority class.
    Random Forest - captures non-linear effects and interactions (e.g. busy station
        x peak hour) without manual crossing; robust to outliers. Search: number of
        trees, depth, leaf size. max_samples=0.5 bootstraps half the rows per tree,
        which halves training time with little loss in accuracy.
    """
    return {
        "logistic_regression": {
            "estimator": LogisticRegression(max_iter=2000, solver="lbfgs"),
            "param_grid": {
                "model__C": [0.01, 0.1, 1.0, 10.0],
                "model__class_weight": [None, "balanced"],
            },
        },
        "random_forest": {
            "estimator": RandomForestClassifier(
                random_state=config.RANDOM_STATE, n_jobs=-1, max_samples=0.5
            ),
            "param_grid": {
                "model__n_estimators": [150, 300],
                "model__max_depth": [12, 24],
                "model__min_samples_leaf": [2, 8],
                "model__class_weight": ["balanced_subsample"],
            },
        },
    }


# CW Q5.2 · Stratified k-fold cross-validation
def _cv():
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                           random_state=config.RANDOM_STATE)


# CW Q4.3 · Experimental logging (MLflow tracking)
def setup_mlflow() -> None:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)


# CW Q4.4 · Hyperparameter tuning with GridSearchCV, every combination logged (Q4.3)
def tune_model(name: str, X_train: pd.DataFrame, y_train: pd.Series, verbose: int = 0):
    """Run GridSearchCV for one model family and log everything to MLflow.

    Returns (fitted GridSearchCV, tidy DataFrame of CV results).
    """
    spec = candidate_models()[name]
    pipe = build_pipeline(spec["estimator"])
    search = GridSearchCV(
        pipe, spec["param_grid"], scoring=SCORING, refit=one_std_rule,
        cv=_cv(), n_jobs=1 if name == "random_forest" else -1,
        return_train_score=True, verbose=verbose,
    )
    start = time.time()
    with mlflow.start_run(run_name=f"{name}_gridsearch") as parent:
        search.fit(X_train, y_train)
        elapsed = time.time() - start

        # ---- tidy CV table (one row per hyper-parameter combination)
        res = pd.DataFrame(search.cv_results_)
        keep = ["params"] + [f"mean_test_{m}" for m in SCORING] + \
               [f"std_test_{m}" for m in SCORING] + ["mean_train_pr_auc", "mean_fit_time",
                                                      f"rank_test_{REFIT_METRIC}"]
        res["selected"] = res.index == search.best_index_
        # selected setting first, then the rest by CV rank
        table = (res[keep + ["selected"]]
                 .sort_values(["selected", f"rank_test_{REFIT_METRIC}"], ascending=[False, True])
                 .reset_index(drop=True))

        # ---- child run per combination = full experiment log
        for _, row in res.iterrows():
            with mlflow.start_run(run_name=f"{name}_combo", nested=True):
                mlflow.log_params({k.replace("model__", ""): str(v) for k, v in row["params"].items()})
                mlflow.log_metrics({f"cv_{m}": float(row[f"mean_test_{m}"]) for m in SCORING})
                mlflow.log_metric("cv_pr_auc_std", float(row[f"std_test_{REFIT_METRIC}"]))

        # ---- summary on the parent run
        mlflow.log_param("model_family", name)
        mlflow.log_param("cv", f"StratifiedKFold(k={config.CV_FOLDS})")
        mlflow.log_param("search_space", json.dumps(spec["param_grid"]))
        mlflow.log_param("selection_rule", "one-standard-error (simplest within 1 std of best PR-AUC)")
        mlflow.log_metric("top_cv_pr_auc", float(res[f"mean_test_{REFIT_METRIC}"].max()))
        mlflow.log_params({f"best_{k.replace('model__', '')}": str(v)
                           for k, v in search.best_params_.items()})
        best = res.loc[search.best_index_]
        for m in SCORING:
            mlflow.log_metric(f"best_cv_{m}", float(best[f"mean_test_{m}"]))
            mlflow.log_metric(f"best_cv_{m}_std", float(best[f"std_test_{m}"]))
        mlflow.log_metric("search_seconds", elapsed)
        csv_path = config.REPORTS_DIR / f"cv_results_{name}.csv"
        table.assign(params=table["params"].astype(str)).to_csv(csv_path, index=False)
        mlflow.log_artifact(str(csv_path))
        search.mlflow_run_id = parent.info.run_id
    search.search_seconds = elapsed
    return search, table


# CW Q5.2 / Q5.5 · Out-of-fold predictions: choose the threshold without the test set
def out_of_fold_proba(estimator, X_train, y_train) -> np.ndarray:
    """Probabilities for every training row from a model that never saw that row.

    Used to choose the decision threshold WITHOUT touching the test set.
    """
    return cross_val_predict(estimator, X_train, y_train, cv=_cv(),
                             method="predict_proba", n_jobs=1)[:, 1]


# CW Q4.6 · Versioning & artefacts
def save_artefacts(model, metadata: dict, version: str = config.MODEL_VERSION,
                   promote: bool = True):
    """Save the fitted pipeline and a metadata JSON, both tagged with the version.
    promote=True also makes it the live model (models/LATEST); notebook 02 saves every
    candidate with promote=False and then promotes only the best via src.registry.promote."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / f"tnr_model_v{version}.joblib"
    meta_path = config.MODELS_DIR / f"metadata_v{version}.json"
    metadata = {
        "model_version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        **metadata,
    }
    joblib.dump(model, model_path, compress=3)  # compressed to keep the file small
    meta_path.write_text(json.dumps(metadata, indent=2, default=str))
    # Also keep a "latest" pointer the API reads by default
    if promote:
        (config.MODELS_DIR / "LATEST").write_text(version)
    return model_path, meta_path


# CW Q4.3 / Q4.6 · Register the chosen model in MLflow
def register_in_mlflow(model, X_example: pd.DataFrame, metrics: dict, params: dict,
                       version: str = config.MODEL_VERSION) -> str:
    """Log the final chosen model as an MLflow model and register it (Week 7)."""
    # cloudpickle works with our custom FeatureBuilder class on every MLflow version
    # (MLflow 3's default "skops" format refuses custom classes unless whitelisted).
    kwargs = dict(input_example=X_example.head(3).astype({c: "float64" for c in
                  X_example.select_dtypes("number").columns}),
                  registered_model_name=config.REGISTERED_MODEL_NAME,
                  serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE)
    with mlflow.start_run(run_name=f"final_model_v{version}") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tag("model_version", version)
        try:
            try:
                mlflow.sklearn.log_model(model, name="model", **kwargs)
            except TypeError:  # older MLflow (<2.20) uses artifact_path instead of name
                mlflow.sklearn.log_model(model, artifact_path="model", **kwargs)
        except Exception as exc:  # registry problems must not break the pipeline
            print(f"WARNING: MLflow model registration skipped: {exc}")
            mlflow.set_tag("registration", "failed")
        return run.info.run_id
