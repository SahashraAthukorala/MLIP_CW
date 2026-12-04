"""
run_pipeline.py - Runs the WHOLE pipeline end to end with one command.

    python -m src.run_pipeline

Steps: load -> quality report -> clean -> split -> tune 2 models (GridSearchCV + MLflow)
-> choose threshold on out-of-fold predictions -> evaluate on the hold-out test set
-> pick the model -> plots -> fairness checks -> save versioned artefacts
-> register in MLflow -> monitoring simulation.

All numbers are written to reports/results.json so the report can quote them.

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np

from src import config
from src.data import clean_data, file_md5, load_data, quality_report, split_data
from src import evaluate as ev
from src.monitor import simulate_monitoring
from src.train import (SCORING, out_of_fold_proba, register_in_mlflow, save_artefacts,
                       setup_mlflow, tune_model)

warnings.filterwarnings("ignore", category=FutureWarning)


def main(verbose: bool = True) -> dict:
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    for d in (config.MODELS_DIR, config.FIGURES_DIR, config.REPORTS_DIR, config.LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    results: dict = {}

    # 1. Ingest + quality ---------------------------------------------------
    raw = load_data()
    results["raw_shape"] = list(raw.shape)
    results["quality"] = quality_report(raw)
    log(f"[1] Loaded {raw.shape[0]:,} rows x {raw.shape[1]} cols | quality: {results['quality']}")

    # 2. Clean + split -----------------------------------------------------------
    df = clean_data(raw)
    X_train, X_test, y_train, y_test = split_data(df)
    results["split"] = {"train_rows": len(X_train), "test_rows": len(X_test),
                        "train_incident_rate": float(y_train.mean()),
                        "test_incident_rate": float(y_test.mean())}
    log(f"[2] Train {len(X_train):,} / test {len(X_test):,} rows")

    # 3. Tune both model families -----------------------------------------------
    setup_mlflow()
    searches, cv_tables = {}, {}
    for name in ("logistic_regression", "random_forest"):
        s, table = tune_model(name, X_train, y_train)
        searches[name], cv_tables[name] = s, table
        best = table.iloc[0]
        results.setdefault("cv", {})[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in s.best_params_.items()},
            **{f"cv_{m}_mean": float(best[f"mean_test_{m}"]) for m in SCORING},
            **{f"cv_{m}_std": float(best[f"std_test_{m}"]) for m in SCORING},
            "cv_train_pr_auc": float(best["mean_train_pr_auc"]),
            "n_combinations": len(table), "search_seconds": round(s.search_seconds, 1),
            "mlflow_run_id": s.mlflow_run_id,
        }
        log(f"[3] {name}: best {s.best_params_} CV PR-AUC {best['mean_test_pr_auc']:.3f}"
            f" ({s.search_seconds:.0f}s)")

    # 4. Threshold from out-of-fold predictions (no test data used) ---------------
    thresholds, curves = {}, {}
    for name, s in searches.items():
        oof = out_of_fold_proba(s.best_estimator_, X_train, y_train)
        thresholds[name], curves[name] = ev.choose_threshold(y_train, oof)
    results["thresholds"] = thresholds
    log(f"[4] Cost-optimal thresholds: {thresholds}")

    # 5. Test-set evaluation --------------------------------------------------------
    probas = {n: s.best_estimator_.predict_proba(X_test)[:, 1] for n, s in searches.items()}
    results["test"] = {n: {"at_chosen_threshold": ev.compute_metrics(y_test, p, thresholds[n]),
                           "at_0.5": ev.compute_metrics(y_test, p, 0.5)}
                       for n, p in probas.items()}
    prior = float(y_train.mean())
    results["baseline_majority"] = ev.compute_metrics(y_test, np.full(len(y_test), prior), 0.5)
    results["baseline_flag_all_cost"] = int((y_test == 0).sum() * config.COST_FALSE_POSITIVE)

    # 6. Pick the model on CV PR-AUC (decided BEFORE looking at test) -----------------
    chosen = max(searches, key=lambda n: results["cv"][n]["cv_pr_auc_mean"])
    results["chosen_model"] = chosen
    model, thr = searches[chosen].best_estimator_, thresholds[chosen]
    log(f"[6] Chosen: {chosen} (threshold {thr:.2f}) test: "
        f"{ {k: round(v, 3) for k, v in results['test'][chosen]['at_chosen_threshold'].items() if isinstance(v, float)} }")

    # 7. Plots ----------------------------------------------------------------------
    ev.plot_roc(y_test, probas)
    ev.plot_pr(y_test, probas)
    ev.plot_calibration(y_test, probas)
    for n in probas:
        ev.plot_confusion(y_test, probas[n], thresholds[n], ev.LABELS[n],
                          name=f"confusion_matrix_{n}.png")
    ev.plot_cost_curve(curves[chosen], thr)
    _, lc = ev.plot_learning_curve(model, X_train, y_train, ev.LABELS[chosen])
    results["learning_curve"] = lc.round(4).to_dict(orient="list")
    imp = ev.feature_importance(model, X_test, y_test)
    ev.plot_importance(imp)
    results["feature_importance"] = imp.round(4).to_dict(orient="records")
    log("[7] Figures saved to reports/figures")

    # 8. Fairness / bias by group -------------------------------------------------------
    overall_recall = results["test"][chosen]["at_chosen_threshold"]["recall"]
    results["fairness"] = {}
    for col in ("location", "location_part_of_day"):
        gm = ev.group_metrics(X_test, y_test, probas[chosen], thr, col)
        gm.to_csv(config.REPORTS_DIR / f"fairness_{col}.csv", index=False)
        ev.plot_group_recall(gm, col, overall_recall, f"recall_by_{col}.png")
        results["fairness"][col] = gm.round(4).to_dict(orient="records")

    # 9. Save versioned artefacts + register in MLflow -------------------------------------
    test_m = results["test"][chosen]["at_chosen_threshold"]
    meta = {
        "model_name": chosen, "threshold": thr,
        "best_params": results["cv"][chosen]["best_params"],
        "cv_metrics": {k: v for k, v in results["cv"][chosen].items() if k.startswith("cv_")},
        "test_metrics": test_m,
        "data_file_md5": file_md5(), "train_rows": len(X_train),
        "input_columns": config.MODEL_INPUT_COLUMNS,
        "cost_assumptions": {"false_negative_gbp": config.COST_FALSE_NEGATIVE,
                             "false_positive_gbp": config.COST_FALSE_POSITIVE},
    }
    # promote=False: this quick script rebuilds v1 only; the live model is chosen in notebook 02
    model_path, meta_path = save_artefacts(model, meta, promote=False)
    run_id = register_in_mlflow(
        model, X_train[config.MODEL_INPUT_COLUMNS],
        metrics={f"test_{k}": float(v) for k, v in test_m.items()},
        params={"model": chosen, "threshold": thr, **results["cv"][chosen]["best_params"]})
    results["artefacts"] = {"model": model_path.name, "metadata": meta_path.name,
                            "mlflow_final_run": run_id}
    log(f"[9] Saved {model_path.name} + {meta_path.name}; registered in MLflow")

    # 10. Monitoring simulation --------------------------------------------------------------
    with open(meta_path) as f:
        meta_loaded = json.load(f)
    summary, _ = simulate_monitoring(X_train, X_test, y_test, model, meta_loaded)
    results["monitoring"] = summary.round(4).to_dict(orient="records")
    log("[10] Monitoring:\n" + summary.round(3).to_string(index=False))

    results["runtime_seconds"] = round(time.time() - t0, 1)
    (config.REPORTS_DIR / "results.json").write_text(json.dumps(results, indent=2, default=str))
    log(f"Done in {results['runtime_seconds']}s -> reports/results.json")
    return results


if __name__ == "__main__":
    main()
