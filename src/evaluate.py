"""
evaluate.py - Metrics, threshold selection, result plots and fairness checks.

Covers coursework task 5 (evaluation) and part of task 6 (bias / fairness):
    * Q5.1 compute_metrics()   -> ROC-AUC, PR-AUC, precision, recall, F1, ... at a threshold
    * Q5.5 choose_threshold()  -> threshold that minimises expected business cost
    * Q5.3 plot_* functions    -> ROC, precision-recall, confusion matrix, learning curve,
                                  calibration curve, threshold-cost curve
    * Q5.5 feature_importance()-> permutation importance (interpretation)
    * Q6.1 group_metrics()     -> performance per station / time of day (fairness check)

Every plot is saved to reports/figures so it can go straight into the PDF report.

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import sys

import matplotlib
# Scripts need no display: use the file-only "Agg" backend. Inside Jupyter we keep the
# inline backend, otherwise the notebook's own plt.show() charts would not appear.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve, accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

from src import config

COLORS = {"logistic_regression": "#2f6fb3", "random_forest": "#c46a12", "baseline": "#8b98a6"}
LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest"}


def _save(fig, name: str):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)  # saved to file; callers display the PNG, so avoid a duplicate inline copy
    return path


# ---------------------------------------------------------------------------
# CW Q5.1 · Metrics  and  CW Q5.5 · cost-based decision threshold
# ---------------------------------------------------------------------------
def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "brier": brier_score_loss(y_true, proba),
        "threshold": threshold,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "expected_cost_gbp": int(fn * config.COST_FALSE_NEGATIVE + fp * config.COST_FALSE_POSITIVE),
    }


def cost_curve(y_true, proba, thresholds=None) -> pd.DataFrame:
    """Expected business cost at each candidate threshold."""
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.05, 0.96, 0.01), 2)
    y_true = np.asarray(y_true)
    rows = []
    for t in thresholds:
        pred = proba >= t
        fn = int(((~pred) & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        rows.append({"threshold": t, "fn": fn, "fp": fp,
                     "cost": fn * config.COST_FALSE_NEGATIVE + fp * config.COST_FALSE_POSITIVE,
                     "recall": recall_score(y_true, pred),
                     "precision": precision_score(y_true, pred, zero_division=0)})
    return pd.DataFrame(rows)


def choose_threshold(y_true, proba) -> tuple[float, pd.DataFrame]:
    """Pick the threshold with the lowest expected cost (FN = GBP 2,500, FP = GBP 250)."""
    curve = cost_curve(y_true, proba)
    best = curve.loc[curve["cost"].idxmin(), "threshold"]
    return float(best), curve


# ---------------------------------------------------------------------------
# CW Q5.3 · Visualise results
# ---------------------------------------------------------------------------
def plot_roc(y_true, probas: dict, name="roc_curve.png"):
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, p in probas.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, color=COLORS.get(model), lw=2,
                label=f"{LABELS.get(model, model)} (AUC = {roc_auc_score(y_true, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=COLORS["baseline"], label="Random guess (0.500)")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)",
           title="ROC curve - test set")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    return _save(fig, name)


def plot_pr(y_true, probas: dict, name="precision_recall_curve.png"):
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_true, p)
        ax.plot(rec, prec, color=COLORS.get(model), lw=2,
                label=f"{LABELS.get(model, model)} (AP = {average_precision_score(y_true, p):.3f})")
    base = np.mean(y_true)
    ax.axhline(base, ls="--", color=COLORS["baseline"], label=f"No-skill ({base:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve - test set",
           ylim=(0, 1.02))
    ax.legend(loc="upper right"); ax.grid(alpha=0.3)
    return _save(fig, name)


def plot_confusion(y_true, proba, threshold, title, name="confusion_matrix.png"):
    pred = (proba >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ConfusionMatrixDisplay(confusion_matrix(y_true, pred),
                           display_labels=["No incident", "Incident"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=",")
    ax.grid(False)
    ax.set_title(f"{title}\n(threshold = {threshold:.2f})")
    return _save(fig, name)


def plot_calibration(y_true, probas: dict, name="calibration_curve.png"):
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, p in probas.items():
        frac, mean = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, "o-", color=COLORS.get(model), label=LABELS.get(model, model))
    ax.plot([0, 1], [0, 1], "--", color=COLORS["baseline"], label="Perfectly calibrated")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed incident rate",
           title="Calibration (reliability) curve")
    ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, name)


def plot_learning_curve(estimator, X, y, title, name="learning_curve.png"):
    sizes, train_s, val_s = learning_curve(
        estimator, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=config.RANDOM_STATE),
        scoring="average_precision", train_sizes=np.linspace(0.1, 1.0, 5), n_jobs=1,
    )
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for s, lab, c in [(train_s, "Training", "#2e8b57"), (val_s, "Cross-validation", "#c46a12")]:
        ax.plot(sizes, s.mean(1), "o-", color=c, label=lab)
        ax.fill_between(sizes, s.mean(1) - s.std(1), s.mean(1) + s.std(1), color=c, alpha=0.15)
    ax.set(xlabel="Training rows", ylabel="PR-AUC", title=f"Learning curve - {title}")
    ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, name), pd.DataFrame({"train_size": sizes, "train": train_s.mean(1),
                                           "cv": val_s.mean(1)})


def plot_cost_curve(curve: pd.DataFrame, chosen: float, name="threshold_cost_curve.png"):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(curve["threshold"], curve["cost"] / 1e6, color="#c0392b", lw=2)
    ax.axvline(chosen, ls="--", color="#17212b")
    ax.annotate(f"chosen = {chosen:.2f}", (chosen, curve["cost"].min() / 1e6),
                xytext=(10, 25), textcoords="offset points")
    ax.axvline(0.5, ls=":", color=COLORS["baseline"])
    ax.text(0.51, ax.get_ylim()[1] * 0.95, "default 0.5", color=COLORS["baseline"], va="top")
    ax.set(xlabel="Decision threshold", ylabel="Expected cost (GBP millions)",
           title="Business cost vs threshold (out-of-fold, training data)")
    ax.grid(alpha=0.3)
    return _save(fig, name)


# CW Q5.5 · Interpretation: permutation feature importance
def feature_importance(pipeline, X, y, n_repeats=5, top=15) -> pd.DataFrame:
    """Permutation importance on the ORIGINAL columns (drop in PR-AUC when shuffled)."""
    r = permutation_importance(pipeline, X, y, scoring="average_precision",
                               n_repeats=n_repeats, random_state=config.RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({"feature": X.columns, "importance": r.importances_mean,
                        "std": r.importances_std}).sort_values("importance", ascending=False)
    return imp.head(top).reset_index(drop=True)


def plot_importance(imp: pd.DataFrame, name="feature_importance.png"):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    d = imp.iloc[::-1]
    ax.barh(d["feature"], d["importance"], xerr=d["std"], color="#c46a12")
    ax.set(xlabel="Drop in PR-AUC when the feature is shuffled",
           title="Permutation feature importance (test set)")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, name)


# ---------------------------------------------------------------------------
# CW Q6.1 · Bias / fairness: performance per group
# ---------------------------------------------------------------------------
def group_metrics(X, y_true, proba, threshold, group_col: str) -> pd.DataFrame:
    """Per-group performance: does the model work equally well for every station / time?"""
    df = pd.DataFrame({"group": X[group_col].values, "y": np.asarray(y_true), "p": proba})
    df["pred"] = (df["p"] >= threshold).astype(int)
    rows = []
    for g, d in df.groupby("group"):
        rows.append({
            group_col: g, "n_rows": len(d), "share_of_data": len(d) / len(df),
            "actual_incident_rate": d["y"].mean(), "flagged_rate": d["pred"].mean(),
            "recall": recall_score(d["y"], d["pred"]) if d["y"].sum() else np.nan,
            "precision": precision_score(d["y"], d["pred"], zero_division=0),
        })
    return pd.DataFrame(rows).sort_values("n_rows", ascending=False).reset_index(drop=True)


def plot_group_recall(gm: pd.DataFrame, group_col: str, overall_recall: float, name: str):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    d = gm.sort_values("recall")
    ax.barh(d[group_col].astype(str), d["recall"], color="#6b48b8")
    ax.axvline(overall_recall, ls="--", color="#17212b", label=f"overall recall {overall_recall:.2f}")
    ax.set(xlabel="Recall (share of real incidents caught)", title=f"Recall by {group_col}",
           xlim=(0, 1))
    ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.3)
    return _save(fig, name)
