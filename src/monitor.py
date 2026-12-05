"""
monitor.py - Monitoring the deployed model (data drift, prediction drift, performance).

Covers coursework Q5.7 "Monitor the deployed model":
    * psi()                    -> Population Stability Index for one feature
    * drift_report()           -> PSI for every monitored feature vs the training data
    * monitor_batch()          -> drift + prediction rate + (if labels known) recall / PR-AUC
    * simulate_monitoring()    -> replays unseen test data in time-ordered batches, plus
                                  one deliberately shifted batch, and raises alerts
    * monitor_prediction_log() -> same drift checks on the requests logged by the API

Run from the project root:   python -m src.monitor

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import json

import sys

import joblib
import matplotlib
if "ipykernel" not in sys.modules:  # file-only backend for scripts; keep Jupyter's inline one
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score

from src import config

MONITORED_NUMERIC = ["dwell_time", "on_train_bookings", "off_train_bookings", "temp",
                     "humidity", "wind_speed", "rain_1h", "location_hour"]
MONITORED_CATEGORICAL = ["location", "weather_main", "train_route_id", "location_part_of_day"]
MONTH_NUM = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}


# ---------------------------------------------------------------------------
# CW Q5.7 · Data drift: Population Stability Index (PSI)
# ---------------------------------------------------------------------------
def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index.

    PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%)
    < 0.10 stable | 0.10-0.20 moderate shift | > 0.20 significant shift.
    Numeric features are binned by the reference deciles; categoricals use their levels.
    """
    eps = 1e-4
    ref, cur = reference.dropna(), current.dropna()
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    if pd.api.types.is_numeric_dtype(ref):
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:  # almost constant feature (e.g. rain mostly 0)
            edges = np.unique(np.concatenate([[-np.inf], edges, [np.inf]]))
        edges[0], edges[-1] = -np.inf, np.inf
        ref_pct = pd.cut(ref, edges).value_counts(normalize=True, sort=False)
        cur_pct = pd.cut(cur, edges).value_counts(normalize=True, sort=False)
    else:
        levels = sorted(set(ref.unique()) | set(cur.unique()))
        ref_pct = ref.value_counts(normalize=True).reindex(levels, fill_value=0)
        cur_pct = cur.value_counts(normalize=True).reindex(levels, fill_value=0)
    ref_pct, cur_pct = ref_pct.values + eps, cur_pct.values + eps
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in MONITORED_NUMERIC + MONITORED_CATEGORICAL:
        if col in reference and col in current:
            v = psi(reference[col], current[col])
            status = "ALERT" if v > config.PSI_ALERT else "watch" if v > config.PSI_WARN else "stable"
            rows.append({"feature": col, "psi": round(v, 4), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# CW Q5.7 · Batch monitoring: drift, prediction rate, performance, alerts
# ---------------------------------------------------------------------------
def load_model_and_meta(version: str | None = None):
    version = version or (config.MODELS_DIR / "LATEST").read_text().strip()
    model = joblib.load(config.MODELS_DIR / f"tnr_model_v{version}.joblib")
    meta = json.loads((config.MODELS_DIR / f"metadata_v{version}.json").read_text())
    return model, meta


def monitor_batch(name, batch_X, batch_y, reference_X, model, meta) -> tuple[dict, pd.DataFrame]:
    threshold = meta["threshold"]
    proba = model.predict_proba(batch_X)[:, 1]
    pred = (proba >= threshold).astype(int)
    drift = drift_report(reference_X, batch_X)
    summary = {
        "batch": name, "rows": len(batch_X),
        "max_psi": drift["psi"].max(),
        "features_alert": ", ".join(drift.loc[drift.status == "ALERT", "feature"]) or "-",
        "flagged_rate": pred.mean(),
        "actual_rate": float(np.mean(batch_y)) if batch_y is not None else np.nan,
        "recall": recall_score(batch_y, pred) if batch_y is not None else np.nan,
        "pr_auc": average_precision_score(batch_y, proba) if batch_y is not None else np.nan,
    }
    reasons = []
    if summary["max_psi"] > config.PSI_ALERT:
        reasons.append(f"data drift (PSI {summary['max_psi']:.2f} > {config.PSI_ALERT})")
    test_recall = meta["test_metrics"]["recall"]
    if batch_y is not None and summary["recall"] < test_recall - config.RECALL_DROP_ALERT:
        reasons.append(f"recall {summary['recall']:.2f} < test {test_recall:.2f} - "
                       f"{config.RECALL_DROP_ALERT:.2f}")
    summary["alert"] = "; ".join(reasons) if reasons else "OK"
    return summary, drift


def make_shifted_batch(X: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """A deliberately drifted batch: a hot, wet period with much heavier passenger loads
    (e.g. a major event). Used to prove the alerting actually fires."""
    rng = np.random.default_rng(seed)
    X = X.copy()
    X["temp"] = X["temp"] + 8
    X["temp_min"] = X["temp_min"] + 8
    X["temp_max"] = X["temp_max"] + 8
    X["feels_like"] = X["feels_like"] + 8
    X["on_train_bookings"] = (X["on_train_bookings"] * 1.8).round()
    X["rain_1h"] = X["rain_1h"] + rng.exponential(1.5, len(X)).round(2)
    X["weather_main"] = np.where(rng.random(len(X)) < 0.6, "Rain", X["weather_main"])
    return X


def simulate_monitoring(X_train, X_test, y_test, model=None, meta=None, save=True):
    """Replay the unseen test set in four time-ordered half-year batches, then one
    synthetic drifted batch. Reference = the training data the model learned from."""
    if model is None:
        model, meta = load_model_and_meta()
    period = X_test["year"].astype(str) + np.where(
        X_test["month"].map(MONTH_NUM) <= 6, "-H1", "-H2")
    summaries, drifts = [], {}
    for p in sorted(period.unique()):
        m = period == p
        s, d = monitor_batch(p, X_test[m], y_test[m], X_train, model, meta)
        summaries.append(s); drifts[p] = d
    m = period == sorted(period.unique())[-1]
    shifted = make_shifted_batch(X_test[m])
    s, d = monitor_batch("simulated drift", shifted, y_test[m], X_train, model, meta)
    summaries.append(s); drifts["simulated drift"] = d
    summary = pd.DataFrame(summaries)
    if save:
        summary.to_csv(config.REPORTS_DIR / "monitoring_summary.csv", index=False)
        pd.concat({k: v for k, v in drifts.items()}, names=["batch"]).to_csv(
            config.REPORTS_DIR / "monitoring_psi_by_feature.csv")
        plot_monitoring(summary, drifts)
    return summary, drifts


def plot_monitoring(summary: pd.DataFrame, drifts: dict):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    colors = ["#c0392b" if v > config.PSI_ALERT else "#c46a12" if v > config.PSI_WARN
              else "#2e8b57" for v in summary["max_psi"]]
    ax.bar(summary["batch"], summary["max_psi"], color=colors)
    ax.axhline(config.PSI_WARN, ls=":", color="#c46a12", label="watch (0.10)")
    ax.axhline(config.PSI_ALERT, ls="--", color="#c0392b", label="alert (0.20)")
    ax.set(title="Largest feature PSI per batch", ylabel="PSI")
    ax.legend(); ax.tick_params(axis="x", rotation=20)
    ax = axes[1]
    ax.plot(summary["batch"], summary["recall"], "o-", color="#6b48b8", label="recall")
    ax.plot(summary["batch"], summary["pr_auc"], "s-", color="#2f6fb3", label="PR-AUC")
    ax.plot(summary["batch"], summary["flagged_rate"], "^-", color="#8b98a6", label="% flagged")
    ax.set(title="Model performance per batch", ylim=(0, 1))
    ax.legend(); ax.tick_params(axis="x", rotation=20); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "monitoring_dashboard.png", dpi=130, bbox_inches="tight")
    plt.close(fig)  # the notebook shows the saved PNG instead


def monitor_prediction_log(reference_X: pd.DataFrame) -> pd.DataFrame | None:
    """Drift check on what the live API actually received (logs/predictions.csv)."""
    if not config.PREDICTION_LOG.exists():
        print("No prediction log yet - call the API first.")
        return None
    log = pd.read_csv(config.PREDICTION_LOG)
    print(f"{len(log)} logged predictions, {log['is_incident'].mean():.1%} flagged as incidents")
    return drift_report(reference_X, log)


if __name__ == "__main__":
    from src.data import clean_data, load_data, split_data
    X_tr, X_te, y_tr, y_te = split_data(clean_data(load_data()))
    summary, _ = simulate_monitoring(X_tr, X_te, y_te)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    live = monitor_prediction_log(X_tr)
    if live is not None:
        print(live.to_string(index=False))
