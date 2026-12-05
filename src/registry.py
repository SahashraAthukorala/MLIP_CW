"""
registry.py - A minimal file-based model registry (the hand-over between training and production).

Training (notebook 02) SAVES versioned models with train.save_artefacts(..., promote=False) and
then PROMOTES only the best one. Production (notebook 03, app/api.py, src/monitor.py) only
ever LOADS whichever version models/LATEST points to.

    models/tnr_model_v<version>.joblib   fitted scikit-learn pipeline
    models/metadata_v<version>.json      threshold, metrics, parameters, data hash, library versions
    models/LATEST                        the version currently served

    list_versions()  -> table of every saved version and its key metrics (live one marked)
    live_version()   -> the version in models/LATEST
    load(version)    -> (model, metadata) for a version (default: the live one)
    promote(version) -> make a version live; returns the previous one so it can be rolled back

Coursework questions: Q4.6 versioning & artefacts (save, list, load, promote, roll back);
the API (Q5.6) and monitoring (Q5.7) load the version in models/LATEST through this module.

Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import json

import joblib
import pandas as pd

from src import config

def _latest_file():
    return config.MODELS_DIR / "LATEST"


def _paths(version: str):
    return (config.MODELS_DIR / f"tnr_model_v{version}.joblib",
            config.MODELS_DIR / f"metadata_v{version}.json")


def live_version() -> str:
    return _latest_file().read_text().strip()


def read_metadata(version: str) -> dict:
    return json.loads(_paths(version)[1].read_text())


def load(version: str | None = None):
    """Return (fitted pipeline, metadata dict) for a version; default = the live one."""
    version = version or live_version()
    model_path, _ = _paths(version)
    return joblib.load(model_path), read_metadata(version)


def list_versions() -> pd.DataFrame:
    """One row per saved version, newest first, with the numbers needed to choose between them."""
    live = live_version() if _latest_file().exists() else None
    rows = []
    for meta_path in config.MODELS_DIR.glob("metadata_v*.json"):
        m = json.loads(meta_path.read_text())
        v = m["model_version"]
        model_path, _ = _paths(v)
        t = m.get("test_metrics", {})
        rows.append({
            "version": v, "live": "★" if v == live else "", "model": m.get("model_name"),
            "created_utc": m.get("created_utc"), "threshold": m.get("threshold"),
            "cv_pr_auc": m.get("cv_metrics", {}).get("cv_pr_auc_mean"),
            "test_pr_auc": t.get("pr_auc"), "test_recall": t.get("recall"),
            "test_precision": t.get("precision"), "test_cost_gbp": t.get("expected_cost_gbp"),
            "file_mb": round(model_path.stat().st_size / 1e6, 1) if model_path.exists() else None,
        })
    order = lambda s: s.map(lambda v: tuple(int(x) for x in v.split(".")))  # noqa: E731
    return pd.DataFrame(rows).sort_values("version", key=order, ascending=False).reset_index(drop=True)


# CW Q4.6 · Promotion and rollback
def promote(version: str) -> str | None:
    """Point models/LATEST at `version` after checking its files exist and fit the API contract.
    Returns the previously live version (use it to roll back)."""
    model_path, meta_path = _paths(version)
    missing = [p.name for p in (model_path, meta_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Cannot promote {version}: missing {missing}")
    meta = read_metadata(version)
    if meta.get("input_columns") != config.MODEL_INPUT_COLUMNS:
        raise ValueError(f"Cannot promote {version}: its input columns differ from the API schema")
    previous = live_version() if _latest_file().exists() else None
    _latest_file().write_text(version)
    return previous
