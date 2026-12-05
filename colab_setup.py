"""
colab_setup.py - Helper for running the three notebooks on Google Colab (not used locally).

Colab gives every notebook its own temporary machine, so the project folder lives in Google Drive and
each notebook:
  1. prepare(): copies the project from Drive to the machine's fast local disk (/content/MLIP_CW),
     installs the pinned library versions from requirements-colab.txt and moves into the project folder.
     The first time on a new machine it restarts the Python session after installing; just choose
     Runtime > Run all again.
  2. save(): copies the results (processed data, models, reports, MLflow runs, logs) back to Drive,
     where the next notebook picks them up.

Add as the FIRST cell of each notebook in Colab:
    from google.colab import drive; drive.mount("/content/drive")
    import sys; sys.path.insert(0, "/content/drive/MyDrive/MLIP_CW")
    import colab_setup; colab_setup.prepare()
and as the LAST cell:
    colab_setup.save()

See docs/Colab_Guide.md for the full step-by-step guide.
Developed with AI assistance (Claude, Anthropic) - see README "Academic integrity".
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

DRIVE_DIR = Path("/content/drive/MyDrive/MLIP_CW")   # the project folder in Google Drive
LOCAL_DIR = Path("/content/MLIP_CW")                 # working copy on the Colab machine
# Versions that must match the laptop, otherwise saved models will not load there
PINS = {"numpy": "2.5.5", "pandas": "3.1.2", "scikit-learn": "1.9.1"}
SKIP = shutil.ignore_patterns(".venv", ".git", "__pycache__", "*.pyc", ".ipynb_checkpoints")
RESULTS = ["data/processed", "models", "reports", "logs", "mlruns", "mlflow.db"]


def _pins_installed() -> bool:
    try:
        return all(version(pkg) == v for pkg, v in PINS.items())
    except PackageNotFoundError:
        return False


def prepare(drive_dir: Path | str = DRIVE_DIR, local_dir: Path | str = LOCAL_DIR) -> Path:
    """Copy the project to local disk, install pinned libraries (restarting once), cd into it."""
    drive_dir, local_dir = Path(drive_dir), Path(local_dir)
    if not (drive_dir / "src" / "config.py").exists():
        raise FileNotFoundError(f"Project not found at {drive_dir}. In Google Drive the folder must be "
                                f"My Drive/MLIP_CW and contain src/, notebooks/, data/ ...")
    if sys.version_info < (3, 12):
        raise RuntimeError(f"Python {sys.version.split()[0]} is too old for the pinned libraries "
                           f"(numpy 2.5.5 needs 3.12+). See 'Troubleshooting' in docs/Colab_Guide.md.")
    shutil.copytree(drive_dir, local_dir, ignore=SKIP, dirs_exist_ok=True)
    os.chdir(local_dir)
    if not _pins_installed():
        print("Installing the pinned libraries from requirements-colab.txt (about 2-3 minutes) ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
        print("Installed. The session now restarts: when it has reconnected, choose Runtime > Run all again.")
        sys.stdout.flush()
        os.kill(os.getpid(), 9)          # restart so the new numpy/pandas/scikit-learn are the ones imported
    print(f"Python {sys.version.split()[0]} | " + " | ".join(f"{p} {version(p)}" for p in PINS))
    print(f"Working in {local_dir}  (copy results back to Drive with colab_setup.save())")
    return local_dir


def save(drive_dir: Path | str = DRIVE_DIR, local_dir: Path | str = LOCAL_DIR) -> None:
    """Copy this notebook's results from the Colab machine back to the project folder in Drive."""
    drive_dir, local_dir = Path(drive_dir), Path(local_dir)
    for rel in RESULTS:
        src, dst = local_dir / rel, drive_dir / rel
        if not src.exists():
            continue
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        print(f"saved to Drive: {rel}")
    print("Done. The next notebook will find these files in Google Drive.")
