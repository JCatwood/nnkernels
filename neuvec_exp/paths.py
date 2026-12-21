"""Filesystem locations used by the experiments.

All paths are resolved relative to the repository root (the folder that
contains ``neuvec_exp/``), so scripts work from any working directory.
Set ``NEUVEC_DATA_DIR`` or ``NEUVEC_RESULTS_DIR`` to relocate them.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("NEUVEC_DATA_DIR", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("NEUVEC_RESULTS_DIR", REPO_ROOT / "results"))
RUNS_DIR = RESULTS_DIR / "runs"
