"""
Shared configuration: paths, constants, CV strategy.
"""

import os
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

# ── path ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def _resolve_titanic_csv(filename, env_var):
    env_value = os.environ.get(env_var)
    candidates = []
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.extend(
        [
            DATA_DIR / "also" / filename,
            DATA_DIR / filename,
            Path("/Volumes/shared/a-titanic/data") / filename,
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    # Keep the original default for error messages if nothing exists.
    return DATA_DIR / "also" / filename


TRAIN_CSV = _resolve_titanic_csv("train.csv", "TITANIC_TRAIN_CSV")
TEST_CSV = _resolve_titanic_csv("test.csv", "TITANIC_TEST_CSV")

# ── const ──
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_DROP_CHI2 = 7
VARIANCE_THRESHOLD = 0.01

# ── cv ──
CV_STRATEGY = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
# CV_STRATEGY = StratifiedKFold(n_splits=5, shuffle=False, random_state=RANDOM_STATE)
"""
fin
"""
