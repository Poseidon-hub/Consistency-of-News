from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

try:
    import joblib
except ImportError:  # pragma: no cover - used only when joblib is unavailable
    joblib = None


def dump_artifact(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if joblib is not None:
        joblib.dump(obj, path)
        return
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_artifact(path: Path) -> Any:
    if joblib is not None:
        return joblib.load(path)
    with path.open("rb") as f:
        return pickle.load(f)
