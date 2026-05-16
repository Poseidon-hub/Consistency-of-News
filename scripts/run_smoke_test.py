from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src import config
from src.cli import run_full_pipeline
from src.predict import predict_pair


def _clean_outputs() -> None:
    for path in [
        config.PROCESSED_DATA_DIR / "full_pairs.csv",
        config.PROCESSED_DATA_DIR / "train.csv",
        config.PROCESSED_DATA_DIR / "valid.csv",
        config.PROCESSED_DATA_DIR / "test.csv",
        config.MODEL_PATH,
        config.VECTORIZER_PATH,
        config.METRICS_PATH,
        config.PREDICTIONS_PATH,
        config.TEST_METRICS_PATH,
        config.TEST_PREDICTIONS_PATH,
        config.ERROR_ANALYSIS_PATH,
        config.EXPERIMENT_REPORT_PATH,
    ]:
        if path.exists():
            for _ in range(5):
                try:
                    path.unlink()
                    break
                except PermissionError:
                    time.sleep(0.2)
            else:
                raise


def _assert_exists(path: Path) -> None:
    if not path.exists():
        raise AssertionError(f"Expected artifact not found: {path}")


def main() -> int:
    config.ensure_project_dirs()
    _clean_outputs()
    run_full_pipeline(use_sample=True, rebuild_dataset=True)

    for path in [
        config.PROCESSED_DATA_DIR / "train.csv",
        config.PROCESSED_DATA_DIR / "valid.csv",
        config.PROCESSED_DATA_DIR / "test.csv",
        config.MODEL_PATH,
        config.VECTORIZER_PATH,
        config.TEST_METRICS_PATH,
    ]:
        _assert_exists(path)

    result = predict_pair(
        "В Москве открылась новая станция метро",
        "В Москве состоялось открытие новой станции метро.",
    )
    if not 0.0 <= result["score"] <= 1.0:
        raise AssertionError(f"Score out of range: {result}")

    full_pairs = pd.read_csv(config.PROCESSED_DATA_DIR / "full_pairs.csv")
    labels = set(full_pairs["label"].astype(int).tolist())
    if labels != {0, 1}:
        raise AssertionError(f"Expected labels 0 and 1, got {labels}")

    negative_types = set(full_pairs["negative_type"].astype(str).tolist())
    if not ({"tfidf_hard_negative", "same_category_negative"} & negative_types):
        raise AssertionError(f"Expected hard/category negatives, got {negative_types}")

    print("Smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
