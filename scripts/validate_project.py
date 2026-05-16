from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import config
from src.predict import predict_pair
from src.sanity import assert_sanity_not_in_splits


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def _require_file(path: Path) -> int:
    if not path.exists():
        return _fail(f"Missing required file: {path.relative_to(ROOT_DIR)}")
    return 0


def _split_has_two_classes(path: Path) -> bool:
    df = pd.read_csv(path)
    return df["label"].astype(int).nunique() == 2


def main() -> int:
    completed = subprocess.run(
        [sys.executable, "main.py", "--pipeline-only", "--data-source", "sample", "--model", "tfidf"],
        cwd=ROOT_DIR,
    )
    if completed.returncode != 0:
        return _fail("python main.py --pipeline-only --data-source sample --model tfidf failed")

    full_pairs_path = config.PROCESSED_DATA_DIR / "full_pairs.csv"
    train_path = config.PROCESSED_DATA_DIR / "train.csv"
    valid_path = config.PROCESSED_DATA_DIR / "valid.csv"
    test_path = config.PROCESSED_DATA_DIR / "test.csv"

    for path in [full_pairs_path, train_path, valid_path, test_path, config.DATASET_META_PATH]:
        code = _require_file(path)
        if code != 0:
            return code

    with config.DATASET_META_PATH.open("r", encoding="utf-8") as f:
        dataset_meta = json.load(f)
    if dataset_meta.get("dataset_source") != "sample_synthetic":
        return _fail("dataset_meta.json must contain dataset_source=sample_synthetic in validate_project")

    full_pairs = pd.read_csv(full_pairs_path)
    if len(full_pairs) < 80:
        return _fail("full_pairs.csv must contain at least 80 rows")
    if set(full_pairs["label"].astype(int).unique()) != {0, 1}:
        return _fail("full_pairs.csv must contain label=0 and label=1")

    for split_name, path in [("train", train_path), ("valid", valid_path), ("test", test_path)]:
        if not _split_has_two_classes(path):
            return _fail(f"{split_name}.csv must contain both classes")

    for path in [
        config.MODEL_PATH,
        config.VECTORIZER_PATH,
        config.MODEL_META_PATH,
        config.TEST_METRICS_PATH,
        config.SANITY_PREDICTIONS_PATH,
        ROOT_DIR / "app" / "streamlit_app.py",
        ROOT_DIR / "scripts" / "run_app.py",
    ]:
        code = _require_file(path)
        if code != 0:
            return code

    with config.TEST_METRICS_PATH.open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"]:
        if key not in metrics:
            return _fail(f"test_metrics.json is missing key: {key}")

    with config.SANITY_PREDICTIONS_PATH.open("r", encoding="utf-8") as f:
        sanity_predictions = json.load(f)
    sanity_by_id = {item["id"]: item for item in sanity_predictions}
    if "metro_match" not in sanity_by_id or "metro_gamer_mismatch" not in sanity_by_id:
        return _fail("sanity_predictions.json must contain metro_match and metro_gamer_mismatch")
    if not float(sanity_by_id["metro_match"]["score"]) > float(sanity_by_id["metro_gamer_mismatch"]["score"]):
        return _fail("metro_match score must be greater than metro_gamer_mismatch score")

    try:
        assert_sanity_not_in_splits([train_path, valid_path, test_path])
    except ValueError as exc:
        return _fail(str(exc))

    result = predict_pair(
        "В Москве открылась новая станция метро",
        "В Москве состоялось открытие новой станции метро и началась посадка пассажиров.",
        model_type="tfidf",
    )
    if not 0.0 <= float(result["score"]) <= 1.0:
        return _fail(f"predict_pair returned score out of range: {result}")

    completed = subprocess.run([sys.executable, "main.py", "--check-ui"], cwd=ROOT_DIR)
    if completed.returncode != 0:
        return _fail("python main.py --check-ui failed")

    print("ALL VALIDATIONS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
