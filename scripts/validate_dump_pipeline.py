from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import config
from src.sanity import assert_sanity_not_in_splits


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate RuWikinews dump pipeline")
    parser.add_argument("--dump", type=Path, default=config.DEFAULT_DUMP_PATH)
    parser.add_argument("--max-articles", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    dump_path = args.dump

    if not dump_path.exists():
        print(f"SKIPPED: Дамп Викиновостей не найден: {dump_path}")
        return 0

    completed = subprocess.run(
        [
            sys.executable,
            "main.py",
            "--pipeline-only",
            "--data-source",
            "dump",
            "--dump",
            str(dump_path),
            "--max-articles",
            str(args.max_articles),
            "--model",
            "tfidf",
            "--force-rebuild",
        ],
        cwd=ROOT_DIR,
    )
    if completed.returncode != 0:
        return _fail("dump pipeline command failed")

    dataset_meta = _load_json(config.DATASET_META_PATH)
    if dataset_meta.get("dataset_source") != "ruwikinews_dump":
        return _fail("dataset_meta.json must contain dataset_source=ruwikinews_dump")
    if args.max_articles >= 1000 and int(dataset_meta.get("articles_count", 0)) < 500:
        return _fail("articles_count must be at least 500 when max_articles >= 1000")

    full_pairs_path = config.PROCESSED_DATA_DIR / "full_pairs.csv"
    full_pairs = pd.read_csv(full_pairs_path)
    if set(full_pairs["label"].astype(int).unique()) != {0, 1}:
        return _fail("full_pairs.csv must contain both labels")

    negative_types = set(full_pairs["negative_type"].astype(str))
    required_types = {
        "random_negative",
        "same_category_negative",
        "tfidf_hard_negative",
        "entity_overlap_negative",
    }
    if not required_types.issubset(negative_types):
        return _fail(f"full_pairs.csv is missing negative types: {sorted(required_types - negative_types)}")

    if full_pairs["title_source_url"].astype(str).eq("sample").any():
        return _fail("title_source_url must not be sample in dump mode")
    if not full_pairs["title_source_url"].astype(str).str.contains("ru.wikinews.org", regex=False).any():
        return _fail("title_source_url must contain ru.wikinews.org")

    train_path = config.PROCESSED_DATA_DIR / "train.csv"
    valid_path = config.PROCESSED_DATA_DIR / "valid.csv"
    test_path = config.PROCESSED_DATA_DIR / "test.csv"
    try:
        assert_sanity_not_in_splits([train_path, valid_path, test_path])
    except ValueError as exc:
        return _fail(str(exc))

    for path in [config.TEST_METRICS_PATH, config.SANITY_PREDICTIONS_PATH, config.MODEL_META_PATH]:
        if not path.exists():
            return _fail(f"Missing required file: {path.relative_to(ROOT_DIR)}")

    model_meta = _load_json(config.MODEL_META_PATH)
    if model_meta.get("dataset_source") != "ruwikinews_dump":
        return _fail("model_meta.json must contain dataset_source=ruwikinews_dump")

    sanity_predictions = _load_json(config.SANITY_PREDICTIONS_PATH)
    by_id = {item["id"]: item for item in sanity_predictions}
    if float(by_id["metro_match"]["score"]) <= float(by_id["metro_gamer_mismatch"]["score"]):
        return _fail("metro_match score must be greater than metro_gamer_mismatch score")

    print("DUMP PIPELINE VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
