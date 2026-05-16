from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


PROJECT_NAME = "RuNews Headline Consistency"

ROOT_DIR = Path(__file__).resolve().parents[1]

# Основные директории проекта.
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
SAMPLE_DATA_DIR = ROOT_DIR / "data" / "sample"
SANITY_DATA_DIR = ROOT_DIR / "data" / "sanity"
MODELS_DIR = ROOT_DIR / "models"
TRANSFORMER_MODEL_DIR = MODELS_DIR / "transformer"
REPORTS_DIR = ROOT_DIR / "reports"
LOGS_DIR = ROOT_DIR / "logs"

# Официальный дамп Wikimedia для русских Викиновостей.
DEFAULT_DUMP_URL = (
    "https://dumps.wikimedia.org/ruwikinews/latest/"
    "ruwikinews-latest-pages-articles.xml.bz2"
)
DEFAULT_DUMP_PATH = RAW_DATA_DIR / "ruwikinews-latest-pages-articles.xml.bz2"


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


RUN_FAST_TEST = _env_flag("RUN_FAST_TEST", False)
USE_SAMPLE_DATA = _env_flag("USE_SAMPLE_DATA", False)

# Минимальная длина статьи после очистки. Для demo/smoke можно уменьшать.
MIN_TEXT_CHARS = 80 if RUN_FAST_TEST else 300

# Максимальная длина текста одной статьи, чтобы baseline быстро обучался на CPU.
MAX_TEXT_CHARS = 4000

# Лимит статей по умолчанию; переменная MAX_ARTICLES удобна для быстрых прогонов.
MAX_ARTICLES_DEFAULT = _env_int("MAX_ARTICLES", 200 if RUN_FAST_TEST else None)

# Параметры воспроизводимости и разбиения.
RANDOM_SEED = 42
TEST_SIZE = 0.2
VALID_SIZE = 0.2

# Параметры генерации отрицательных примеров.
NEGATIVES_PER_POSITIVE = 2
HARD_NEGATIVE_TOP_K = 10
USE_TFIDF_HARD_NEGATIVES = True

# Пути к артефактам модели и отчетам.
MODEL_PATH = MODELS_DIR / "tfidf_logreg.joblib"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.joblib"
MODEL_META_PATH = MODELS_DIR / "model_meta.json"
DATASET_META_PATH = PROCESSED_DATA_DIR / "dataset_meta.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"
PREDICTIONS_PATH = REPORTS_DIR / "valid_predictions.csv"
TEST_METRICS_PATH = REPORTS_DIR / "test_metrics.json"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"
ERROR_ANALYSIS_PATH = REPORTS_DIR / "error_analysis.csv"
EXPERIMENT_REPORT_PATH = REPORTS_DIR / "experiment_report.md"
DEMO_PREDICTIONS_PATH = REPORTS_DIR / "demo_predictions.json"
SANITY_PAIRS_PATH = SANITY_DATA_DIR / "sanity_pairs.json"
SANITY_PREDICTIONS_PATH = REPORTS_DIR / "sanity_predictions.json"

# Порог решения MATCH/MISMATCH.
DEFAULT_THRESHOLD = 0.5


def ensure_project_dirs() -> None:
    for path in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SAMPLE_DATA_DIR,
        SANITY_DATA_DIR,
        MODELS_DIR,
        TRANSFORMER_MODEL_DIR,
        REPORTS_DIR,
        LOGS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
