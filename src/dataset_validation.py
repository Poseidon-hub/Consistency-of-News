from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {"title", "text", "label"}
MIN_ROWS = {
    "train": 20,
    "valid": 10,
    "test": 10,
}


def _has_empty_title_or_text(df: pd.DataFrame) -> bool:
    for column in ["title", "text"]:
        values = df[column].fillna("").astype(str).str.strip()
        if values.eq("").any():
            return True
    return False


def _is_valid_split(path: Path, split_name: str) -> bool:
    if not path.exists():
        return False

    try:
        df = pd.read_csv(path)
    except Exception:
        return False

    if not REQUIRED_COLUMNS.issubset(df.columns):
        return False
    if len(df) < MIN_ROWS[split_name]:
        return False
    try:
        if df["label"].astype(int).nunique() < 2:
            return False
    except (TypeError, ValueError):
        return False
    if _has_empty_title_or_text(df):
        return False
    return True


def _is_valid_full_pairs(path: Path) -> bool:
    if not path.exists():
        return False

    try:
        df = pd.read_csv(path)
    except Exception:
        return False

    if not REQUIRED_COLUMNS.issubset(df.columns):
        return False
    try:
        if set(df["label"].astype(int).unique()) != {0, 1}:
            return False
    except (TypeError, ValueError):
        return False
    if _has_empty_title_or_text(df):
        return False
    return True


def validate_processed_dataset(train_csv: Path, valid_csv: Path, test_csv: Path) -> bool:
    split_paths = {
        "train": Path(train_csv),
        "valid": Path(valid_csv),
        "test": Path(test_csv),
    }

    for split_name, path in split_paths.items():
        if not _is_valid_split(path, split_name):
            return False

    full_pairs_csv = Path(train_csv).parent / "full_pairs.csv"
    return _is_valid_full_pairs(full_pairs_csv)
