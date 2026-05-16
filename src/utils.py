from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src import config


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_sample_articles(path: Path | None = None) -> list[dict[str, Any]]:
    sample_path = path or (config.SAMPLE_DATA_DIR / "sample_articles.json")
    return read_json(sample_path)


def serialize_categories(categories: Any) -> str:
    if categories is None:
        values: list[str] = []
    elif isinstance(categories, str):
        return categories
    else:
        values = [str(item) for item in categories if str(item).strip()]
    return json.dumps(values, ensure_ascii=False)


def deserialize_categories(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item).strip()]
    except json.JSONDecodeError:
        pass
    return [part.strip() for part in value.split("|") if part.strip()]


def ensure_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        if col not in df.columns:
            df[col] = ""
    return df


def make_pair_texts(df: pd.DataFrame) -> list[str]:
    titles = df["title"].fillna("").astype(str)
    texts = df["text"].fillna("").astype(str)
    return [f"ЗАГОЛОВОК: {title}\nТЕКСТ: {text}" for title, text in zip(titles, texts)]


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
