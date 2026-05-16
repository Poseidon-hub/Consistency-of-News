from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.negative_sampler import build_negative_pairs
from src.split_utils import make_article_level_split, save_splits
from src.utils import save_dataframe, serialize_categories, write_json


PAIR_COLUMNS = [
    "pair_id",
    "title_article_id",
    "text_article_id",
    "title",
    "text",
    "label",
    "negative_type",
    "title_categories",
    "text_categories",
    "title_source_url",
    "text_source_url",
    "tfidf_similarity",
    "overlap_score",
]


def _article_text(article: dict[str, Any]) -> str:
    return str(article.get("intro_text") or article.get("clean_text") or article.get("text") or "")


def _tokens(value: str) -> set[str]:
    import re

    return {token for token in re.findall(r"(?u)\b\w+\b", str(value).lower().replace("ё", "е")) if len(token) > 2}


def _overlap_score(title: str, text: str) -> float:
    title_terms = _tokens(title)
    text_terms = _tokens(text)
    if not title_terms:
        return 0.0
    return len(title_terms & text_terms) / len(title_terms)


def build_positive_pairs(articles: list[dict]) -> pd.DataFrame:
    rows = []
    for i, article in enumerate(articles):
        article_id = str(article.get("article_id", i))
        title = str(article.get("title", "")).strip()
        text = _article_text(article).strip()
        if not title or not text:
            continue
        rows.append(
            {
                "pair_id": f"pos_{article_id}",
                "title_article_id": article_id,
                "text_article_id": article_id,
                "title": title,
                "text": text,
                "label": 1,
                "negative_type": "positive",
                "title_categories": serialize_categories(article.get("categories", [])),
                "text_categories": serialize_categories(article.get("categories", [])),
                "title_source_url": article.get("source_url", ""),
                "text_source_url": article.get("source_url", ""),
                "tfidf_similarity": 1.0,
                "overlap_score": _overlap_score(title, text),
            }
        )
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def build_pairs_dataset(
    articles: list[dict],
    negatives_per_positive: int = config.NEGATIVES_PER_POSITIVE,
    negative_strategy: str = "mixed",
    random_seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    positive_df = build_positive_pairs(articles)
    negative_df = build_negative_pairs(
        articles,
        negatives_per_positive=negatives_per_positive,
        strategy=negative_strategy,
        random_seed=random_seed,
    )
    full_df = pd.concat([positive_df, negative_df], ignore_index=True)
    if not full_df.empty:
        full_df = full_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    return full_df[PAIR_COLUMNS]


def _dataset_meta(
    dataset_source: str,
    articles: list[dict],
    pairs_df: pd.DataFrame,
    dump_path: Path | None,
    max_articles: int | None,
) -> dict[str, Any]:
    return {
        "dataset_source": dataset_source,
        "dump_path": str(dump_path) if dump_path is not None else None,
        "max_articles": max_articles,
        "articles_count": len(articles),
        "pairs_count": int(len(pairs_df)),
        "positive_count": int((pairs_df["label"].astype(int) == 1).sum()),
        "negative_count": int((pairs_df["label"].astype(int) == 0).sum()),
        "negative_types": pairs_df["negative_type"].astype(str).value_counts().to_dict(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def build_and_save_dataset(
    articles: list[dict],
    output_dir: Path = config.PROCESSED_DATA_DIR,
    negatives_per_positive: int = config.NEGATIVES_PER_POSITIVE,
    negative_strategy: str = "mixed",
    random_seed: int = config.RANDOM_SEED,
    dataset_source: str = "sample_synthetic",
    dump_path: Path | None = None,
    max_articles: int | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs_df = build_pairs_dataset(
        articles,
        negatives_per_positive=negatives_per_positive,
        negative_strategy=negative_strategy,
        random_seed=random_seed,
    )
    if pairs_df.empty:
        raise ValueError("No pairs were built. Check source articles and cleaning thresholds.")

    full_pairs_path = output_dir / "full_pairs.csv"
    save_dataframe(pairs_df, full_pairs_path)

    train_df, valid_df, test_df = make_article_level_split(
        pairs_df,
        test_size=config.TEST_SIZE,
        valid_size=config.VALID_SIZE,
        random_seed=random_seed,
    )
    split_paths = save_splits(train_df, valid_df, test_df, output_dir)

    meta = _dataset_meta(dataset_source, articles, pairs_df, dump_path, max_articles)
    write_json(meta, output_dir / "dataset_meta.json")

    return {
        "articles_count": len(articles),
        "pairs_df": pairs_df,
        "train_df": train_df,
        "valid_df": valid_df,
        "test_df": test_df,
        "dataset_meta": meta,
        "full_pairs_path": full_pairs_path,
        **split_paths,
    }
