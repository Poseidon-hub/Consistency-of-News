from __future__ import annotations

import random
import re
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
except ImportError:  # pragma: no cover - fallback for minimal demo environments
    from src.fallback_ml import SimpleTfidfVectorizer as TfidfVectorizer

    NearestNeighbors = None

from src import config
from src.utils import serialize_categories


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

NEGATIVE_TYPES = [
    "random_negative",
    "same_category_negative",
    "tfidf_hard_negative",
    "entity_overlap_negative",
]

CITY_TERMS = {
    "москва",
    "москве",
    "московский",
    "санкт-петербург",
    "петербург",
    "петербурге",
    "казань",
    "казани",
    "сочи",
    "екатеринбург",
    "новосибирск",
    "нижний",
    "новгород",
    "ростов",
    "самара",
    "омск",
    "уфа",
    "пермь",
    "краснодар",
    "воронеж",
}


def _article_text(article: dict[str, Any]) -> str:
    return str(article.get("intro_text") or article.get("clean_text") or article.get("text") or "")


def _categories(article: dict[str, Any]) -> set[str]:
    return {str(item).lower() for item in article.get("categories", []) if str(item).strip()}


def _tokens(value: str) -> list[str]:
    return re.findall(r"(?u)\b[\w-]+\b", str(value).lower().replace("ё", "е"))


def _overlap_score(title: str, text: str) -> float:
    title_terms = {token for token in _tokens(title) if len(token) > 2}
    text_terms = {token for token in _tokens(text) if len(token) > 2}
    if not title_terms:
        return 0.0
    return len(title_terms & text_terms) / len(title_terms)


def _entities(article: dict[str, Any]) -> set[str]:
    text = f"{article.get('title', '')} {_article_text(article)}"
    lowered_tokens = set(_tokens(text))
    city_hits = lowered_tokens & CITY_TERMS
    proper_names = {
        match.group(0).lower().replace("ё", "е")
        for match in re.finditer(r"(?u)\b[А-ЯЁ][а-яё]{3,}(?:-[А-ЯЁ][а-яё]{2,})?\b", text)
    }
    keywords = {token for token in lowered_tokens if len(token) >= 7}
    return city_hits | proper_names | set(list(keywords)[:30])


def _valid_articles(articles: list[dict]) -> list[dict]:
    return [
        article
        for article in articles
        if str(article.get("article_id", "")).strip()
        and str(article.get("title", "")).strip()
        and _article_text(article).strip()
    ]


def _similarity(matrix: Any, i: int, j: int) -> float:
    value = matrix[i].multiply(matrix[j]).sum()
    return float(value)


def _row(
    title_article: dict[str, Any],
    text_article: dict[str, Any],
    pair_id: str,
    negative_type: str,
    tfidf_similarity: float,
) -> dict:
    title = str(title_article.get("title", ""))
    text = _article_text(text_article)
    return {
        "pair_id": pair_id,
        "title_article_id": str(title_article.get("article_id")),
        "text_article_id": str(text_article.get("article_id")),
        "title": title,
        "text": text,
        "label": 0,
        "negative_type": negative_type,
        "title_categories": serialize_categories(title_article.get("categories", [])),
        "text_categories": serialize_categories(text_article.get("categories", [])),
        "title_source_url": title_article.get("source_url", ""),
        "text_source_url": text_article.get("source_url", ""),
        "tfidf_similarity": float(tfidf_similarity),
        "overlap_score": _overlap_score(title, text),
    }


def _random_other(indexes: list[int], source_index: int, rng: random.Random) -> int | None:
    candidates = [idx for idx in indexes if idx != source_index]
    return rng.choice(candidates) if candidates else None


def _build_context(valid_articles: list[dict]) -> dict[str, Any]:
    corpus = [_article_text(article) for article in valid_articles]
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        max_features=50000,
        norm="l2",
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(corpus)

    hard_neighbors: list[list[int]] = [[] for _ in valid_articles]
    if NearestNeighbors is not None and len(valid_articles) > 1:
        n_neighbors = min(config.HARD_NEGATIVE_TOP_K + 1, len(valid_articles))
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
        nn.fit(matrix)
        _, indices = nn.kneighbors(matrix)
        for i, row in enumerate(indices):
            hard_neighbors[i] = [int(idx) for idx in row if int(idx) != i]
    else:  # pragma: no cover - used only without sklearn
        dense = matrix @ matrix.T
        for i in range(len(valid_articles)):
            values = np.asarray(dense[i]).reshape(-1)
            hard_neighbors[i] = [int(idx) for idx in values.argsort()[::-1].tolist() if int(idx) != i]

    category_index: dict[str, list[int]] = {}
    entity_index: dict[str, list[int]] = {}
    article_categories = []
    article_entities = []
    for idx, article in enumerate(valid_articles):
        categories = _categories(article)
        entities = _entities(article)
        article_categories.append(categories)
        article_entities.append(entities)
        for category in categories:
            category_index.setdefault(category, []).append(idx)
        for entity in entities:
            entity_index.setdefault(entity, []).append(idx)

    return {
        "matrix": matrix,
        "hard_neighbors": hard_neighbors,
        "category_index": category_index,
        "entity_index": entity_index,
        "article_categories": article_categories,
        "article_entities": article_entities,
    }


def _candidate_for_type(
    negative_type: str,
    source_index: int,
    valid_articles: list[dict],
    context: dict[str, Any],
    rng: random.Random,
) -> int | None:
    all_indexes = list(range(len(valid_articles)))

    if negative_type == "tfidf_hard_negative":
        candidates = context["hard_neighbors"][source_index][: config.HARD_NEGATIVE_TOP_K]
        return rng.choice(candidates) if candidates else _random_other(all_indexes, source_index, rng)

    if negative_type == "same_category_negative":
        candidates: set[int] = set()
        for category in context["article_categories"][source_index]:
            candidates.update(context["category_index"].get(category, []))
        candidates.discard(source_index)
        return rng.choice(sorted(candidates)) if candidates else _random_other(all_indexes, source_index, rng)

    if negative_type == "entity_overlap_negative":
        candidates: set[int] = set()
        for entity in context["article_entities"][source_index]:
            candidates.update(context["entity_index"].get(entity, []))
        candidates.discard(source_index)
        return rng.choice(sorted(candidates)) if candidates else _random_other(all_indexes, source_index, rng)

    return _random_other(all_indexes, source_index, rng)


def build_negative_pairs(
    articles: list[dict],
    negatives_per_positive: int = config.NEGATIVES_PER_POSITIVE,
    strategy: str = "mixed",
    random_seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    valid_articles = _valid_articles(articles)
    target_count = max(0, len(valid_articles) * max(0, negatives_per_positive))
    if target_count == 0 or len(valid_articles) < 2:
        return pd.DataFrame([], columns=PAIR_COLUMNS)

    rng = random.Random(random_seed)
    context = _build_context(valid_articles)
    rows = []

    strategy = strategy.lower()
    if strategy == "random":
        negative_types = ["random_negative"]
    elif strategy in {"same_category", "category"}:
        negative_types = ["same_category_negative"]
    elif strategy in {"tfidf", "hard", "tfidf_hard"}:
        negative_types = ["tfidf_hard_negative"]
    elif strategy in {"entity", "entity_overlap"}:
        negative_types = ["entity_overlap_negative"]
    else:
        negative_types = NEGATIVE_TYPES

    for row_index in range(target_count):
        source_index = row_index % len(valid_articles)
        negative_type = negative_types[row_index % len(negative_types)]
        target_index = _candidate_for_type(negative_type, source_index, valid_articles, context, rng)
        if target_index is None or target_index == source_index:
            continue
        similarity = _similarity(context["matrix"], source_index, target_index)
        rows.append(
            _row(
                valid_articles[source_index],
                valid_articles[target_index],
                f"neg_{negative_type}_{row_index}",
                negative_type,
                similarity,
            )
        )

    return pd.DataFrame(rows, columns=PAIR_COLUMNS)
