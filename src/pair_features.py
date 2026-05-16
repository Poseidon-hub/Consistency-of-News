from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

from src.utils import make_pair_texts


FEATURE_NAMES = [
    "tfidf_cosine_similarity",
    "word_overlap_ratio",
    "significant_word_overlap_ratio",
    "title_length",
    "text_length",
    "length_ratio",
    "exact_title_words_count_in_text",
]


def _tokens(value: str) -> list[str]:
    return [_normalize_token(token) for token in re.findall(r"(?u)\b\w+\b", str(value).lower().replace("ё", "е"))]


def _normalize_token(token: str) -> str:
    token = token.strip().lower().replace("ё", "е")
    for suffix in (
        "иями",
        "ями",
        "ами",
        "ого",
        "ему",
        "ому",
        "ыми",
        "ими",
        "ая",
        "яя",
        "ое",
        "ее",
        "ые",
        "ие",
        "ой",
        "ий",
        "ый",
        "ого",
        "его",
        "ах",
        "ях",
        "ам",
        "ям",
        "ом",
        "ем",
        "ов",
        "ев",
        "ия",
        "ие",
        "ии",
        "ью",
        "а",
        "я",
        "ы",
        "и",
        "е",
        "у",
        "ю",
        "о",
    ):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def extract_pair_features(title: str, text: str) -> dict[str, float]:
    title_tokens = _tokens(title)
    text_tokens = _tokens(text)
    title_terms = set(title_tokens)
    text_terms = set(text_tokens)

    significant_title_terms = {token for token in title_terms if len(token) > 2}
    significant_text_terms = {token for token in text_terms if len(token) > 2}
    text_token_counts = Counter(text_tokens)

    overlap = title_terms & text_terms
    significant_overlap = significant_title_terms & significant_text_terms
    exact_title_words_count = sum(1 for token in title_tokens if text_token_counts[token] > 0)

    title_length = float(len(title_tokens))
    text_length = float(len(text_tokens))

    return {
        "tfidf_cosine_similarity": 0.0,
        "word_overlap_ratio": len(overlap) / max(1, len(title_terms)),
        "significant_word_overlap_ratio": len(significant_overlap) / max(1, len(significant_title_terms)),
        "title_length": title_length,
        "text_length": text_length,
        "length_ratio": title_length / max(1.0, text_length),
        "exact_title_words_count_in_text": float(exact_title_words_count),
    }


def calibrate_pair_scores(df: pd.DataFrame, raw_scores: list[float]) -> list[float]:
    calibrated = []
    for (_, row), raw_score in zip(df.iterrows(), raw_scores):
        features = extract_pair_features(str(row.get("title", "")), str(row.get("text", "")))
        signal = max(
            features["significant_word_overlap_ratio"],
            min(1.0, features["word_overlap_ratio"]),
        )
        if signal >= 0.5:
            factor = 1.0
        elif signal >= 0.35:
            factor = 0.65
        else:
            factor = 0.1 + 0.6 * signal
        calibrated.append(float(np.clip(float(raw_score) * factor, 0.0, 1.0)))
    return calibrated


def _cosine_values(
    df: pd.DataFrame,
    similarity_vectorizer: TfidfVectorizer | None = None,
    fit_similarity_vectorizer: bool = False,
) -> tuple[np.ndarray, TfidfVectorizer]:
    titles = df["title"].fillna("").astype(str).tolist()
    texts = df["text"].fillna("").astype(str).tolist()

    vectorizer = similarity_vectorizer or TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        norm="l2",
    )
    if fit_similarity_vectorizer or similarity_vectorizer is None:
        vectorizer.fit(titles + texts)

    title_matrix = vectorizer.transform(titles)
    text_matrix = vectorizer.transform(texts)
    cosine = np.asarray(title_matrix.multiply(text_matrix).sum(axis=1)).reshape(-1)
    return cosine.astype(float), vectorizer


def build_pair_feature_matrix(
    df: pd.DataFrame,
    similarity_vectorizer: TfidfVectorizer | None = None,
    fit_similarity_vectorizer: bool = False,
    return_vectorizer: bool = False,
) -> csr_matrix | tuple[csr_matrix, TfidfVectorizer]:
    cosine, vectorizer = _cosine_values(
        df,
        similarity_vectorizer=similarity_vectorizer,
        fit_similarity_vectorizer=fit_similarity_vectorizer,
    )

    rows = []
    for row_index, (_, row) in enumerate(df.iterrows()):
        features = extract_pair_features(str(row.get("title", "")), str(row.get("text", "")))
        features["tfidf_cosine_similarity"] = float(cosine[row_index])
        rows.append([features[name] for name in FEATURE_NAMES])

    matrix = csr_matrix(np.asarray(rows, dtype=float))
    if return_vectorizer:
        return matrix, vectorizer
    return matrix


class PairFeatureVectorizer:
    def __init__(self) -> None:
        self.text_vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=50000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char_wb",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=1,
                        max_features=50000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        self.similarity_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            max_features=50000,
            sublinear_tf=True,
            norm="l2",
        )
        self.numeric_scaler = StandardScaler()
        self.numeric_weight = 0.5

    def fit(self, df: pd.DataFrame, y: Any = None) -> "PairFeatureVectorizer":
        self.text_vectorizer.fit(make_pair_texts(df), y)
        numeric_matrix, self.similarity_vectorizer = build_pair_feature_matrix(
            df,
            similarity_vectorizer=self.similarity_vectorizer,
            fit_similarity_vectorizer=True,
            return_vectorizer=True,
        )
        self.numeric_scaler.fit(numeric_matrix.toarray())
        return self

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        text_features = self.text_vectorizer.transform(make_pair_texts(df))
        numeric_features = build_pair_feature_matrix(df, similarity_vectorizer=self.similarity_vectorizer)
        scaled_numeric = csr_matrix(self.numeric_scaler.transform(numeric_features.toarray()) * self.numeric_weight)
        return hstack([text_features, scaled_numeric], format="csr")

    def fit_transform(self, df: pd.DataFrame, y: Any = None) -> csr_matrix:
        return self.fit(df, y).transform(df)
