from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from typing import Iterable

import numpy as np
import pandas as pd


class SimpleTfidfVectorizer:
    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        max_features: int | None = None,
        sublinear_tf: bool = True,
    ) -> None:
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.vocabulary_: dict[str, int] = {}
        self.idf_: np.ndarray | None = None

    def _tokens(self, text: str) -> list[str]:
        words = re.findall(r"(?u)\b\w+\b", text.lower())
        ngrams = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            for i in range(0, max(0, len(words) - n + 1)):
                ngrams.append(" ".join(words[i : i + n]))
        return ngrams

    def fit(self, texts: Iterable[str]) -> "SimpleTfidfVectorizer":
        texts = list(texts)
        doc_freq: Counter[str] = Counter()
        for text in texts:
            doc_freq.update(set(self._tokens(text)))

        terms = [term for term, df in doc_freq.items() if df >= self.min_df]
        terms.sort(key=lambda term: (-doc_freq[term], term))
        if self.max_features is not None:
            terms = terms[: self.max_features]
        self.vocabulary_ = {term: i for i, term in enumerate(terms)}
        n_docs = max(1, len(texts))
        self.idf_ = np.array(
            [math.log((1 + n_docs) / (1 + doc_freq[term])) + 1.0 for term in terms],
            dtype=float,
        )
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        if self.idf_ is None:
            raise ValueError("Vectorizer is not fitted.")
        texts = list(texts)
        matrix = np.zeros((len(texts), len(self.vocabulary_)), dtype=float)
        for row, text in enumerate(texts):
            counts = Counter(token for token in self._tokens(text) if token in self.vocabulary_)
            for token, count in counts.items():
                col = self.vocabulary_[token]
                tf = 1.0 + math.log(count) if self.sublinear_tf and count > 0 else float(count)
                matrix[row, col] = tf * self.idf_[col]
        norms = np.linalg.norm(matrix, axis=1)
        norms[norms == 0] = 1.0
        return matrix / norms[:, None]

    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)


class SimpleLogisticRegression:
    def __init__(self, class_weight: str | None = None, max_iter: int = 1000, random_state: int | None = None) -> None:
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.random_state = random_state
        self.negative_centroid_: np.ndarray | None = None
        self.positive_centroid_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: Iterable[int]) -> "SimpleLogisticRegression":
        labels = np.array(list(y), dtype=int)
        if len(set(labels.tolist())) < 2:
            raise ValueError("SimpleLogisticRegression needs both classes.")
        self.negative_centroid_ = x[labels == 0].mean(axis=0)
        self.positive_centroid_ = x[labels == 1].mean(axis=0)
        return self

    def _decision(self, x: np.ndarray) -> np.ndarray:
        if self.negative_centroid_ is None or self.positive_centroid_ is None:
            raise ValueError("Model is not fitted.")
        pos = x @ self.positive_centroid_.T
        neg = x @ self.negative_centroid_.T
        return np.asarray(pos - neg).reshape(-1)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        decision = self._decision(x)
        probs = 1.0 / (1.0 + np.exp(-5.0 * decision))
        return np.vstack([1.0 - probs, probs]).T

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return self._decision(x)


def cosine_similarity(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1.0
    normalized = matrix / norms[:, None]
    return normalized @ normalized.T


def train_test_split(
    data,
    test_size: float,
    random_state: int,
    stratify=None,
):
    rng = random.Random(random_state)
    if isinstance(data, pd.DataFrame):
        indexes = data.index.tolist()
        if stratify is not None:
            groups = defaultdict(list)
            for idx, label in zip(indexes, stratify.tolist()):
                groups[label].append(idx)
            test_indexes = []
            train_indexes = []
            for group_indexes in groups.values():
                rng.shuffle(group_indexes)
                n_test = max(1, int(round(len(group_indexes) * test_size)))
                test_indexes.extend(group_indexes[:n_test])
                train_indexes.extend(group_indexes[n_test:])
        else:
            rng.shuffle(indexes)
            n_test = max(1, int(round(len(indexes) * test_size)))
            test_indexes = indexes[:n_test]
            train_indexes = indexes[n_test:]
        return data.loc[train_indexes], data.loc[test_indexes]

    items = list(data)
    rng.shuffle(items)
    n_test = max(1, int(round(len(items) * test_size)))
    return items[n_test:], items[:n_test]


def accuracy_score(y_true: list[int], y_pred: list[int]) -> float:
    return sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))


def precision_score(y_true: list[int], y_pred: list[int], zero_division: int = 0) -> float:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    denom = tp + fp
    return zero_division if denom == 0 else tp / denom


def recall_score(y_true: list[int], y_pred: list[int], zero_division: int = 0) -> float:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    denom = tp + fn
    return zero_division if denom == 0 else tp / denom


def f1_score(y_true: list[int], y_pred: list[int], zero_division: int = 0) -> float:
    precision = precision_score(y_true, y_pred, zero_division)
    recall = recall_score(y_true, y_pred, zero_division)
    denom = precision + recall
    return zero_division if denom == 0 else 2 * precision * recall / denom


def confusion_matrix(y_true: list[int], y_pred: list[int]) -> np.ndarray:
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def roc_auc_score(y_true: list[int], y_score: list[float]) -> float:
    positives = [(score, label) for score, label in zip(y_score, y_true) if label == 1]
    negatives = [(score, label) for score, label in zip(y_score, y_true) if label == 0]
    if not positives or not negatives:
        raise ValueError("ROC-AUC is undefined with one class.")
    wins = 0.0
    total = 0
    for pos_score, _ in positives:
        for neg_score, _ in negatives:
            total += 1
            if pos_score > neg_score:
                wins += 1.0
            elif pos_score == neg_score:
                wins += 0.5
    return wins / total
