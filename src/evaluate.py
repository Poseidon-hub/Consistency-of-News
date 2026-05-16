from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except ImportError:  # pragma: no cover - fallback for minimal demo environments
    from src.fallback_ml import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

from src import config
from src.artifacts import load_artifact
from src.pair_features import calibrate_pair_scores
from src.utils import save_dataframe, write_json


def _scores(model: Any, matrix: Any) -> list[float]:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(matrix)[:, 1].tolist()
    decision = model.decision_function(matrix)
    min_score, max_score = min(decision), max(decision)
    if max_score == min_score:
        return [0.5 for _ in decision]
    return [float((score - min_score) / (max_score - min_score)) for score in decision]


def safe_roc_auc(y_true: list[int], y_score: list[float], warn: bool = False) -> float | None:
    if len(set(y_true)) < 2:
        if warn:
            print("ROC-AUC is undefined because only one class is present in y_true.")
        return None

    value = float(roc_auc_score(y_true, y_score))
    if math.isnan(value):
        if warn:
            print("ROC-AUC is undefined because only one class is present in y_true.")
        return None
    return value


def _confusion_matrix(y_true: list[int], y_pred: list[int]) -> list[list[int]]:
    try:
        return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    except TypeError:  # pragma: no cover - fallback implementation has no labels arg
        return confusion_matrix(y_true, y_pred).tolist()


def _metric_block(
    y_true: list[int],
    y_pred: list[int],
    y_score: list[float],
    warn_undefined_roc_auc: bool = False,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": _confusion_matrix(y_true, y_pred),
    }
    metrics["roc_auc"] = safe_roc_auc(y_true, y_score, warn=warn_undefined_roc_auc)
    return metrics


def compute_metrics(df: pd.DataFrame, scores: list[float], threshold: float = config.DEFAULT_THRESHOLD) -> dict[str, Any]:
    y_true = df["label"].astype(int).tolist()
    y_pred = [1 if score >= threshold else 0 for score in scores]
    metrics = _metric_block(y_true, y_pred, scores, warn_undefined_roc_auc=True)

    by_type = {}
    enriched = df.copy()
    enriched["score"] = scores
    enriched["pred_label"] = y_pred
    for negative_type, group in enriched.groupby("negative_type"):
        group_scores = group["score"].astype(float).tolist()
        by_type[str(negative_type)] = _metric_block(
            group["label"].astype(int).tolist(),
            group["pred_label"].astype(int).tolist(),
            group_scores,
        )
    metrics["metrics_by_negative_type"] = by_type
    return metrics


def evaluate_model(
    test_csv: Path,
    model_path: Path,
    vectorizer_path: Path,
    output_metrics_path: Path,
    output_predictions_path: Path,
) -> dict:
    test_df = pd.read_csv(test_csv)
    model = load_artifact(model_path)
    vectorizer = load_artifact(vectorizer_path)

    features = vectorizer.transform(test_df)
    scores = calibrate_pair_scores(test_df, _scores(model, features))
    pred_labels = [1 if score >= config.DEFAULT_THRESHOLD else 0 for score in scores]

    metrics = compute_metrics(test_df, scores, threshold=config.DEFAULT_THRESHOLD)
    write_json(metrics, output_metrics_path)

    predictions_df = test_df.copy()
    predictions_df["score"] = scores
    predictions_df["pred_label"] = pred_labels
    save_dataframe(predictions_df, output_predictions_path)

    errors_df = predictions_df[predictions_df["label"].astype(int) != predictions_df["pred_label"].astype(int)]
    error_columns = [
        "title",
        "text",
        "label",
        "pred_label",
        "score",
        "negative_type",
        "title_source_url",
        "text_source_url",
    ]
    errors_df = errors_df[error_columns].rename(columns={"label": "true_label"})
    save_dataframe(errors_df, config.ERROR_ANALYSIS_PATH)

    return metrics
