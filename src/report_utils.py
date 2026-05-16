from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.pair_features import FEATURE_NAMES
from src.utils import read_json


def _format_metrics(metrics: dict[str, Any]) -> str:
    lines = []
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        value = metrics.get(key)
        if isinstance(value, float):
            lines.append(f"- {key}: {value:.4f}")
        else:
            lines.append(f"- {key}: {value}")
    if "confusion_matrix" in metrics:
        lines.append(f"- confusion_matrix: {metrics['confusion_matrix']}")
    return "\n".join(lines)


def _format_predictions(predictions: list[dict[str, Any]]) -> str:
    if not predictions:
        return "Файл sanity_predictions.json отсутствует или пуст."

    lines = []
    for item in predictions:
        lines.append(
            f"- {item['id']}: score={float(item['score']):.3f}, "
            f"prediction={item['prediction']}, expected={item['expected']}, passed={item['passed']}"
        )
    return "\n".join(lines)


def generate_experiment_report(
    articles_count: int,
    pairs_df: pd.DataFrame,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    valid_metrics_path: Path = config.METRICS_PATH,
    test_metrics_path: Path = config.TEST_METRICS_PATH,
    sanity_predictions_path: Path = config.SANITY_PREDICTIONS_PATH,
    dataset_meta_path: Path = config.DATASET_META_PATH,
    model_meta_path: Path = config.MODEL_META_PATH,
    output_path: Path = config.EXPERIMENT_REPORT_PATH,
) -> Path:
    valid_metrics = read_json(valid_metrics_path) if valid_metrics_path.exists() else {}
    test_metrics = read_json(test_metrics_path) if test_metrics_path.exists() else {}
    sanity_predictions = read_json(sanity_predictions_path) if sanity_predictions_path.exists() else []
    dataset_meta = read_json(dataset_meta_path) if dataset_meta_path.exists() else {}
    model_meta = read_json(model_meta_path) if model_meta_path.exists() else {}

    negative_count = int((pairs_df["label"].astype(int) == 0).sum())
    positive_count = int((pairs_df["label"].astype(int) == 1).sum())
    negative_type_counts = pairs_df["negative_type"].value_counts().to_dict()
    errors = pd.read_csv(config.ERROR_ANALYSIS_PATH).head(5) if config.ERROR_ANALYSIS_PATH.exists() else pd.DataFrame()

    lines = [
        "# Experiment Report",
        "",
        "## Dataset",
        f"- Dataset source: {dataset_meta.get('dataset_source', 'unknown')}",
        f"- Dump path: {dataset_meta.get('dump_path')}",
        f"- Parsed articles: {dataset_meta.get('articles_count', articles_count)}",
        f"- Full pairs: {len(pairs_df)}",
        f"- Positive pairs: {positive_count}",
        f"- Negative pairs: {negative_count}",
        "- Negative types:",
    ]
    for key, value in negative_type_counts.items():
        lines.append(f"  - {key}: {value}")

    lines.extend(
        [
            "",
            "## Split",
            f"- train: {len(train_df)}",
            f"- valid: {len(valid_df)}",
            f"- test: {len(test_df)}",
            "",
            "## Model",
            f"- Model type: {model_meta.get('model_type', 'tfidf')}",
            "- TF-IDF word ngrams 1-2 + char_wb ngrams 3-5",
            "- Pair features: " + ", ".join(FEATURE_NAMES),
            "- LogisticRegression(class_weight='balanced', max_iter=2000, C=2.0)",
            "",
            "## Score Interpretation",
            "Score is an estimated probability that the headline matches the text. It is not model accuracy and not a factual truth guarantee.",
            "",
            "## Validation metrics",
            _format_metrics(valid_metrics),
            "",
            "## Test metrics",
            _format_metrics(test_metrics),
            "",
            "## Sanity check",
            _format_predictions(sanity_predictions),
            "",
            "## Metrics by negative_type",
        ]
    )

    by_type = test_metrics.get("metrics_by_negative_type", {}) if isinstance(test_metrics, dict) else {}
    for negative_type, metrics in by_type.items():
        lines.append(f"### {negative_type}")
        lines.append(_format_metrics(metrics))

    lines.extend(["", "## Error analysis examples"])
    if errors.empty:
        lines.append("No test split errors found or error_analysis.csv is missing.")
    else:
        for _, row in errors.iterrows():
            lines.append(
                f"- true={row['true_label']}, pred={row['pred_label']}, "
                f"score={row['score']:.3f}, type={row['negative_type']}: {row['title']}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
