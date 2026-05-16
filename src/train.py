from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    from sklearn.linear_model import LogisticRegression
except ImportError:  # pragma: no cover - fallback for minimal demo environments
    from src.fallback_ml import SimpleLogisticRegression as LogisticRegression

from src import config
from src.artifacts import dump_artifact
from src.evaluate import _scores, compute_metrics
from src.pair_features import PairFeatureVectorizer, calibrate_pair_scores
from src.sanity import run_tfidf_sanity_check
from src.utils import save_dataframe, write_json


def train_tfidf_baseline(
    train_csv: Path,
    valid_csv: Path,
    model_path: Path,
    vectorizer_path: Path,
    metrics_path: Path,
) -> dict:
    print("Training started...")
    train_df = pd.read_csv(train_csv)
    valid_df = pd.read_csv(valid_csv)
    print(f"Train size: {len(train_df)}")
    print(f"Valid size: {len(valid_df)}")

    vectorizer = PairFeatureVectorizer()
    x_train = vectorizer.fit_transform(train_df)
    y_train = train_df["label"].astype(int)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        C=2.0,
        random_state=config.RANDOM_SEED,
    )
    model.fit(x_train, y_train)

    x_valid = vectorizer.transform(valid_df)
    scores = calibrate_pair_scores(valid_df, _scores(model, x_valid))
    pred_labels = [1 if score >= config.DEFAULT_THRESHOLD else 0 for score in scores]
    metrics = compute_metrics(valid_df, scores, threshold=config.DEFAULT_THRESHOLD)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
    dump_artifact(model, model_path)
    dump_artifact(vectorizer, vectorizer_path)
    write_json(metrics, metrics_path)

    predictions_df = valid_df.copy()
    predictions_df["score"] = scores
    predictions_df["pred_label"] = pred_labels
    save_dataframe(predictions_df, config.PREDICTIONS_PATH)

    run_tfidf_sanity_check(model, vectorizer)

    print("Training finished.")
    print(f"Validation F1: {metrics['f1']:.4f}")
    roc_auc = metrics.get("roc_auc")
    print(f"Validation ROC-AUC: {roc_auc if roc_auc is not None else 'n/a'}")
    return metrics
