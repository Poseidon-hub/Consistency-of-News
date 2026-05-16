from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.artifacts import load_artifact
from src.evaluate import _scores
from src.pair_features import calibrate_pair_scores
from src.transformer_model import predict_transformer_scores, transformer_model_exists
from src.utils import read_json


def load_model_metadata(path: Path = config.MODEL_META_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    return read_json(path)


def load_artifacts(model_path: Path = config.MODEL_PATH, vectorizer_path: Path = config.VECTORIZER_PATH) -> tuple[Any, Any]:
    if not Path(model_path).exists() or not Path(vectorizer_path).exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python main.py --pipeline-only --data-source dump --model tfidf` first."
        )
    return load_artifact(model_path), load_artifact(vectorizer_path)


def _predict_tfidf_score(title: str, text: str, model_path: Path, vectorizer_path: Path) -> float:
    model, vectorizer = load_artifacts(model_path, vectorizer_path)
    df = pd.DataFrame([{"title": title, "text": text}])
    features = vectorizer.transform(df)
    return float(calibrate_pair_scores(df, _scores(model, features))[0])


def _resolve_model_type(model_type: str) -> str:
    if model_type != "auto":
        return model_type
    metadata = load_model_metadata()
    configured = metadata.get("model_type")
    if configured == "transformer" and transformer_model_exists():
        return "transformer"
    return "tfidf"


def predict_pair(
    title: str,
    text: str,
    threshold: float = config.DEFAULT_THRESHOLD,
    model_path: Path = config.MODEL_PATH,
    vectorizer_path: Path = config.VECTORIZER_PATH,
    model_type: str = "auto",
) -> dict:
    resolved_model_type = _resolve_model_type(model_type)
    if resolved_model_type == "transformer":
        if not transformer_model_exists():
            raise FileNotFoundError("Transformer model not found. Train it with `python main.py --model transformer`.")
        df = pd.DataFrame([{"title": title, "text": text}])
        score = float(predict_transformer_scores(df)[0])
    else:
        score = _predict_tfidf_score(title, text, model_path, vectorizer_path)

    return {
        "score": score,
        "prediction": "MATCH" if score >= threshold else "MISMATCH",
        "threshold": threshold,
        "model_type": resolved_model_type,
    }
