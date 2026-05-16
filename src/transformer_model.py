from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.evaluate import compute_metrics
from src.utils import save_dataframe, write_json


TRANSFORMER_DEPENDENCY_MESSAGE = """Transformer dependencies are not installed.
Install:
pip install torch transformers datasets accelerate"""


def _import_transformer_stack():
    try:
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover - depends on optional packages
        raise RuntimeError(TRANSFORMER_DEPENDENCY_MESSAGE) from exc
    return torch, Dataset, AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments


def transformer_model_exists(model_dir: Path = config.TRANSFORMER_MODEL_DIR) -> bool:
    return (model_dir / "config.json").exists()


def _pair_texts(df: pd.DataFrame) -> list[str]:
    titles = df["title"].fillna("").astype(str)
    texts = df["text"].fillna("").astype(str)
    return [f"{title} [SEP] {text}" for title, text in zip(titles, texts)]


def train_transformer_classifier(
    train_csv: Path,
    valid_csv: Path,
    model_dir: Path = config.TRANSFORMER_MODEL_DIR,
    base_model: str = "cointegrated/rubert-tiny2",
) -> dict[str, Any]:
    torch, Dataset, AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments = _import_transformer_stack()

    train_df = pd.read_csv(train_csv)
    valid_df = pd.read_csv(valid_csv)
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    def make_dataset(df: pd.DataFrame):
        data = {"text": _pair_texts(df), "labels": df["label"].astype(int).tolist()}
        dataset = Dataset.from_dict(data)

        def tokenize(batch):
            return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=256)

        return dataset.map(tokenize, batched=True).remove_columns(["text"])

    train_dataset = make_dataset(train_df)
    valid_dataset = make_dataset(valid_df)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Transformer device: {device}")

    args = TrainingArguments(
        output_dir=str(model_dir),
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        learning_rate=2e-5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to=[],
    )

    def compute(eval_pred):
        logits, labels = eval_pred
        probs = _softmax(logits)[:, 1].tolist()
        return compute_metrics(pd.DataFrame({"label": labels, "negative_type": ["all"] * len(labels)}), probs)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute,
    )
    trainer.train()
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    return {"base_model": base_model, "device": device}


def _softmax(logits: Any) -> np.ndarray:
    values = np.asarray(logits, dtype=float)
    values = values - values.max(axis=1, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=1, keepdims=True)


def predict_transformer_scores(df: pd.DataFrame, model_dir: Path = config.TRANSFORMER_MODEL_DIR) -> list[float]:
    torch, _, AutoModelForSequenceClassification, AutoTokenizer, _, _ = _import_transformer_stack()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    scores = []
    texts = _pair_texts(df)
    for start in range(0, len(texts), 16):
        batch_texts = texts[start : start + 16]
        encoded = tokenizer(batch_texts, truncation=True, padding=True, max_length=256, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits.detach().cpu().numpy()
        scores.extend(_softmax(logits)[:, 1].tolist())
    return [float(score) for score in scores]


def evaluate_transformer_model(
    test_csv: Path,
    output_metrics_path: Path,
    output_predictions_path: Path,
    model_dir: Path = config.TRANSFORMER_MODEL_DIR,
) -> dict[str, Any]:
    test_df = pd.read_csv(test_csv)
    scores = predict_transformer_scores(test_df, model_dir=model_dir)
    pred_labels = [1 if score >= config.DEFAULT_THRESHOLD else 0 for score in scores]
    metrics = compute_metrics(test_df, scores, threshold=config.DEFAULT_THRESHOLD)
    write_json(metrics, output_metrics_path)

    predictions_df = test_df.copy()
    predictions_df["score"] = scores
    predictions_df["pred_label"] = pred_labels
    save_dataframe(predictions_df, output_predictions_path)
    return metrics
