from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.dataset_builder import build_and_save_dataset
from src.evaluate import evaluate_model
from src.predict import predict_pair
from src.report_utils import generate_experiment_report
from src.split_utils import print_split_label_distributions
from src.train import train_tfidf_baseline
from src.transformer_model import TRANSFORMER_DEPENDENCY_MESSAGE, evaluate_transformer_model, train_transformer_classifier
from src.utils import load_sample_articles, read_json, write_json
from src.wiki_dump_parser import parse_ruwikinews_dump


def _processed_paths() -> tuple[Path, Path, Path, Path]:
    return (
        config.PROCESSED_DATA_DIR / "full_pairs.csv",
        config.PROCESSED_DATA_DIR / "train.csv",
        config.PROCESSED_DATA_DIR / "valid.csv",
        config.PROCESSED_DATA_DIR / "test.csv",
    )


def remove_processed_dataset() -> None:
    for path in [* _processed_paths(), config.DATASET_META_PATH]:
        if path.exists():
            path.unlink()


def read_dataset_meta() -> dict[str, Any]:
    if not config.DATASET_META_PATH.exists():
        return {}
    return read_json(config.DATASET_META_PATH)


def processed_dataset_matches(
    data_source: str,
    dump_path: Path | None,
    max_articles: int | None,
) -> bool:
    meta = read_dataset_meta()
    if not meta:
        return False

    expected_source = "ruwikinews_dump" if data_source == "dump" else "sample_synthetic"
    if meta.get("dataset_source") != expected_source:
        return False
    if data_source == "dump":
        if str(meta.get("dump_path")) != str(dump_path):
            return False
        if meta.get("max_articles") != max_articles:
            return False

    return all(path.exists() for path in _processed_paths())


def build_dataset_from_source(
    data_source: str = "sample",
    dump_path: Path | None = None,
    max_articles: int | None = None,
) -> dict[str, Any]:
    config.ensure_project_dirs()
    if data_source == "sample":
        articles = load_sample_articles()
        dataset_source = "sample_synthetic"
        print(f"Loaded sample articles: {len(articles)}")
        source_dump_path = None
    elif data_source == "dump":
        path = dump_path or config.DEFAULT_DUMP_PATH
        if not path.exists():
            raise FileNotFoundError(f"Дамп Викиновостей не найден: {path}")
        articles = parse_ruwikinews_dump(
            path,
            max_articles=max_articles,
            min_text_chars=config.MIN_TEXT_CHARS,
        )
        dataset_source = "ruwikinews_dump"
        source_dump_path = path
    else:
        raise ValueError(f"Unknown data source: {data_source}")

    result = build_and_save_dataset(
        articles,
        dataset_source=dataset_source,
        dump_path=source_dump_path,
        max_articles=max_articles,
    )
    print(f"Saved full pairs: {result['full_pairs_path']}")
    print(f"Train/valid/test: {len(result['train_df'])}/{len(result['valid_df'])}/{len(result['test_df'])}")
    return result


def _load_existing_processed() -> dict[str, Any]:
    full_pairs_path, train_path, valid_path, test_path = _processed_paths()
    if not train_path.exists() or not valid_path.exists() or not test_path.exists():
        raise FileNotFoundError("Processed dataset not found. Rebuild the dataset first.")

    train_df = pd.read_csv(train_path)
    valid_df = pd.read_csv(valid_path)
    test_df = pd.read_csv(test_path)
    pairs_df = pd.read_csv(full_pairs_path)

    print_split_label_distributions(train_df, valid_df, test_df)
    article_ids = set(pairs_df["title_article_id"].astype(str)) | set(pairs_df["text_article_id"].astype(str))
    meta = read_dataset_meta()
    return {
        "articles_count": int(meta.get("articles_count", len(article_ids))),
        "pairs_df": pairs_df,
        "train_df": train_df,
        "valid_df": valid_df,
        "test_df": test_df,
        "dataset_meta": meta,
        "full_pairs_path": full_pairs_path,
        "train_path": train_path,
        "valid_path": valid_path,
        "test_path": test_path,
    }


def train_command(model_type: str = "tfidf") -> dict[str, Any]:
    if model_type == "tfidf":
        return train_tfidf_baseline(
            config.PROCESSED_DATA_DIR / "train.csv",
            config.PROCESSED_DATA_DIR / "valid.csv",
            config.MODEL_PATH,
            config.VECTORIZER_PATH,
            config.METRICS_PATH,
        )
    if model_type == "transformer":
        try:
            return train_transformer_classifier(
                config.PROCESSED_DATA_DIR / "train.csv",
                config.PROCESSED_DATA_DIR / "valid.csv",
            )
        except RuntimeError as exc:
            if str(exc).startswith("Transformer dependencies are not installed"):
                print(TRANSFORMER_DEPENDENCY_MESSAGE)
                raise SystemExit(1) from exc
            raise
    raise ValueError(f"Unknown model type: {model_type}")


def evaluate_command(model_type: str = "tfidf") -> dict[str, Any]:
    if model_type == "tfidf":
        metrics = evaluate_model(
            config.PROCESSED_DATA_DIR / "test.csv",
            config.MODEL_PATH,
            config.VECTORIZER_PATH,
            config.TEST_METRICS_PATH,
            config.TEST_PREDICTIONS_PATH,
        )
    elif model_type == "transformer":
        metrics = evaluate_transformer_model(
            config.PROCESSED_DATA_DIR / "test.csv",
            config.TEST_METRICS_PATH,
            config.TEST_PREDICTIONS_PATH,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    print(f"Test F1: {metrics['f1']:.4f}")
    roc_auc = metrics.get("roc_auc")
    print(f"Test ROC-AUC: {roc_auc if roc_auc is not None else 'n/a'}")
    return metrics


def _write_model_meta(model_type: str, dataset_info: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    dataset_meta = dataset_info.get("dataset_meta") or read_dataset_meta()
    meta = {
        "model_type": model_type,
        "dataset_source": dataset_meta.get("dataset_source"),
        "dump_path": dataset_meta.get("dump_path"),
        "train_size": len(dataset_info["train_df"]),
        "valid_size": len(dataset_info["valid_df"]),
        "test_size": len(dataset_info["test_df"]),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        meta.update(extra)
    write_json(meta, config.MODEL_META_PATH)
    return meta


def run_full_pipeline(
    data_source: str = "sample",
    dump_path: Path | None = None,
    max_articles: int | None = None,
    rebuild_dataset: bool = True,
    force_rebuild: bool = False,
    model_type: str = "tfidf",
) -> dict[str, Any]:
    config.ensure_project_dirs()
    if force_rebuild:
        remove_processed_dataset()

    if rebuild_dataset:
        dataset_info = build_dataset_from_source(data_source, dump_path, max_articles)
    else:
        dataset_info = _load_existing_processed()

    train_result = train_command(model_type)
    test_metrics = evaluate_command(model_type)
    _write_model_meta(model_type, dataset_info, train_result if model_type == "transformer" else None)
    report_path = generate_experiment_report(
        articles_count=dataset_info["articles_count"],
        pairs_df=dataset_info["pairs_df"],
        train_df=dataset_info["train_df"],
        valid_df=dataset_info["valid_df"],
        test_df=dataset_info["test_df"],
    )
    print(f"Report saved: {report_path}")
    return {
        "dataset": dataset_info,
        "valid_metrics": train_result,
        "test_metrics": test_metrics,
        "report_path": report_path,
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RuNews Headline Consistency CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_dataset = subparsers.add_parser("build-dataset", help="Build dataset from ruwikinews dump")
    build_dataset.add_argument("--dump", type=Path, default=config.DEFAULT_DUMP_PATH)
    build_dataset.add_argument("--max-articles", type=int, default=config.MAX_ARTICLES_DEFAULT)

    subparsers.add_parser("build-sample", help="Build dataset from synthetic sample articles")

    train_parser = subparsers.add_parser("train", help="Train model")
    train_parser.add_argument("--model", choices=["tfidf", "transformer"], default="tfidf")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate trained model")
    eval_parser.add_argument("--model", choices=["tfidf", "transformer"], default="tfidf")

    predict_parser = subparsers.add_parser("predict", help="Predict one title-text pair")
    predict_parser.add_argument("--title", required=True)
    predict_parser.add_argument("--text", required=True)
    predict_parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    predict_parser.add_argument("--model", choices=["auto", "tfidf", "transformer"], default="auto")

    full = subparsers.add_parser("full-pipeline", help="Build dataset, train, evaluate, report")
    full.add_argument("--data-source", choices=["sample", "dump"], default="sample")
    full.add_argument("--dump", type=Path, default=config.DEFAULT_DUMP_PATH)
    full.add_argument("--max-articles", type=int, default=config.MAX_ARTICLES_DEFAULT)
    full.add_argument("--model", choices=["tfidf", "transformer"], default="tfidf")
    full.add_argument("--force-rebuild", action="store_true")

    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()

    if args.command == "build-dataset":
        build_dataset_from_source(data_source="dump", dump_path=args.dump, max_articles=args.max_articles)
    elif args.command == "build-sample":
        build_dataset_from_source(data_source="sample")
    elif args.command == "train":
        train_command(args.model)
    elif args.command == "evaluate":
        evaluate_command(args.model)
    elif args.command == "predict":
        result = predict_pair(args.title, args.text, threshold=args.threshold, model_type=args.model)
        print(f"Consistency score: {result['score']:.4f}")
        print(f"Decision: {result['prediction']}")
    elif args.command == "full-pipeline":
        run_full_pipeline(
            data_source=args.data_source,
            dump_path=args.dump,
            max_articles=args.max_articles,
            rebuild_dataset=True,
            force_rebuild=args.force_rebuild,
            model_type=args.model,
        )


if __name__ == "__main__":
    main()
