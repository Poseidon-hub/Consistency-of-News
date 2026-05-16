from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from src import config
from src.cli import processed_dataset_matches, remove_processed_dataset, run_full_pipeline
from src.dataset_validation import validate_processed_dataset
from src.predict import predict_pair
from src.sanity import run_tfidf_sanity_check
from src.ui_launcher import is_streamlit_installed, launch_streamlit_app


APP_PATH = config.ROOT_DIR / "app" / "streamlit_app.py"
MIN_ARTICLES = 100
MAX_ARTICLES = 1467123


def _processed_paths() -> tuple[Path, Path, Path]:
    return (
        config.PROCESSED_DATA_DIR / "train.csv",
        config.PROCESSED_DATA_DIR / "valid.csv",
        config.PROCESSED_DATA_DIR / "test.csv",
    )


def _all_processed_paths() -> list[Path]:
    return [
        config.PROCESSED_DATA_DIR / "full_pairs.csv",
        config.PROCESSED_DATA_DIR / "train.csv",
        config.PROCESSED_DATA_DIR / "valid.csv",
        config.PROCESSED_DATA_DIR / "test.csv",
        config.DATASET_META_PATH,
    ]


def _default_data_source() -> str:
    return "dump" if config.DEFAULT_DUMP_PATH.exists() else "sample"


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _tfidf_model_artifacts_exist() -> bool:
    return config.MODEL_PATH.exists() and config.VECTORIZER_PATH.exists() and config.MODEL_META_PATH.exists()


def _model_artifacts_exist() -> bool:
    return _tfidf_model_artifacts_exist() or (config.TRANSFORMER_MODEL_DIR / "config.json").exists()


def clean_generated_artifacts(
    clean_dataset: bool,
    clean_model: bool,
    clean_reports: bool,
    confirm: bool = True,
) -> None:
    targets = []
    if clean_dataset:
        targets.append(config.PROCESSED_DATA_DIR)
    if clean_model:
        targets.append(config.MODELS_DIR)
    if clean_reports:
        targets.append(config.REPORTS_DIR)

    if not targets:
        return

    names = ", ".join(str(target.relative_to(config.ROOT_DIR)).replace("\\", "/") for target in targets)
    if confirm:
        print("Будут удалены:")
        for target in targets:
            print(f"- {target.relative_to(config.ROOT_DIR)}")
    else:
        print(f"Удаляю старые артефакты: {names}")

    for target in targets:
        if target.exists():
            shutil.rmtree(target)

    config.ensure_project_dirs()


def _run_pipeline(args: argparse.Namespace) -> None:
    train_csv, valid_csv, test_csv = _processed_paths()
    data_source = args.data_source
    dump_path = args.dump

    if data_source == "dump" and not dump_path.exists():
        raise FileNotFoundError(f"Дамп Викиновостей не найден: {dump_path}")

    dataset_is_valid = validate_processed_dataset(train_csv, valid_csv, test_csv)
    metadata_matches = processed_dataset_matches(data_source, dump_path, args.max_articles)
    rebuild_dataset = args.force_rebuild or not dataset_is_valid or not metadata_matches

    if rebuild_dataset:
        if args.force_rebuild:
            print("Force rebuild enabled. Rebuilding processed dataset...")
        elif not metadata_matches:
            print("Processed dataset metadata does not match requested data source. Rebuilding dataset...")
        else:
            print("Processed dataset is invalid. Rebuilding dataset...")
        remove_processed_dataset()
    else:
        print("Найден корректный processed dataset с подходящим dataset_meta.json. Использую существующие CSV.")

    run_full_pipeline(
        data_source=data_source,
        dump_path=dump_path,
        max_articles=args.max_articles,
        rebuild_dataset=rebuild_dataset,
        force_rebuild=False,
        model_type=args.model,
    )


def _print_predict_examples() -> None:
    examples = [
        (
            "В Москве открылась новая станция метро",
            "В Москве состоялось открытие новой станции метро. Она улучшит транспортную доступность района и сократит время поездки для пассажиров.",
        ),
        (
            "Учёные представили новый метод диагностики заболеваний сердца",
            "Городские власти сообщили о запуске дополнительного автобусного маршрута к железнодорожному вокзалу.",
        ),
    ]

    print("\nPredict examples:")
    for title, text in examples:
        result = predict_pair(title, text, model_type="tfidf")
        print(f"- {result['prediction']}: score={result['score']:.3f} | {title}")


def _print_done_message() -> None:
    print(
        """
Готово.

Созданные файлы:
- data/processed/full_pairs.csv
- data/processed/train.csv
- data/processed/valid.csv
- data/processed/test.csv
- data/processed/dataset_meta.json
- models/tfidf_logreg.joblib или models/transformer/
- models/vectorizer.joblib
- models/model_meta.json
- reports/test_metrics.json
- reports/sanity_predictions.json
- reports/experiment_report.md
""".strip()
    )


def _print_interactive_done_message() -> None:
    print()
    print("Готово.")
    print("Датасет пересобран, модель обучена, отчёты сохранены.")


def _check_ui_ready() -> int:
    if not APP_PATH.exists():
        print("Streamlit-приложение не найдено: app/streamlit_app.py", file=sys.stderr)
        return 1

    if not is_streamlit_installed():
        print(
            "Streamlit не установлен. Установите зависимости: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    if not _model_artifacts_exist():
        print("Модель не найдена. Сначала запустите python main.py --pipeline-only", file=sys.stderr)
        return 1

    print("UI ready")
    return 0


def _run_pipeline_with_examples(args: argparse.Namespace) -> None:
    config.ensure_project_dirs()
    _run_pipeline(args)
    if args.model == "tfidf":
        _print_predict_examples()
    print()
    _print_done_message()


def _run_ui() -> int:
    if not _model_artifacts_exist():
        print("Модель не найдена. Сначала обучите модель через пункт 2.", file=sys.stderr)
        return 1

    print()
    print("Запускаю веб-интерфейс Streamlit...")
    print()
    print("Local URL: http://localhost:8501")
    print()
    print("Если браузер не открылся автоматически, откройте:")
    print("http://localhost:8501")
    print()
    sys.stdout.flush()
    return launch_streamlit_app(APP_PATH, port=8501)


def _ask_yes_no(prompt: str, default: bool = False) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    answer = _clean_console_input(input(f"{prompt} {suffix} ")).lower()
    if not answer:
        return default
    return answer in {"y", "yes", "д", "да"}


def _clean_console_input(value: str) -> str:
    return value.strip().lstrip("\ufeff")


def ask_articles_count() -> int:
    while True:
        raw = _clean_console_input(input("Введите количество статей: ")).lower()

        try:
            value = int(raw)
        except ValueError:
            print("Введите целое число.")
            continue

        if value < MIN_ARTICLES:
            print("Минимум — 100 статей.")
            continue

        if value > MAX_ARTICLES:
            print("Максимум — 1467123 статей.")
            continue

        return value


def _print_dataset_summary() -> None:
    meta = _read_json_if_exists(config.DATASET_META_PATH)
    if not meta:
        print(f"Файл не найден: {config.DATASET_META_PATH.relative_to(config.ROOT_DIR)}")
        return

    print("Текущий датасет:")
    print(f"- source: {meta.get('dataset_source')}")
    print(f"- articles_count: {meta.get('articles_count')}")
    print(f"- full_pairs: {meta.get('pairs_count')}")
    print(f"- positive_pairs: {meta.get('positive_count')}")
    print(f"- negative_pairs: {meta.get('negative_count')}")
    print(f"- created_at: {meta.get('created_at')}")


def _print_current_info() -> None:
    dataset_meta = _read_json_if_exists(config.DATASET_META_PATH)
    model_meta = _read_json_if_exists(config.MODEL_META_PATH)
    metrics = _read_json_if_exists(config.TEST_METRICS_PATH)
    sanity_predictions = []
    if config.SANITY_PREDICTIONS_PATH.exists():
        with config.SANITY_PREDICTIONS_PATH.open("r", encoding="utf-8") as f:
            sanity_predictions = json.load(f)

    print()
    if dataset_meta:
        print("Текущий датасет:")
        print(f"- source: {dataset_meta.get('dataset_source')}")
        print(f"- articles_count: {dataset_meta.get('articles_count')}")
        print(f"- full_pairs: {dataset_meta.get('pairs_count')}")
        print(f"- positive_pairs: {dataset_meta.get('positive_count')}")
        print(f"- negative_pairs: {dataset_meta.get('negative_count')}")
        print(f"- negative_types: {dataset_meta.get('negative_types')}")
        print(f"- created_at: {dataset_meta.get('created_at')}")
    else:
        print("Текущий датасет: не найден")

    print()
    if model_meta:
        print("Текущая модель:")
        print(f"- model_type: {model_meta.get('model_type')}")
        print(f"- dataset_source: {model_meta.get('dataset_source')}")
        print(f"- train_size: {model_meta.get('train_size')}")
        print(f"- valid_size: {model_meta.get('valid_size')}")
        print(f"- test_size: {model_meta.get('test_size')}")
        print(f"- created_at: {model_meta.get('created_at')}")
    else:
        print("Текущая модель: не найдена")

    print()
    if metrics:
        print("Метрики:")
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            print(f"- {key}: {metrics.get(key)}")
    else:
        print("Метрики: не найдены")

    if sanity_predictions:
        print()
        print("Sanity-check:")
        for item in sanity_predictions:
            print(f"- {item['id']}: score={float(item['score']):.3f}, prediction={item['prediction']}")


def _interactive_open_ui() -> int | None:
    if not _tfidf_model_artifacts_exist():
        print("Модель не найдена. Сначала обучите модель через пункт 2.")
        return None
    return _run_ui()


def _interactive_rebuild_dataset() -> int | None:
    dump_path = config.DEFAULT_DUMP_PATH
    if not dump_path.exists():
        print("Дамп Викиновостей не найден. Положите файл сюда:")
        print("data/raw/ruwikinews-latest-pages-articles.xml.bz2")
        return None

    print("Введите количество статей для обучения.")
    print("Минимум: 100")
    print("Максимум: 1467123")
    print()
    articles_count = ask_articles_count()

    print()
    print("Пересобираю датасет и обучаю модель...")
    clean_generated_artifacts(clean_dataset=True, clean_model=True, clean_reports=True, confirm=False)
    run_full_pipeline(
        data_source="dump",
        dump_path=dump_path,
        max_articles=articles_count,
        rebuild_dataset=True,
        force_rebuild=False,
        model_type="tfidf",
    )
    _print_interactive_done_message()
    return None


def _print_interactive_header() -> None:
    print()
    print("RuNews Headline Consistency")
    print()
    _print_current_info()
    print()


def _print_menu() -> None:
    print("Выберите действие:")
    print()
    print("1. Открыть веб-интерфейс")
    print("2. Пересобрать датасет и обучить модель")
    print("3. Выход")
    print()


def run_interactive_menu() -> int:
    config.ensure_project_dirs()
    _print_interactive_header()
    while True:
        _print_menu()
        try:
            choice = _clean_console_input(input("Введите номер: "))
        except EOFError:
            print()
            print("Выход.")
            return 0
        print()

        if choice == "1":
            result = _interactive_open_ui()
            if isinstance(result, int):
                return result
        elif choice == "2":
            result = _interactive_rebuild_dataset()
            if isinstance(result, int):
                return result
        elif choice == "3":
            print("Выход.")
            return 0
        else:
            print("Введите номер от 1 до 3.")

        print()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RuNews Headline Consistency")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--pipeline-only",
        action="store_true",
        help="Run dataset preparation, training, evaluation and examples without Streamlit UI.",
    )
    mode.add_argument(
        "--ui-only",
        action="store_true",
        help="Start Streamlit UI without retraining. Requires existing model artifacts.",
    )
    mode.add_argument(
        "--check-ui",
        action="store_true",
        help="Check Streamlit app, dependencies and model artifacts without starting the server.",
    )
    parser.add_argument("--data-source", choices=["sample", "dump"], default=None)
    parser.add_argument("--dump", type=Path, default=config.DEFAULT_DUMP_PATH)
    parser.add_argument("--max-articles", type=int, default=config.MAX_ARTICLES_DEFAULT)
    parser.add_argument("--model", choices=["tfidf", "transformer"], default="tfidf")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()
    if args.data_source is None:
        args.data_source = _default_data_source()
    return args


def _streamlit_disabled_by_env() -> bool:
    return os.getenv("RUN_STREAMLIT", "").strip() == "0"


def main() -> int:
    if len(sys.argv) == 1:
        return run_interactive_menu()

    args = _parse_args()

    if args.check_ui:
        return _check_ui_ready()

    if args.ui_only:
        return _run_ui()

    try:
        _run_pipeline_with_examples(args)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.pipeline_only or _streamlit_disabled_by_env():
        return 0

    return _run_ui()


if __name__ == "__main__":
    raise SystemExit(main())
