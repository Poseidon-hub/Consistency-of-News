# RuNews Headline Consistency

Проект проверяет, соответствует ли заголовок русскоязычной новости ее тексту. Модель возвращает score от 0 до 1 и решение `MATCH` или `MISMATCH`.

Sample dataset используется только для smoke-test. Качественные выводы о semantic consistency нужно делать только после обучения на реальном дампе Викиновостей.

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

На Linux/macOS:

```bash
source .venv/bin/activate
```

## Главный запуск

```bash
python main.py
```

Программа автоматически покажет информацию о текущем датасете, модели, метриках и sanity-check, затем откроет меню:

```text
1. Открыть веб-интерфейс
2. Пересобрать датасет и обучить модель
3. Выход
```

При выборе пункта 2 программа спрашивает количество статей, сразу пересобирает датасет и обучает модель. После обучения она возвращается в меню. Чтобы открыть веб-интерфейс, выберите пункт 1.

## Настоящее обучение на Викиновостях

Положите скачанный dump сюда:

```text
data/raw/ruwikinews-latest-pages-articles.xml.bz2
```

В интерактивном меню выберите:

```text
2. Пересобрать датасет и обучить модель
```

Затем введите любое целое количество статей, например:

```text
100
750
1000
2500
5000
12000
30000
```

Количество статей вводится вручную. Минимум: `100`, максимум: `1467123`.

## Технические CLI-команды

Они нужны для validation и автоматизации:

```bash
python main.py --pipeline-only --data-source sample --model tfidf
python main.py --pipeline-only --data-source dump --dump data/raw/ruwikinews-latest-pages-articles.xml.bz2 --max-articles 1000 --model tfidf
python main.py --ui-only
```

Принудительная пересборка:

```bash
python main.py --pipeline-only --data-source dump --dump data/raw/ruwikinews-latest-pages-articles.xml.bz2 --max-articles 5000 --model tfidf --force-rebuild
```

## Transformer-режим

Установите дополнительные зависимости:

```bash
pip install torch transformers datasets accelerate
```

Запуск:

```bash
python main.py --pipeline-only --data-source dump --dump data/raw/ruwikinews-latest-pages-articles.xml.bz2 --max-articles 5000 --model transformer
```

Если зависимости не установлены, TF-IDF режим продолжит работать, а transformer-команда выведет инструкцию установки.

## UI

Через меню:

```bash
python main.py
```

Или напрямую:

```bash
python main.py --ui-only
```

Если браузер не открылся автоматически:

```text
http://localhost:8501
```

Не запускайте Streamlit-файл напрямую командой `python app/streamlit_app.py`. Используйте `streamlit run app/streamlit_app.py` или `python main.py --ui-only`.

## Что удаляется при пересборке

При выборе пункта 2 в интерактивном меню удаляются и пересоздаются:

```text
data/processed/
models/
reports/
```

Не удаляйте:

```text
data/raw/
```

## Артефакты

Dataset:

- `data/processed/full_pairs.csv`
- `data/processed/train.csv`
- `data/processed/valid.csv`
- `data/processed/test.csv`
- `data/processed/dataset_meta.json`

Модель:

- `models/tfidf_logreg.joblib`
- `models/vectorizer.joblib`
- `models/model_meta.json`
- `models/transformer/` для transformer-режима

Отчеты:

- `reports/test_metrics.json`
- `reports/test_predictions.csv`
- `reports/error_analysis.csv`
- `reports/sanity_predictions.json`
- `reports/experiment_report.md`

## Validation

```bash
python scripts/validate_project.py
python scripts/validate_parser_limit.py --dump data/raw/ruwikinews-latest-pages-articles.xml.bz2 --max-articles 100
```

Если dump отсутствует, parser-limit validation выводит skip-сообщение и завершается без ошибки.
