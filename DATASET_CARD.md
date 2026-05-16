# Dataset Card: RuNews Headline Consistency

## Источник данных

Основной источник - официальный дамп Wikimedia для русских Викиновостей:

```text
https://dumps.wikimedia.org/ruwikinews/latest/ruwikinews-latest-pages-articles.xml.bz2
```

Проект не парсит коммерческие СМИ. Данные берутся из открытого Wikimedia dump.

## Способ сбора

Pipeline:

1. Читает `.xml.bz2` дамп потоково через `xml.etree.ElementTree.iterparse`.
2. Оставляет страницы основного namespace.
3. Пропускает redirect, служебные страницы, категории, шаблоны и файлы.
4. Извлекает `title`, `raw_wikitext`, `clean_text`, `intro_text`, `categories`, `source_url`.
5. Чистит wiki-разметку через `mwparserfromhell`, если пакет установлен, и regex fallback.
6. Формирует positive и negative pairs.
7. Делает train/valid/test split и сохраняет CSV в `data/processed/`.

## Структура датасета

Итоговые CSV:

- `data/processed/full_pairs.csv`;
- `data/processed/train.csv`;
- `data/processed/valid.csv`;
- `data/processed/test.csv`.

Поля:

- `pair_id` - идентификатор пары;
- `title_article_id` - статья, из которой взят заголовок;
- `text_article_id` - статья, из которой взят текст;
- `title` - заголовок;
- `text` - intro или очищенный текст;
- `label` - `1` для соответствия, `0` для несоответствия;
- `negative_type` - тип примера: `positive`, `random_negative`, `same_category_negative`, `tfidf_hard_negative`;
- `title_categories` - категории статьи-заголовка;
- `text_categories` - категории статьи-текста;
- `title_source_url` - ссылка на статью-заголовок;
- `text_source_url` - ссылка на статью-текст.

## Positive examples

Positive pair создаётся из одной статьи:

```text
title = заголовок статьи
text = intro_text или clean_text той же статьи
label = 1
```

## Negative examples

Negative pair создаётся из двух разных статей:

```text
title = заголовок статьи A
text = intro_text или clean_text статьи B
label = 0
A != B
```

Типы:

- `random_negative`: статья B выбирается случайно;
- `same_category_negative`: статья B выбирается среди статей с пересечением категорий;
- `tfidf_hard_negative`: статья B выбирается среди тематически похожих статей по TF-IDF similarity.

## Hard negatives

Hard-negative generation - ключевая часть датасета. Случайные negative pairs обычно слишком простые: заголовок про транспорт и текст про спорт легко отличить даже по ключевым словам. TF-IDF hard negatives подбирают тематически похожий, но другой текст, поэтому модель должна лучше понимать соответствие конкретного заголовка конкретному тексту.

Метрики рекомендуется анализировать отдельно по `negative_type`.

## Split

Основной режим пытается делать article-level split: одна и та же статья не должна попадать одновременно в train и test, если это возможно. На маленьких выборках используется warning и fallback на row-level stratified split, чтобы smoke/demo оставался рабочим.

## Sample data

`data/sample/sample_articles.json` - синтетический небольшой набор русскоязычных новостей. Он нужен только для smoke-test и demo-запуска:

```bash
python main.py
python -m src.cli full-pipeline --sample
```

Sample data не является частью Wikimedia/Wikinews и не предназначен для оценки реального качества модели.

## Ограничения

- Датасет создаётся автоматически и не содержит ручной экспертной разметки misleading headlines.
- `label=0` означает, что заголовок и текст взяты из разных статей, но не обязательно описывает намеренно вводящий в заблуждение заголовок.
- Очистка wiki-разметки достаточно хороша для baseline, но не гарантирует идеальную нормализацию всех шаблонов Wikimedia.
- Для публикации benchmark-результатов важно фиксировать дату дампа, параметры сборки и seed.


