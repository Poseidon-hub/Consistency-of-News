from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

try:
    from sklearn.model_selection import train_test_split
except ImportError:  # pragma: no cover - fallback for minimal demo environments
    from src.fallback_ml import train_test_split

from src.utils import save_dataframe


MAX_SPLIT_ATTEMPTS = 50
SMALL_DATASET_ROWS = 200


def _has_two_classes(df: pd.DataFrame) -> bool:
    return not df.empty and df["label"].astype(int).nunique() == 2


def _label_distribution(df: pd.DataFrame) -> dict[int, int]:
    counts = df["label"].astype(int).value_counts().sort_index()
    return {int(label): int(count) for label, count in counts.items()}


def print_split_label_distributions(train_df: pd.DataFrame, valid_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    for split_name, split_df in [
        ("Train", train_df),
        ("Valid", valid_df),
        ("Test", test_df),
    ]:
        print(f"{split_name} size: {len(split_df)}")
        print(f"{split_name} labels:")
        distribution = _label_distribution(split_df)
        for label in [0, 1]:
            print(f"{label}: {distribution.get(label, 0)}")
        print()


def _article_ids(df: pd.DataFrame) -> set[str]:
    if df.empty:
        return set()
    return set(df["title_article_id"].astype(str)) | set(df["text_article_id"].astype(str))


def _row_stratified_split_once(
    pairs_df: pd.DataFrame,
    test_size: float,
    valid_size: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = pairs_df["label"].astype(int)
    if labels.nunique() < 2:
        raise ValueError("Cannot split dataset with fewer than two labels.")
    if labels.value_counts().min() < 3:
        raise ValueError("Each class needs at least three rows for train/valid/test split.")

    train_valid, test = train_test_split(
        pairs_df,
        test_size=test_size,
        random_state=random_seed,
        stratify=labels,
    )

    relative_valid = valid_size / max(1e-9, 1.0 - test_size)
    train_valid_labels = train_valid["label"].astype(int)
    train, valid = train_test_split(
        train_valid,
        test_size=relative_valid,
        random_state=random_seed,
        stratify=train_valid_labels,
    )

    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def _row_stratified_split(
    pairs_df: pd.DataFrame,
    test_size: float,
    valid_size: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    last_error: Exception | None = None
    for seed_offset in range(MAX_SPLIT_ATTEMPTS):
        try:
            train, valid, test = _row_stratified_split_once(
                pairs_df,
                test_size=test_size,
                valid_size=valid_size,
                random_seed=random_seed + seed_offset,
            )
            if _has_two_classes(train) and _has_two_classes(valid) and _has_two_classes(test):
                print_split_label_distributions(train, valid, test)
                return train, valid, test
        except (AssertionError, ValueError) as exc:
            last_error = exc

    raise ValueError(
        "Could not create train/valid/test splits with both classes after "
        f"{MAX_SPLIT_ATTEMPTS} random seeds. Last error: {last_error}"
    )


def _article_level_split_once(
    pairs_df: pd.DataFrame,
    test_size: float,
    valid_size: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_article_ids = sorted(_article_ids(pairs_df))
    if len(all_article_ids) < 3:
        raise ValueError("Need at least three article ids for article-level split.")

    rng = random.Random(random_seed)
    rng.shuffle(all_article_ids)

    n_total = len(all_article_ids)
    n_test = max(1, int(round(n_total * test_size)))
    n_valid = max(1, int(round(n_total * valid_size)))
    if n_test + n_valid >= n_total:
        raise ValueError("Not enough article ids for train/valid/test split.")

    test_ids = set(all_article_ids[:n_test])
    valid_ids = set(all_article_ids[n_test : n_test + n_valid])
    train_ids = set(all_article_ids[n_test + n_valid :])

    def belongs_to(split_ids: set[str]) -> pd.Series:
        title_ids = pairs_df["title_article_id"].astype(str)
        text_ids = pairs_df["text_article_id"].astype(str)
        return title_ids.isin(split_ids) & text_ids.isin(split_ids)

    train = pairs_df[belongs_to(train_ids)].reset_index(drop=True)
    valid = pairs_df[belongs_to(valid_ids)].reset_index(drop=True)
    test = pairs_df[belongs_to(test_ids)].reset_index(drop=True)

    if not (_has_two_classes(train) and _has_two_classes(valid) and _has_two_classes(test)):
        raise ValueError("Article-level split produced a split without both classes.")

    if _article_ids(train) & _article_ids(valid) or _article_ids(train) & _article_ids(test) or _article_ids(valid) & _article_ids(test):
        raise ValueError("Article leakage detected across splits.")

    return train, valid, test


def make_article_level_split(
    pairs_df: pd.DataFrame,
    test_size: float,
    valid_size: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if pairs_df.empty:
        raise ValueError("Cannot split empty dataframe.")

    last_error: Exception | None = None
    for seed_offset in range(MAX_SPLIT_ATTEMPTS):
        try:
            train, valid, test = _article_level_split_once(
                pairs_df,
                test_size=test_size,
                valid_size=valid_size,
                random_seed=random_seed + seed_offset,
            )
            print_split_label_distributions(train, valid, test)
            return train, valid, test
        except ValueError as exc:
            last_error = exc

    if len(pairs_df) < SMALL_DATASET_ROWS:
        print("Small dataset detected. Falling back to stratified row-level split for demo mode.")
        return _row_stratified_split(pairs_df, test_size, valid_size, random_seed)

    raise ValueError(f"Could not create leakage-free article-level split. Last error: {last_error}")


def save_splits(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    paths = {
        "train_path": output_dir / "train.csv",
        "valid_path": output_dir / "valid.csv",
        "test_path": output_dir / "test.csv",
    }
    save_dataframe(train_df, paths["train_path"])
    save_dataframe(valid_df, paths["valid_path"])
    save_dataframe(test_df, paths["test_path"])
    return paths
