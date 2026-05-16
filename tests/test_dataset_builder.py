from src.dataset_builder import PAIR_COLUMNS, build_pairs_dataset, build_positive_pairs
from src.utils import load_sample_articles


def test_positive_pairs_have_one_label() -> None:
    articles = load_sample_articles()[:4]
    df = build_positive_pairs(articles)
    assert not df.empty
    assert set(df["label"].astype(int)) == {1}


def test_full_dataset_contains_required_columns() -> None:
    articles = load_sample_articles()[:6]
    df = build_pairs_dataset(articles, negatives_per_positive=1, random_seed=42)
    assert set(PAIR_COLUMNS).issubset(df.columns)
    assert {0, 1}.issubset(set(df["label"].astype(int)))
