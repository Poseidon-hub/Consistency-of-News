from src.negative_sampler import build_negative_pairs
from src.utils import load_sample_articles


def test_negative_pairs_have_zero_label_and_different_articles() -> None:
    articles = load_sample_articles()[:6]
    df = build_negative_pairs(articles, negatives_per_positive=1, strategy="mixed", random_seed=42)
    assert not df.empty
    assert set(df["label"].astype(int)) == {0}
    assert (df["title_article_id"].astype(str) != df["text_article_id"].astype(str)).all()


def test_negative_sampler_handles_small_dataset() -> None:
    articles = load_sample_articles()[:1]
    df = build_negative_pairs(articles, negatives_per_positive=1, strategy="mixed", random_seed=42)
    assert df.empty
