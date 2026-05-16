from src import config
from src.cli import run_full_pipeline
from src.predict import predict_pair


def test_predict_score_range_after_smoke_training() -> None:
    if not config.MODEL_PATH.exists() or not config.VECTORIZER_PATH.exists():
        run_full_pipeline(use_sample=True, rebuild_dataset=True)

    result = predict_pair(
        "В Москве открылась новая станция метро",
        "В Москве состоялось открытие новой станции метро.",
    )
    assert 0.0 <= result["score"] <= 1.0
    assert result["prediction"] in {"MATCH", "MISMATCH"}
