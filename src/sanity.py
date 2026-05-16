from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from src import config
from src.evaluate import _scores
from src.pair_features import calibrate_pair_scores
from src.utils import read_json, write_json


def load_sanity_pairs() -> list[dict[str, str]]:
    return read_json(config.SANITY_PAIRS_PATH)


def assert_sanity_not_in_splits(split_paths: list[Any]) -> None:
    sanity_pairs = load_sanity_pairs()
    sanity_keys = {(item["title"].strip(), item["text"].strip()) for item in sanity_pairs}
    for path in split_paths:
        df = pd.read_csv(path)
        split_keys = {
            (str(row["title"]).strip(), str(row["text"]).strip())
            for _, row in df.iterrows()
        }
        overlap = sanity_keys & split_keys
        if overlap:
            raise ValueError(f"Sanity examples leaked into {path}: {len(overlap)} rows")


def run_tfidf_sanity_check(model: Any, vectorizer: Any) -> list[dict[str, Any]]:
    sanity_pairs = load_sanity_pairs()
    sanity_df = pd.DataFrame(sanity_pairs)
    scores = calibrate_pair_scores(sanity_df, _scores(model, vectorizer.transform(sanity_df)))

    predictions = []
    print("\nSanity check:")
    for item, score in zip(sanity_pairs, scores):
        score = float(score)
        prediction = "MATCH" if score >= config.DEFAULT_THRESHOLD else "MISMATCH"
        expected = item["expected"]
        passed = prediction == expected
        predictions.append(
            {
                "id": item["id"],
                "title": item["title"],
                "text": item["text"],
                "expected": expected,
                "score": score,
                "prediction": prediction,
                "passed": passed,
            }
        )
        print(f"{item['id']} score: {score:.3f} prediction: {prediction} expected: {expected}")

    by_id = {item["id"]: item for item in predictions}
    match_score = by_id["metro_match"]["score"]
    gamer_score = by_id["metro_gamer_mismatch"]["score"]
    if match_score <= gamer_score:
        print(
            "WARNING: sanity check failed. TF-IDF baseline is not semantically strong enough. "
            "Train transformer model."
        )
    elif not all(item["passed"] for item in predictions):
        print("WARNING: one or more sanity examples failed.")

    write_json(predictions, config.SANITY_PREDICTIONS_PATH)
    write_json(predictions, config.DEMO_PREDICTIONS_PATH)
    return predictions


def run_predict_sanity_check(predict_fn: Callable[[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    predictions = []
    for item in load_sanity_pairs():
        result = predict_fn(item["title"], item["text"])
        prediction = str(result["prediction"])
        predictions.append(
            {
                "id": item["id"],
                "title": item["title"],
                "text": item["text"],
                "expected": item["expected"],
                "score": float(result["score"]),
                "prediction": prediction,
                "passed": prediction == item["expected"],
            }
        )
    write_json(predictions, config.SANITY_PREDICTIONS_PATH)
    return predictions
