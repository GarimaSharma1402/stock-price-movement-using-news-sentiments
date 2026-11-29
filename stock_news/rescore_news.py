"""Compare a financial-news RoBERTa sentiment model with existing FinBERT scores."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from stock_news.sentiment import (
    MODEL_ID, MODEL_REVISION, PROBABILITIES, SENTIMENT_COLUMNS, aggregate_news,
    merge_split, read_json, score_headlines_with_model, sha256,
)
from stock_news.train import load_dataset

NEWS_MODEL = "AurelPx/FinRoBERTa-Mendeley"
NEWS_REVISION = "3591fcccc0006912ffed94b54414da9f0c39c0ae"


def build(dataset: Path, output: Path, model_cache: Path) -> Path:
    import torch
    import transformers

    dataset = dataset.resolve()
    splits, _ = load_dataset(dataset)
    source = read_json(dataset / "manifest.json")
    if source.get("model") != MODEL_ID or source.get("model_revision") != MODEL_REVISION:
        raise ValueError("Source must contain scores from the configured FinBERT revision.")
    scored = pd.read_csv(dataset / "scored_news.csv", dtype=str, keep_default_na=False)
    required = {"ticker", "headline", "eligible_session", *PROBABILITIES}
    if not required <= set(scored.columns) or len(scored) != source["headline_count"]:
        raise ValueError("Source scored news is missing columns or has the wrong number of rows.")
    if scored["ticker"].str.strip().eq("").any() or scored["headline"].str.strip().eq("").any():
        raise ValueError("Source scored news has an empty ticker or headline.")
    for name in PROBABILITIES:
        scored[name] = pd.to_numeric(scored[name], errors="raise")
    news = scored.drop(columns=list(PROBABILITIES))
    original_daily = aggregate_news(news, scored.loc[:, list(PROBABILITIES)].to_dict("records"))
    for name, frame in splits.items():
        rebuilt = merge_split(frame.drop(columns=list(SENTIMENT_COLUMNS)), original_daily)
        try:
            pd.testing.assert_frame_equal(
                frame.loc[:, list(SENTIMENT_COLUMNS)], rebuilt.loc[:, list(SENTIMENT_COLUMNS)],
                check_exact=False, rtol=1e-10, atol=1e-10,
            )
        except AssertionError as exc:
            raise ValueError(f"{name}: sentiment rows do not match source scores.") from exc

    headlines = news["headline"].drop_duplicates().tolist()
    scores = score_headlines_with_model(headlines, model_cache, NEWS_MODEL, NEWS_REVISION)
    if len(scores) != len(headlines):
        raise ValueError("News model returned a different number of scores than headlines.")
    by_headline = dict(zip(headlines, scores))
    row_scores = [by_headline[headline] for headline in news["headline"]]
    daily = aggregate_news(news, row_scores)
    rescored = pd.concat([news.reset_index(drop=True), pd.DataFrame(row_scores)], axis=1)
    merged = {
        name: merge_split(frame.drop(columns=list(SENTIMENT_COLUMNS)), daily)
        for name, frame in splits.items()
    }

    run = output / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    rescored.to_csv(run / "scored_news.csv", index=False)
    daily.to_csv(run / "daily_sentiment.csv", index=False)
    for name, frame in merged.items():
        frame.to_csv(run / f"{name}.csv", index=False)
    report = {
        **source,
        "model": NEWS_MODEL,
        "model_revision": NEWS_REVISION,
        "model_license": "MIT (model card; underlying data rights unverified)",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sentiment_dataset": str(dataset),
        "input_sha256": {
            **source["input_sha256"],
            "previous_manifest": sha256(dataset / "manifest.json"),
            "previous_scored_news": sha256(dataset / "scored_news.csv"),
        },
        "unique_headlines_scored": len(headlines),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "limitations": [
            "RoBERTa's financial-sentiment training data and historical overlap are unverified.",
            "The model was released after some historical observations; results are retrospective.",
            "News coverage, publication timing, company matching and source rights are unverified.",
        ],
    }
    with (run / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Existing FinBERT sentiment dataset.")
    parser.add_argument("--output", type=Path, default=Path("data") / "sentiment")
    parser.add_argument("--model-cache", type=Path, default=Path("data") / "model-cache")
    args = parser.parse_args()
    try:
        run = build(args.dataset, args.output, args.model_cache)
    except (OSError, ValueError, KeyError) as exc:
        print(f"News rescoring failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    report = read_json(run / "manifest.json")
    print(f"Sentiment dataset: {run}")
    print(f"Scored {report['unique_headlines_scored']} unique headlines with {NEWS_MODEL}.")
    print("WARNING: model training-data overlap and historical point-in-time validity are unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
