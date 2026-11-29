"""Score local Yahoo headlines with FinBERT and merge into price splits."""

import argparse
from bisect import bisect_right
import hashlib
import json
import math
import sys
from datetime import datetime, time, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from stock_news.features import FEATURE_COLUMNS, load_prices
from stock_news.spec import MARKET_TIMEZONE, snapshot_symbols

MODEL_ID = "ProsusAI/finbert"
MODEL_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
PROBABILITIES = ("positive", "negative", "neutral")
SENTIMENT_COLUMNS = (
    "headline_count", "sentiment_positive_mean", "sentiment_negative_mean",
    "sentiment_neutral_mean", "sentiment_polarity_mean", "sentiment_polarity_std",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_headlines(snapshot: Path, manifest: dict) -> pd.DataFrame:
    all_news = []
    for symbol in snapshot_symbols(manifest):
        prices = load_prices(snapshot, symbol, manifest)
        sessions = list(prices["date"].dt.date)
        cutoffs = [datetime.combine(day, time(15, 30), MARKET_TIMEZONE) for day in sessions]
        news = pd.read_csv(snapshot / "clean" / f"{symbol}-news.csv", dtype=str, keep_default_na=False)
        required = {"ticker", "article_id", "published_at_utc", "published_at_ist", "headline", "eligible_session"}
        if not required <= set(news.columns):
            raise ValueError(f"{symbol}: news CSV is missing required columns.")
        fetched_at = datetime.fromisoformat(manifest["stocks"][symbol]["news"]["fetched_at_utc"])
        if fetched_at.utcoffset() is None:
            raise ValueError(f"{symbol}: news retrieval time must include a timezone.")
        seen_ids: set[str] = set()
        seen_headlines: set[tuple[str, datetime]] = set()
        for row in news.itertuples(index=False):
            if row.ticker != symbol or not row.headline.strip():
                raise ValueError(f"{symbol}: invalid ticker or empty headline.")
            utc = datetime.fromisoformat(row.published_at_utc)
            local = datetime.fromisoformat(row.published_at_ist)
            if utc.utcoffset() is None or local.utcoffset() is None:
                raise ValueError(f"{symbol}: publication timestamps must include timezones.")
            if utc.astimezone(timezone.utc) != local.astimezone(timezone.utc):
                raise ValueError(f"{symbol}: UTC and IST publication timestamps do not match.")
            local = utc.astimezone(MARKET_TIMEZONE)
            if utc > fetched_at:
                raise ValueError(f"{symbol}: headline is newer than the retrieval time.")
            index = bisect_right(cutoffs, local)
            expected = sessions[index].isoformat() if local.date() >= sessions[0] and index < len(sessions) else ""
            if row.eligible_session != expected:
                raise ValueError(f"{symbol}: headline session does not match the observed cutoff.")
            key = (" ".join(row.headline.split()).casefold(), utc.astimezone(timezone.utc))
            if (row.article_id and row.article_id in seen_ids) or key in seen_headlines:
                raise ValueError(f"{symbol}: duplicate headline in cleaned news.")
            if row.article_id:
                seen_ids.add(row.article_id)
            seen_headlines.add(key)
        all_news.append(news)
    return pd.concat(all_news, ignore_index=True)


def score_headlines_with_model(
    headlines: list[str], model_cache: Path, model_id: str, revision: str,
) -> list[dict[str, float]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=model_cache)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, use_safetensors=True, cache_dir=model_cache
    )
    labels = [str(model.config.id2label[index]).lower() for index in range(model.config.num_labels)]
    if set(labels) != set(PROBABILITIES) or len(labels) != len(PROBABILITIES):
        raise ValueError(f"Unexpected sentiment model label mapping: {labels}")
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(headlines), 16):
            tokens = tokenizer(headlines[start:start + 16], padding=True, truncation=True, max_length=512, return_tensors="pt")
            probabilities = torch.softmax(model(**tokens).logits, dim=-1).tolist()
            scores.extend(dict(zip(labels, row)) for row in probabilities)
    return scores


def score_headlines(headlines: list[str], model_cache: Path) -> list[dict[str, float]]:
    return score_headlines_with_model(headlines, model_cache, MODEL_ID, MODEL_REVISION)


def aggregate_news(news: pd.DataFrame, scores: list[dict[str, float]]) -> pd.DataFrame:
    if len(news) != len(scores):
        raise ValueError("Sentiment model returned a different number of scores than headlines.")
    for score in scores:
        if set(score) != set(PROBABILITIES) or any(
            not math.isfinite(score[name]) or not 0 <= score[name] <= 1 for name in PROBABILITIES
        ) or not math.isclose(sum(score.values()), 1, abs_tol=1e-5):
            raise ValueError("Sentiment model returned invalid class probabilities.")
    scored = news.reset_index(drop=True).copy()
    probabilities = pd.DataFrame(scores, columns=PROBABILITIES)
    scored = pd.concat([scored, probabilities], axis=1)
    assigned = scored.loc[scored["eligible_session"] != ""].copy()
    assigned["polarity"] = assigned["positive"] - assigned["negative"]
    daily = assigned.groupby(["ticker", "eligible_session"], as_index=False).agg(
        headline_count=("headline", "size"),
        sentiment_positive_mean=("positive", "mean"),
        sentiment_negative_mean=("negative", "mean"),
        sentiment_neutral_mean=("neutral", "mean"),
        sentiment_polarity_mean=("polarity", "mean"),
        sentiment_polarity_std=("polarity", lambda values: values.std(ddof=0)),
    )
    daily = daily.rename(columns={"eligible_session": "date"})
    return daily


def merge_split(prices: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    required = {"ticker", "date", "target_date", "label", *FEATURE_COLUMNS}
    if not required <= set(prices.columns) or prices.duplicated(["ticker", "date"]).any():
        raise ValueError("Price split has missing columns or duplicate ticker/session rows.")
    merged = prices.merge(daily, on=["ticker", "date"], how="left", validate="one_to_one", sort=False)
    merged["headline_count"] = merged["headline_count"].fillna(0).astype(int)
    return merged


def load_splits(feature_dir: Path, manifest: dict) -> dict[str, pd.DataFrame]:
    splits = {}
    validation_start = pd.Timestamp(manifest["splits"]["validation_start"])
    test_start = pd.Timestamp(manifest["splits"]["test_start"])
    if validation_start >= test_start:
        raise ValueError("Invalid chronological split boundaries.")
    for name in ("train", "validation", "test"):
        prices = pd.read_csv(feature_dir / f"{name}.csv", dtype={"ticker": str, "date": str, "target_date": str})
        required = {"ticker", "date", "target_date", "label", *FEATURE_COLUMNS}
        if not required <= set(prices.columns) or prices.duplicated(["ticker", "date"]).any():
            raise ValueError(f"{name}: missing columns or duplicate ticker/session rows.")
        if len(prices) != manifest["splits"]["rows"][name]:
            raise ValueError(f"{name}: row count does not match the price feature manifest.")
        dates = pd.to_datetime(prices["date"], format="%Y-%m-%d", errors="raise")
        targets = pd.to_datetime(prices["target_date"], format="%Y-%m-%d", errors="raise")
        if dates.isna().any() or targets.isna().any() or (targets <= dates).any():
            raise ValueError(f"{name}: invalid feature or target dates.")
        if name == "train":
            valid = (dates < validation_start) & (targets < validation_start)
        elif name == "validation":
            valid = (dates >= validation_start) & (dates < test_start) & (targets < test_start)
        else:
            valid = dates >= test_start
        if not valid.all():
            raise ValueError(f"{name}: dates or targets cross chronological split boundaries.")
        splits[name] = prices
    return splits


def build(snapshot: Path, feature_dir: Path, output: Path, model_cache: Path = Path("data") / "model-cache") -> Path:
    import torch
    import transformers

    snapshot, feature_dir = snapshot.resolve(), feature_dir.resolve()
    source = read_json(snapshot / "manifest.json")
    feature_manifest = read_json(feature_dir / "manifest.json")
    if source.get("status") != "complete" or feature_manifest.get("status") != "complete":
        raise ValueError("Snapshot and price feature manifests must be complete.")
    symbols = snapshot_symbols(source)
    expected_hashes = {key.replace("\\", "/"): value for key, value in feature_manifest["source_sha256"].items()}
    for relative in ["manifest.json"] + [
        f"{kind}/{symbol}-prices.csv" for symbol in symbols for kind in ("raw", "clean")
    ]:
        if expected_hashes.get(relative) != sha256(snapshot.joinpath(*relative.split("/"))):
            raise ValueError(f"Snapshot does not match the price feature source: {relative}.")

    price_splits = load_splits(feature_dir, feature_manifest)
    news = load_headlines(snapshot, source)
    if news.empty:
        raise ValueError("Snapshot has no usable headlines.")
    scores = score_headlines(news["headline"].tolist(), model_cache)
    daily = aggregate_news(news, scores)
    splits = {}
    coverage = {}
    for name, prices in price_splits.items():
        merged = merge_split(prices, daily)
        splits[name] = merged
        coverage[name] = {
            "rows": len(merged),
            "rows_with_headlines": int((merged["headline_count"] > 0).sum()),
        }
    run = output / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    scored = pd.concat([news.reset_index(drop=True), pd.DataFrame(scores, columns=PROBABILITIES)], axis=1)
    scored.to_csv(run / "scored_news.csv", index=False)
    daily.to_csv(run / "daily_sentiment.csv", index=False)
    for name, frame in splits.items():
        frame.to_csv(run / f"{name}.csv", index=False)
    report = {
        "status": "complete",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_license": "CC-BY-NC-SA-4.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_snapshot": str(snapshot),
        "source_price_features": str(feature_dir),
        "input_sha256": {
            **{f"news:{symbol}": sha256(snapshot / "clean" / f"{symbol}-news.csv") for symbol in symbols},
            **{f"prices:{name}": sha256(feature_dir / f"{name}.csv") for name in splits},
            "price_manifest": sha256(feature_dir / "manifest.json"),
        },
        "headline_count": len(news),
        "unassigned_headlines": int((news["eligible_session"] == "").sum()),
        "coverage": coverage,
        "features": list(SENTIMENT_COLUMNS),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "pandas_version": pd.__version__,
    }
    with (run / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Completed ingestion snapshot directory.")
    parser.add_argument("--features", type=Path, required=True, help="Price-only feature directory.")
    parser.add_argument("--output", type=Path, default=Path("data") / "sentiment")
    parser.add_argument("--model-cache", type=Path, default=Path("data") / "model-cache")
    args = parser.parse_args()
    try:
        result = build(args.snapshot, args.features, args.output, args.model_cache)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Sentiment build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Sentiment dataset: {result}")
    coverage = read_json(result / "manifest.json")["coverage"]
    for name, counts in coverage.items():
        print(f"{name}: {counts['rows_with_headlines']} of {counts['rows']} rows have returned headlines.")
    print("WARNING: assess sparse news coverage before using sentiment for model training.")
    print("WARNING: news coverage, point-in-time availability, and the NSE calendar are unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
