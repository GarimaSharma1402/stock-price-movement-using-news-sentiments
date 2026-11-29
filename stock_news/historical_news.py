"""Add date-only IN-FINews headlines to a scored Yahoo sentiment dataset."""

import argparse
from bisect import bisect_left
import hashlib
import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from stock_news.features import load_prices
from stock_news.sentiment import (
    MODEL_ID, MODEL_REVISION, PROBABILITIES, SENTIMENT_COLUMNS, aggregate_news, merge_split, read_json,
    score_headlines, sha256,
)
from stock_news.spec import STOCKS, snapshot_symbols
from stock_news.train import load_dataset

DATASET_MD5 = "f8f5cebe2d6fe54e5cfd8d6e43dede7c"
DATASET_DOI = "10.5281/zenodo.16991843"
EXCLUDED_AMBIGUOUS = {"BSE.NS", "ETERNAL.NS"}


def prepare_headlines(
    corpus: pd.DataFrame, sessions: dict[str, list[date]], yahoo: pd.DataFrame
) -> pd.DataFrame:
    if not {"Title", "Date", "URL"} <= set(corpus.columns):
        raise ValueError("IN-FINews input must contain Title, Date, and URL columns.")
    names = {stock.yahoo_ticker: stock.name for stock in STOCKS}
    if set(sessions) - names.keys():
        raise ValueError("Snapshot contains tickers without configured company names.")
    patterns = {
        symbol: re.compile(rf"(?<!\w){re.escape(names[symbol])}(?!\w)", re.IGNORECASE)
        for symbol in sessions if symbol not in EXCLUDED_AMBIGUOUS
    }
    existing = {
        (row.ticker, " ".join(row.headline.split()).casefold(), row.published_at_ist[:10])
        for row in yahoo.itertuples(index=False)
    }
    records = []
    for row in corpus.itertuples(index=False):
        title = " ".join(row.Title.split())
        if not title or not row.URL.strip():
            raise ValueError("IN-FINews contains an empty title or URL.")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row.Date):
            raise ValueError("IN-FINews dates must contain only YYYY-MM-DD, without a time.")
        published = date.fromisoformat(row.Date)
        for symbol, pattern in patterns.items():
            if not pattern.search(title):
                continue
            key = (symbol, title.casefold(), row.Date)
            if key in existing:
                continue
            existing.add(key)
            dates = sessions[symbol]
            if not dates or dates != sorted(set(dates)):
                raise ValueError(f"{symbol}: sessions must be sorted, unique, and nonempty.")
            if published < dates[0]:
                continue
            position = bisect_left(dates, published + timedelta(days=2))
            records.append({
                "ticker": symbol,
                "article_id": "in-finews:" + hashlib.sha256(row.URL.encode()).hexdigest(),
                "published_at_utc": "",
                "published_at_ist": "",
                "headline": title,
                "eligible_session": dates[position].isoformat() if position < len(dates) else "",
                "source": "IN-FINews",
                "published_date": row.Date,
            })
    return pd.DataFrame(records, columns=[
        "ticker", "article_id", "published_at_utc", "published_at_ist", "headline",
        "eligible_session", "source", "published_date",
    ])


def build(dataset: Path, corpus_path: Path, output: Path, model_cache: Path) -> Path:
    dataset, corpus_path = dataset.resolve(), corpus_path.resolve()
    content = corpus_path.read_bytes()
    if hashlib.md5(content, usedforsecurity=False).hexdigest() != DATASET_MD5:
        raise ValueError("Historical news file does not match the published IN-FINews dataset checksum.")
    price_splits, _ = load_dataset(dataset)
    source = read_json(dataset / "manifest.json")
    if "historical_news" in source:
        raise ValueError("Source sentiment dataset already contains historical news.")
    if source.get("model") != MODEL_ID or source.get("model_revision") != MODEL_REVISION:
        raise ValueError("Source sentiment scores were not produced by the configured FinBERT revision.")
    snapshot = Path(source["source_snapshot"])
    snapshot_manifest = read_json(snapshot / "manifest.json")
    if snapshot_manifest.get("status") != "complete":
        raise ValueError("Source snapshot must be complete.")
    symbols = snapshot_symbols(snapshot_manifest)
    sessions = {
        symbol: list(load_prices(snapshot, symbol, snapshot_manifest)["date"].dt.date)
        for symbol in symbols
    }
    yahoo = pd.read_csv(dataset / "scored_news.csv", dtype=str, keep_default_na=False)
    if not {"ticker", "headline", "published_at_ist", "eligible_session", *PROBABILITIES} <= set(yahoo.columns):
        raise ValueError("Source scored news is missing required columns.")
    for name in PROBABILITIES:
        yahoo[name] = pd.to_numeric(yahoo[name], errors="raise")
    yahoo["source"] = "Yahoo"
    yahoo["published_date"] = yahoo["published_at_ist"].str[:10]
    corpus = pd.read_csv(corpus_path, dtype=str, keep_default_na=False)
    historical = prepare_headlines(corpus, sessions, yahoo)
    if historical.empty:
        raise ValueError("No matching historical headlines found for the snapshot universe.")
    titles = historical["headline"].drop_duplicates().tolist()
    scores = score_headlines(titles, model_cache)
    if len(scores) != len(titles):
        raise ValueError("FinBERT returned a different number of scores than historical headlines.")
    by_title = dict(zip(titles, scores))
    for name in PROBABILITIES:
        historical[name] = [by_title[title][name] for title in historical["headline"]]
    scored = pd.concat([yahoo, historical], ignore_index=True)
    daily = aggregate_news(
        scored.drop(columns=list(PROBABILITIES)),
        scored.loc[:, list(PROBABILITIES)].to_dict("records"),
    )
    merged = {name: merge_split(frame.drop(columns=list(SENTIMENT_COLUMNS)), daily)
              for name, frame in price_splits.items()}
    coverage = {
        name: {"rows": len(frame), "rows_with_headlines": int((frame["headline_count"] > 0).sum())}
        for name, frame in merged.items()
    }

    run = output / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    scored.to_csv(run / "scored_news.csv", index=False)
    daily.to_csv(run / "daily_sentiment.csv", index=False)
    for name, frame in merged.items():
        frame.to_csv(run / f"{name}.csv", index=False)
    report = {
        **source,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sentiment_dataset": str(dataset),
        "historical_news": {
            "dataset": "Indian Stock Market News Dataset (IN-FINews)",
            "authors": "Sayan Chakraborty, Debaditya Barman, Abu Sufian",
            "doi": DATASET_DOI,
            "dataset_license": "CC-BY-4.0",
            "source_file": str(corpus_path),
            "matching": "case-insensitive exact configured company name in headline; BSE and Eternal excluded as ambiguous",
            "eligibility": "first observed session at least two calendar days after the date-only publication date",
            "publication_timezone": "unknown",
            "matched_ticker_headlines": len(historical),
            "unique_headlines_scored": len(titles),
            "unassigned_headlines": int((historical["eligible_session"] == "").sum()),
        },
        "input_sha256": {
            **source["input_sha256"],
            "historical_file": sha256(corpus_path),
            "previous_manifest": sha256(dataset / "manifest.json"),
            "previous_scored_news": sha256(dataset / "scored_news.csv"),
        },
        "headline_count": len(scored),
        "unassigned_headlines": int((scored["eligible_session"] == "").sum()),
        "coverage": coverage,
    }
    with (run / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Existing scored Yahoo sentiment dataset.")
    parser.add_argument("--corpus", type=Path, required=True, help="Original IN-FINews CSV.")
    parser.add_argument("--output", type=Path, default=Path("data") / "sentiment")
    parser.add_argument("--model-cache", type=Path, default=Path("data") / "model-cache")
    args = parser.parse_args()
    try:
        run = build(args.dataset, args.corpus, args.output, args.model_cache)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Historical news build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    report = read_json(run / "manifest.json")
    print(f"Sentiment dataset: {run}")
    print(f"Historical headline matches: {report['historical_news']['matched_ticker_headlines']}")
    for name, counts in report["coverage"].items():
        print(f"{name}: {counts['rows_with_headlines']} of {counts['rows']} rows have headlines.")
    print("WARNING: publication times, timezone, company relevance and point-in-time availability are unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
