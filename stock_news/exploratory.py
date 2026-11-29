"""Build an explicitly retrospective dataset from the audited NSE-derived archive."""

import argparse
from bisect import bisect_left, bisect_right
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from stock_news.features import (
    EXPLORATORY_SESSION_CHECK_VERSION, FEATURE_COLUMNS, price_features, split_by_date,
)
from stock_news.reconcile import WINDOW_END, WINDOW_START, audit, expected_dates
from stock_news.sentiment import PROBABILITIES, SENTIMENT_COLUMNS, aggregate_news, merge_split, read_json, sha256
from stock_news.spec import MARKET_TIMEZONE


def aligned_prices(prices: pd.DataFrame, actions: set[pd.Timestamp], sessions: pd.DatetimeIndex) -> pd.DataFrame:
    if prices["date"].duplicated().any() or not set(prices["date"]).issubset(set(sessions)):
        raise ValueError("Duplicate prices or prices outside the expected calendar.")
    frame = prices.set_index("date").reindex(sessions).rename_axis("date").reset_index()
    for column in ("close", "volume", "prev_close"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    invalid = (
        frame["close"].isna() | frame["volume"].isna() | frame["prev_close"].isna()
        | ~frame["close"].map(lambda x: pd.notna(x) and float("-inf") < x < float("inf"))
        | ~frame["volume"].map(lambda x: pd.notna(x) and float("-inf") < x < float("inf"))
        | ~frame["prev_close"].map(lambda x: pd.notna(x) and float("-inf") < x < float("inf"))
        | (frame["close"] <= 0) | (frame["volume"] <= 0) | (frame["prev_close"] <= 0)
    )
    previous_mismatch = (frame["prev_close"] - frame["close"].shift()).abs() > 0.02
    frame.loc[invalid, ["close", "volume"]] = float("nan")
    frame["Close"], frame["Volume"] = frame["close"], frame["volume"]
    frame["Dividends"] = 0.0
    frame["Stock Splits"] = (frame["date"].isin(actions) | invalid | previous_mismatch).astype(float)
    return frame


def assign_news(news: pd.DataFrame, sessions: pd.DatetimeIndex, symbols: set[str]) -> pd.DataFrame:
    required = {"ticker", "headline", "source", "published_at_utc", "published_date", *PROBABILITIES}
    if not required <= set(news.columns):
        raise ValueError("Scored news is missing required columns.")
    days = list(sessions.date)
    cutoffs = [datetime.combine(day, time(15, 30), MARKET_TIMEZONE) for day in days]
    assigned = news.loc[news["ticker"].isin(symbols)].copy()
    if not assigned["source"].isin(["Yahoo", "IN-FINews"]).all():
        raise ValueError("Unknown news source; eligibility cannot be determined.")
    eligible = []
    for row in assigned.itertuples(index=False):
        if not str(row.headline).strip():
            raise ValueError("Empty headline in scored news.")
        if row.source == "Yahoo":
            published = datetime.fromisoformat(row.published_at_utc)
            if published.utcoffset() is None:
                raise ValueError("Yahoo publication timestamp lacks a timezone.")
            local = published.astimezone(MARKET_TIMEZONE)
            position = bisect_right(cutoffs, local)
            if local.date() < days[0]:
                position = len(days)
        else:
            published_day = date.fromisoformat(row.published_date)
            position = bisect_left(days, published_day + timedelta(days=2))
            if published_day < days[0]:
                position = len(days)
        eligible.append(days[position].isoformat() if position < len(days) else "")
    assigned["eligible_session"] = eligible
    for column in PROBABILITIES:
        assigned[column] = pd.to_numeric(assigned[column], errors="raise")
    return assigned


def aggregate_assigned_news(assigned: pd.DataFrame) -> pd.DataFrame:
    return aggregate_news(
        assigned.drop(columns=list(PROBABILITIES)),
        assigned.loc[:, list(PROBABILITIES)].to_dict("records"),
    )


def build(archive: Path, source_news: Path, output: Path) -> Path:
    archive, source_news = archive.resolve(), source_news.resolve()
    news_manifest = read_json(source_news / "manifest.json")
    if news_manifest.get("status") != "complete" or "historical_news" not in news_manifest:
        raise ValueError("A completed Yahoo plus IN-FINews scored dataset is required.")
    snapshot = Path(news_manifest["source_snapshot"])
    result = audit(archive, snapshot)
    if result["calendar"]["missing_from_archive"] or result["calendar"]["extra_in_archive"]:
        raise ValueError("Archive dates do not match the selected research calendar.")
    sessions = pd.DatetimeIndex(sorted(pd.to_datetime(list(expected_dates()))))
    prices = pd.concat([pd.read_parquet(archive / f"nse-prices-{year}.parquet")
                        for year in (2024, 2025, 2026)], ignore_index=True)
    actions = pd.concat([pd.read_parquet(archive / f"nse-actions-{year}.parquet")
                         for year in (2024, 2025, 2026)], ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"], errors="raise")
    actions["ex_date"] = pd.to_datetime(actions["ex_date"], errors="raise")
    if prices["date"].isna().any() or actions["ex_date"].isna().any():
        raise ValueError("Archive contains price or action records without dates.")
    prices = prices.loc[(prices["series"] == "EQ") & prices["date"].between(WINDOW_START, WINDOW_END)]
    frames, exclusions, counts = [], {}, {}
    for ticker, info in result["tickers"].items():
        lineage = info["candidate_lineage"]
        symbols = {row["symbol"] for row in lineage}
        identifiers = {row["isin"] for row in lineage}
        if len(symbols) != 1 or len(identifiers) != 1 or info["ambiguous_archive_dates"]:
            exclusions[ticker] = "symbol or ISIN lineage requires independent verification"
            continue
        symbol, isin = next(iter(symbols)), next(iter(identifiers))
        stock = prices.loc[(prices["symbol"] == symbol) & (prices["isin"] == isin)]
        if stock.empty:
            exclusions[ticker] = "no matching archive prices"
            continue
        events = set(actions.loc[(actions["symbol"] == symbol) | (actions["isin"] == isin), "ex_date"])
        raw = pd.read_csv(snapshot / "raw" / f"{ticker}-prices.csv")
        raw_dates = pd.to_datetime(raw["timestamp"], utc=True, errors="raise").dt.tz_convert(
            MARKET_TIMEZONE
        ).dt.tz_localize(None).dt.normalize()
        if raw_dates.isna().any():
            raise ValueError(f"{ticker}: Yahoo action records contain missing dates.")
        for column in ("Dividends", "Stock Splits"):
            raw[column] = pd.to_numeric(raw[column], errors="raise")
            if raw[column].isna().any():
                raise ValueError(f"{ticker}: Yahoo action records contain missing values.")
        events.update(raw_dates.loc[(raw["Dividends"] != 0) | (raw["Stock Splits"] != 0)])
        aligned = aligned_prices(stock, events, sessions)
        feature_rows = price_features(aligned, ticker)
        if feature_rows.empty:
            exclusions[ticker] = "no usable rows after exclusions"
            continue
        frames.append(feature_rows)
        counts[ticker] = {
            "missing_or_invalid_bars": int(aligned["Close"].isna().sum()),
            "flagged_action_or_invalid_sessions": int((aligned["Stock Splits"] != 0).sum()),
            "usable_rows": len(feature_rows),
        }
    if len(frames) < 3:
        raise ValueError("Fewer than three tickers remain after exclusions.")
    splits, metadata = split_by_date(frames, pd.Series(sessions))
    news_path = source_news / "scored_news.csv"
    news = pd.read_csv(news_path, dtype=str, keep_default_na=False)
    assigned = assign_news(news, sessions, set(counts))
    daily = aggregate_assigned_news(assigned)
    merged = {name: merge_split(frame.assign(date=frame["date"].dt.strftime("%Y-%m-%d"),
                                               target_date=frame["target_date"].dt.strftime("%Y-%m-%d")), daily)
              for name, frame in splits.items()}
    run = output / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    feature_dir, sentiment_dir = run / "features", run / "sentiment"
    feature_dir.mkdir(parents=True, exist_ok=False)
    sentiment_dir.mkdir()
    hashes = {}
    coverage = {}
    for name, frame in merged.items():
        path = feature_dir / f"{name}.csv"
        frame.drop(columns=list(SENTIMENT_COLUMNS)).to_csv(path, index=False)
        frame.to_csv(sentiment_dir / f"{name}.csv", index=False)
        hashes[f"prices:{name}"] = sha256(path)
        coverage[name] = {"rows": len(frame), "rows_with_headlines": int((frame["headline_count"] > 0).sum())}
    feature_manifest = {
        "status": "complete", "session_check": EXPLORATORY_SESSION_CHECK_VERSION,
        "source_archive": str(archive), "archive_manifest_sha256": result["archive_manifest_sha256"],
        "snapshot_manifest_sha256": result["snapshot_manifest_sha256"],
        "features": list(FEATURE_COLUMNS), "splits": metadata, "tickers": counts,
        "excluded_tickers": exclusions,
        "prediction_time": "after final close is available and no earlier than 15:30 IST",
        "label": "next expected session NSE-derived raw close-to-close; neutral within +/-0.5%",
        "limitations": [
            "Exploratory: archive data, calendar, company identity, corporate actions and publication times are not independently verified.",
            "Missing bars and all reported action dates invalidate target transitions and 21-session feature windows.",
            "The 15:30 news cutoff is conservative; actual final-close availability is not recorded.",
        ],
    }
    (feature_dir / "manifest.json").write_text(json.dumps(feature_manifest, indent=2) + "\n", encoding="utf-8")
    hashes["price_manifest"] = sha256(feature_dir / "manifest.json")
    sentiment_manifest = {
        "status": "complete", "source_price_features": str(feature_dir.resolve()),
        "source_scored_news": str(source_news), "model": news_manifest["model"],
        "model_revision": news_manifest["model_revision"], "model_license": news_manifest["model_license"],
        "input_sha256": {**hashes, "source_news_manifest": sha256(source_news / "manifest.json"),
                         "scored_news": sha256(news_path)},
        "coverage": coverage, "unassigned_headlines": int((assigned["eligible_session"] == "").sum()),
        "limitations": ["Retrospective scored news; historical feed availability and publisher rights are unverified."],
    }
    (sentiment_dir / "manifest.json").write_text(json.dumps(sentiment_manifest, indent=2) + "\n", encoding="utf-8")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--news", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data") / "exploratory")
    args = parser.parse_args()
    try:
        run = build(args.archive, args.news, args.output)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"Exploratory build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Exploratory dataset: {run}")
    print("WARNING: inputs and results are retrospective, not point-in-time validated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
