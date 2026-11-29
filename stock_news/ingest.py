"""Download and clean a local, immutable Yahoo Finance snapshot."""

import argparse
from bisect import bisect_right
import csv
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFException

from stock_news.news import parse_headline
from stock_news.spec import MARKET_TIMEZONE, NEWS_COUNT, STOCKS, historical_window, market_today

PRICE_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
NEWS_FIELDS = ("ticker", "article_id", "published_at_utc", "published_at_ist",
               "headline", "eligible_session")


def clean_prices(frame: pd.DataFrame, start: date, end: date, today: date) -> tuple[pd.DataFrame, dict]:
    missing_columns = set(PRICE_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Price data missing columns: {', '.join(sorted(missing_columns))}")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("Price data must have a timezone-aware DatetimeIndex.")
    if frame.empty:
        raise ValueError("Price response is empty.")

    cleaned = frame.loc[:, list(PRICE_COLUMNS)].copy()
    cleaned.index = cleaned.index.tz_convert(MARKET_TIMEZONE).date
    cleaned.index.name = "date"
    if cleaned.index.has_duplicates:
        raise ValueError("Price data contains duplicate trading dates; inspect the raw response.")
    cleaned = cleaned.sort_index()
    in_window = (cleaned.index >= start) & (cleaned.index <= end)
    current_day = cleaned.index >= today
    excluded_window = int((~in_window).sum())
    excluded_current = int((in_window & current_day).sum())
    cleaned = cleaned.loc[in_window & ~current_day].copy()
    for column in PRICE_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    finite = cleaned.notna() & cleaned.map(lambda value: bool(pd.notna(value) and abs(value) != float("inf")))
    valid = finite.all(axis=1)
    valid &= (cleaned[["Open", "High", "Low", "Close", "Adj Close"]] > 0).all(axis=1)
    valid &= cleaned["Volume"] >= 0
    valid &= cleaned["High"] >= cleaned[["Open", "Low", "Close"]].max(axis=1)
    valid &= cleaned["Low"] <= cleaned[["Open", "High", "Close"]].min(axis=1)
    invalid = int((~valid).sum())
    cleaned = cleaned.loc[valid]
    if cleaned.empty:
        raise ValueError("No valid completed-session prices remain after cleaning.")
    return cleaned, {
        "returned_rows": len(frame),
        "outside_window": excluded_window,
        "current_or_future_rows": excluded_current,
        "invalid_rows": invalid,
        "clean_rows": len(cleaned),
        "first_date": cleaned.index.min().isoformat(),
        "last_date": cleaned.index.max().isoformat(),
    }


def clean_news(
    items: list, ticker: str, start: date, end: date, fetched_at: datetime,
    sessions: list[date],
) -> tuple[list[dict[str, str]], dict]:
    if fetched_at.utcoffset() is None:
        raise ValueError("News retrieval time must be timezone-aware.")
    if not sessions or sessions != sorted(set(sessions)):
        raise ValueError("Price sessions must be sorted, unique, and nonempty.")
    cutoffs = [datetime.combine(day, time(15, 30), MARKET_TIMEZONE) for day in sessions]
    records: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_headlines: set[tuple[str, datetime]] = set()
    counts = {"returned_items": len(items), "invalid_items": 0, "outside_window": 0,
              "future_items": 0, "duplicates": 0}
    for item in items:
        parsed = parse_headline(item)
        if parsed is None:
            counts["invalid_items"] += 1
            continue
        title, published = parsed
        local = published.astimezone(MARKET_TIMEZONE)
        if not start <= local.date() <= end:
            counts["outside_window"] += 1
            continue
        if published > fetched_at:
            counts["future_items"] += 1
            continue
        article_id = item.get("id")
        article_id = article_id.strip() if isinstance(article_id, str) else ""
        key = (title.casefold(), published)
        if (article_id and article_id in seen_ids) or key in seen_headlines:
            counts["duplicates"] += 1
            continue
        if article_id:
            seen_ids.add(article_id)
        seen_headlines.add(key)
        position = bisect_right(cutoffs, local)
        eligible = sessions[position].isoformat() if local.date() >= sessions[0] and position < len(sessions) else ""
        records.append({
            "ticker": ticker,
            "article_id": article_id,
            "published_at_utc": published.isoformat(),
            "published_at_ist": local.isoformat(),
            "headline": title,
            "eligible_session": eligible,
        })
    records.sort(key=lambda row: row["published_at_utc"])
    counts["clean_items"] = len(records)
    counts["distinct_local_days"] = len({row["published_at_ist"][:10] for row in records})
    counts["unassigned_items"] = sum(not row["eligible_session"] for row in records)
    return records, counts


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def ingest(output: Path, today: date) -> Path:
    start, end = historical_window(today)
    run = output / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    (run / "raw").mkdir(parents=True, exist_ok=False)
    (run / "clean").mkdir()
    manifest = {
        "status": "incomplete",
        "price_window": {"start": start.isoformat(), "end": end.isoformat()},
        "news_requested_per_ticker": NEWS_COUNT,
        "market_timezone": str(MARKET_TIMEZONE),
        "yfinance_version": yf.__version__,
        "pandas_version": pd.__version__,
        "stocks": {},
    }
    manifest_path = run / "manifest.json"
    write_json(manifest_path, manifest)
    print(f"Snapshot: {run}", flush=True)
    yf.config.debug.hide_exceptions = False
    for stock in STOCKS:
        symbol = stock.yahoo_ticker
        ticker = yf.Ticker(symbol)
        prices = ticker.history(
            start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
            interval="1d", auto_adjust=False, actions=True, keepna=True,
        )
        prices_fetched_at = datetime.now(timezone.utc)
        prices.to_csv(run / "raw" / f"{symbol}-prices.csv", index_label="timestamp")
        cleaned_prices, price_counts = clean_prices(prices, start, end, today)
        cleaned_prices.to_csv(run / "clean" / f"{symbol}-prices.csv")
        items = ticker.get_news(count=NEWS_COUNT)
        fetched_at = datetime.now(timezone.utc)
        write_json(run / "raw" / f"{symbol}-news.json", items)
        observed_sessions = [
            day for day in sorted(prices.index.tz_convert(MARKET_TIMEZONE).date)
            if start <= day <= end and day < today
        ]
        headlines, news_counts = clean_news(items, symbol, start, end, fetched_at, observed_sessions)
        with (run / "clean" / f"{symbol}-news.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=NEWS_FIELDS)
            writer.writeheader()
            writer.writerows(headlines)
        manifest["stocks"][symbol] = {
            "prices": {**price_counts, "fetched_at_utc": prices_fetched_at.isoformat()},
            "news": {**news_counts, "fetched_at_utc": fetched_at.isoformat(),
                     "requested_limit_reached": len(items) >= NEWS_COUNT},
        }
        print(f"{symbol}: {price_counts['clean_rows']} price rows, {len(headlines)} headlines "
              f"on {news_counts['distinct_local_days']} distinct dates.", flush=True)
        print(f"  Dropped: {price_counts['invalid_rows']} invalid prices, "
              f"{news_counts['invalid_items']} invalid news, {news_counts['duplicates']} duplicates; "
              f"{news_counts['unassigned_items']} headlines outside observed session cutoffs.", flush=True)
        if len(items) >= NEWS_COUNT:
            print("  WARNING: requested news limit reached; older items may be omitted.", flush=True)
        if not headlines:
            print("  WARNING: no usable headlines returned; sentiment will be missing.", flush=True)
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"), help="Snapshot parent directory.")
    args = parser.parse_args()
    try:
        ingest(args.output, market_today())
    except (YFException, ValueError, OSError) as exc:
        print(f"Ingestion failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
