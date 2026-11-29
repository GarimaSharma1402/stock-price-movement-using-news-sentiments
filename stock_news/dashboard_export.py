"""Export an interactive retrospective dashboard from a trusted local model run."""

import argparse
import json
import math
import sys
from pathlib import Path

import joblib
import pandas as pd

from stock_news.exploratory import assign_news
from stock_news.reconcile import expected_dates
from stock_news.sentiment import read_json, sha256
from stock_news.spec import STOCKS
from stock_news.train import LABELS, load_dataset


def export(report_path: Path) -> dict:
    report_path = report_path.resolve()
    report = read_json(report_path)
    if report.get("status") != "complete":
        raise ValueError("A completed model report is required.")
    model_path = report_path.parent / "model.joblib"
    if sha256(model_path) != report["model_sha256"]:
        raise ValueError("Model hash does not match the report.")
    dataset = Path(report["source_sentiment_dataset"])
    for name in ("manifest.json", "train.csv", "validation.csv", "test.csv"):
        if sha256(dataset / name) != report["input_sha256"][name]:
            raise ValueError(f"Dataset file does not match the model report: {name}.")
    splits, feature_manifest = load_dataset(dataset)
    manifest = read_json(dataset / "manifest.json")
    if "source_archive" not in feature_manifest or "source_scored_news" not in manifest:
        raise ValueError("The dashboard requires an NSE-derived exploratory dataset.")
    archive = Path(feature_manifest["source_archive"])
    archive_manifest_path = archive / "manifest.json"
    if sha256(archive_manifest_path) != feature_manifest["archive_manifest_sha256"]:
        raise ValueError("Archive manifest does not match the feature dataset.")
    archive_manifest = read_json(archive_manifest_path)
    price_frames = []
    for year in (2024, 2025, 2026):
        name = f"nse-prices-{year}.parquet"
        path = archive / name
        if sha256(path) != archive_manifest["files"][name]["sha256"]:
            raise ValueError(f"Archive price hash mismatch: {name}.")
        price_frames.append(pd.read_parquet(path, columns=["date", "symbol", "series", "close"]))
    prices = pd.concat(price_frames, ignore_index=True)
    prices = prices.loc[prices["series"] == "EQ"].copy()
    prices["date"] = pd.to_datetime(prices["date"], errors="raise").dt.strftime("%Y-%m-%d")
    prices = prices.loc[prices["symbol"].isin([ticker.removesuffix(".NS") for ticker in feature_manifest["tickers"]])]
    if prices.duplicated(["symbol", "date"]).any():
        raise ValueError("Archive contains ambiguous symbol/session prices.")

    source_news = Path(manifest["source_scored_news"])
    news_path = source_news / "scored_news.csv"
    for path, key in ((news_path, "scored_news"), (source_news / "manifest.json", "source_news_manifest")):
        if sha256(path) != manifest["input_sha256"][key]:
            raise ValueError(f"News source does not match the dataset: {path.name}.")
    news = pd.read_csv(news_path, dtype=str, keep_default_na=False)
    sessions = pd.DatetimeIndex(sorted(pd.to_datetime(list(expected_dates()))))
    news = assign_news(news, sessions, set(feature_manifest["tickers"]))
    headlines = {}
    for row in news.itertuples(index=False):
        if row.eligible_session:
            headlines.setdefault((row.ticker, row.eligible_session), []).append({
                "title": row.headline, "source": row.source, "published_date": row.published_date,
            })

    # Only load locally trusted joblib files; hashes detect mismatch, not malicious content.
    model = joblib.load(model_path)
    classes = list(model.classes_)
    if set(classes) != set(LABELS) or len(classes) != len(LABELS):
        raise ValueError("Model classes do not match the direction labels.")
    names = {stock.yahoo_ticker: stock.name for stock in STOCKS}
    companies = {ticker: {"name": names[ticker], "observations": []}
                 for ticker in sorted(feature_manifest["tickers"])}
    for split in ("validation", "test"):
        frame = splits[split].sort_values(["ticker", "date"]).copy()
        frame["symbol"] = frame["ticker"].str.removesuffix(".NS")
        frame = frame.merge(prices[["symbol", "date", "close"]], on=["symbol", "date"],
                            how="left", validate="one_to_one", sort=False)
        if frame["close"].isna().any() or (frame["close"] <= 0).any():
            raise ValueError(f"{split}: price archive is missing a usable close.")
        probabilities = model.predict_proba(frame)
        predictions = model.predict(frame)
        for row, values, prediction in zip(frame.itertuples(index=False), probabilities, predictions):
            probs = {label: float(value) for label, value in zip(classes, values)}
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probs.values()) or not math.isclose(
                sum(probs.values()), 1, abs_tol=1e-6
            ):
                raise ValueError("Model returned invalid probabilities.")
            articles = headlines.get((row.ticker, row.date), [])
            if len(articles) != row.headline_count:
                raise ValueError(f"{row.ticker} {row.date}: headline count does not match dataset.")
            companies[row.ticker]["observations"].append({
                "date": row.date, "target_date": row.target_date, "split": split,
                "close": float(row.close), "actual": row.label, "prediction": str(prediction),
                "probabilities": probs, "headline_count": int(row.headline_count),
                "sentiment_polarity": float(row.sentiment_polarity_mean) if row.headline_count else None,
                "headlines": articles,
            })
    selected = report["selected_model"]
    return {
        "schema_version": 1,
        "model": selected,
        "created_at_utc": report["created_at_utc"],
        "metrics": {name: {
            "accuracy": report[name][selected]["overall"]["accuracy"],
            "macro_f1": report[name][selected]["overall"]["macro_f1"],
            "rows": report[name][selected]["overall"]["rows"],
        } for name in ("validation", "test")},
        "training_rows": report["training_rows"],
        "training_rows_with_headlines": report["training_rows_with_headlines"],
        "excluded_tickers": feature_manifest["excluded_tickers"],
        "companies": companies,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path, help="Trusted local model report.")
    parser.add_argument("--output", required=True, type=Path, help="New dashboard JSON file; never overwritten.")
    args = parser.parse_args()
    try:
        data = export(args.report)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            file.write("\n")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"Dashboard export failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Dashboard data: {args.output}")
    print("WARNING: retrospective predictions and previously inspected test results, not live forecasts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
