import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from stock_news.features import build as build_prices
from stock_news.sentiment import aggregate_news, build, load_headlines, merge_split
from stock_news.spec import STOCKS


class SentimentTests(unittest.TestCase):
    def test_aggregation_and_missing_news_are_not_neutral(self):
        news = pd.DataFrame([
            {"ticker": "TCS.NS", "eligible_session": "2025-01-03", "headline": "First"},
            {"ticker": "TCS.NS", "eligible_session": "2025-01-03", "headline": "Second"},
            {"ticker": "TCS.NS", "eligible_session": "", "headline": "Unassigned"},
        ])
        scores = [
            {"positive": 0.8, "negative": 0.1, "neutral": 0.1},
            {"positive": 0.2, "negative": 0.6, "neutral": 0.2},
            {"positive": 0.1, "negative": 0.8, "neutral": 0.1},
        ]
        daily = aggregate_news(news, scores)
        row = daily.iloc[0]
        self.assertEqual(row["headline_count"], 2)
        self.assertAlmostEqual(row["sentiment_polarity_mean"], 0.15)
        self.assertAlmostEqual(row["sentiment_polarity_std"], 0.55)
        from stock_news.features import FEATURE_COLUMNS
        prices = pd.DataFrame([
            {"ticker": "TCS.NS", "date": date, "target_date": "2025-01-06", "label": "Up",
             **{name: 0.0 for name in FEATURE_COLUMNS}}
            for date in ("2025-01-02", "2025-01-03")
        ])
        result = merge_split(prices, daily)
        self.assertEqual(list(result["headline_count"]), [0, 2])
        self.assertTrue(pd.isna(result.loc[0, "sentiment_neutral_mean"]))

    def test_invalid_probabilities_fail(self):
        news = pd.DataFrame([{"ticker": "TCS.NS", "eligible_session": "2025-01-03", "headline": "Test"}])
        for scores in (
            [],
            [{"positive": 0.8, "negative": 0.8, "neutral": 0.1}],
            [{"positive": float("nan"), "negative": 0.0, "neutral": 1.0}],
        ):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                aggregate_news(news, scores)

    def test_cutoff_alignment_is_checked_not_trusted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "clean").mkdir()
            manifest = {"stocks": {}}
            sessions = pd.DataFrame({"date": pd.to_datetime(["2025-01-02", "2025-01-03"])})
            for stock in STOCKS:
                symbol = stock.yahoo_ticker
                manifest["stocks"][symbol] = {"news": {"fetched_at_utc": "2025-01-04T00:00:00+00:00"}}
                pd.DataFrame([{
                    "ticker": symbol, "article_id": "id", "published_at_utc": "2025-01-02T10:00:00+00:00",
                    "published_at_ist": "2025-01-02T15:30:00+05:30",
                    "headline": "Headline", "eligible_session": "2025-01-02",
                }]).to_csv(root / "clean" / f"{symbol}-news.csv", index=False)
            with patch("stock_news.sentiment.load_prices", return_value=sessions):
                with self.assertRaisesRegex(ValueError, "cutoff"):
                    load_headlines(root, manifest)

    def test_build_merges_without_changing_split_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            snapshot = root / "snapshot"
            (snapshot / "raw").mkdir(parents=True)
            (snapshot / "clean").mkdir()
            dates = pd.bdate_range("2025-01-01", periods=100)
            frame = pd.DataFrame({
                "date": dates, "Close": [100.0 + index for index in range(100)],
                "Volume": [1000 + index for index in range(100)],
                "Dividends": [0.0] * 100, "Stock Splits": [0.0] * 100,
            })
            stocks = {}
            for stock in STOCKS:
                symbol = stock.yahoo_ticker
                frame[["date", "Close", "Volume"]].to_csv(snapshot / "clean" / f"{symbol}-prices.csv", index=False)
                raw = frame.rename(columns={"date": "timestamp"}).copy()
                raw["timestamp"] = raw["timestamp"].dt.tz_localize("Asia/Kolkata")
                raw.to_csv(snapshot / "raw" / f"{symbol}-prices.csv", index=False)
                published = dates[25]
                news = pd.DataFrame([{
                    "ticker": symbol, "article_id": "id",
                    "published_at_utc": f"{published:%Y-%m-%d}T09:00:00+00:00",
                    "published_at_ist": f"{published:%Y-%m-%d}T14:30:00+05:30",
                    "headline": "Headline", "eligible_session": published.strftime("%Y-%m-%d"),
                }])
                if stock == STOCKS[0]:
                    news = news.iloc[0:0]
                news.to_csv(snapshot / "clean" / f"{symbol}-news.csv", index=False)
                stocks[symbol] = {"prices": {
                    "first_date": dates.min().date().isoformat(),
                    "last_date": dates.max().date().isoformat(),
                }, "news": {"fetched_at_utc": "2026-01-01T00:00:00+00:00"}}
            (snapshot / "manifest.json").write_text(json.dumps({"status": "complete", "stocks": stocks}))
            features = build_prices(snapshot, root / "features")
            score = {"positive": 0.6, "negative": 0.2, "neutral": 0.2}
            with patch("stock_news.sentiment.score_headlines", return_value=[score] * 49):
                run = build(snapshot, features, root / "out")
            report = json.loads((run / "manifest.json").read_text())
            self.assertEqual(report["headline_count"], 49)
            self.assertEqual(report["coverage"]["train"]["rows_with_headlines"], 49)
            self.assertEqual(report["coverage"]["test"]["rows_with_headlines"], 0)
            train = pd.read_csv(run / "train.csv")
            no_news = train.loc[train["ticker"] == STOCKS[0].yahoo_ticker]
            self.assertTrue((no_news["headline_count"] == 0).all())
            self.assertTrue(no_news["sentiment_positive_mean"].isna().all())
            for name in ("train", "validation", "test"):
                self.assertEqual(len(pd.read_csv(run / f"{name}.csv")), len(pd.read_csv(features / f"{name}.csv")))
            train_path = features / "train.csv"
            train = pd.read_csv(train_path)
            train.loc[0, "target_date"] = report["created_at_utc"][:10]
            train.to_csv(train_path, index=False)
            with self.assertRaisesRegex(ValueError, "cross chronological"):
                build(snapshot, features, root / "out")
            (snapshot / "clean" / f"{STOCKS[0].yahoo_ticker}-prices.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "does not match"):
                build(snapshot, features, root / "out")


if __name__ == "__main__":
    unittest.main()
