import csv
import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from stock_news.ingest import clean_news, clean_prices, ingest
from stock_news.spec import STOCKS


def prices():
    return pd.DataFrame(
        {
            "Open": [100, 101, 102, 103],
            "High": [102, 103, 104, 105],
            "Low": [99, 100, 101, 102],
            "Close": [101, 102, None, 104],
            "Adj Close": [101, 102, 103, 104],
            "Volume": [1000, 1100, 1200, 1300],
        },
        index=pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
        .tz_localize("Asia/Kolkata"),
    )


def item(article_id, title, timestamp):
    return {"id": article_id, "content": {"title": title, "pubDate": timestamp}}


class IngestionTests(unittest.TestCase):
    def test_prices_reject_missing_and_incomplete_day_without_filling(self):
        frame, report = clean_prices(prices(), date(2025, 1, 1), date(2025, 1, 7), date(2025, 1, 7))
        self.assertEqual(list(frame.index), [date(2025, 1, 2), date(2025, 1, 3)])
        self.assertEqual(report["invalid_rows"], 1)
        self.assertEqual(report["current_or_future_rows"], 1)
        self.assertEqual(frame.iloc[0]["Close"], 101)

    def test_prices_reject_duplicate_dates_and_missing_columns(self):
        frame = prices()
        frame.index = pd.DatetimeIndex([frame.index[0], frame.index[0], frame.index[2], frame.index[3]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            clean_prices(frame, date(2025, 1, 1), date(2025, 1, 7), date(2025, 1, 8))
        with self.assertRaisesRegex(ValueError, "missing columns"):
            clean_prices(prices().drop(columns="Adj Close"), date(2025, 1, 1), date(2025, 1, 7), date(2025, 1, 8))

    def test_news_cleaning_keeps_cutoff_precision_and_discards_bad_data(self):
        items = [
            item("1", "  Good   news ", "2025-01-02T09:59:59Z"),
            item("1", "Same id", "2025-01-02T10:00:00Z"),
            item("2", "good news", "2025-01-02T09:59:59Z"),
            item("3", "After cutoff", "2025-01-02T10:00:00Z"),
            item("4", "Missing zone", "2025-01-02T10:00:00"),
            item("5", "Future", "2025-01-04T10:00:00Z"),
            item("6", "Outside", "2023-01-01T10:00:00Z"),
        ]
        rows, counts = clean_news(
            items, "TCS.NS", date(2024, 1, 1), date(2025, 1, 5),
            datetime(2025, 1, 3, tzinfo=timezone.utc),
            [date(2025, 1, 2), date(2025, 1, 3)],
        )
        self.assertEqual([row["headline"] for row in rows], ["Good news", "After cutoff"])
        self.assertEqual(rows[0]["published_at_ist"], "2025-01-02T15:29:59+05:30")
        self.assertEqual(rows[1]["published_at_ist"], "2025-01-02T15:30:00+05:30")
        self.assertEqual([row["eligible_session"] for row in rows], ["2025-01-02", "2025-01-03"])
        self.assertEqual((counts["duplicates"], counts["invalid_items"], counts["future_items"], counts["outside_window"]), (2, 1, 1, 1))

    def test_news_maps_weekend_and_preserves_unassigned_boundary(self):
        items = [
            item("0", "Before data", "2025-01-01T10:00:00Z"),
            item("1", "After Friday close", "2025-01-03T10:00:00Z"),
            item("2", "Weekend", "2025-01-05T05:00:00Z"),
            item("3", "After last close", "2025-01-06T10:00:00Z"),
        ]
        rows, counts = clean_news(
            items, "TCS.NS", date(2025, 1, 1), date(2025, 1, 7),
            datetime(2025, 1, 7, tzinfo=timezone.utc),
            [date(2025, 1, 3), date(2025, 1, 6)],
        )
        self.assertEqual([row["eligible_session"] for row in rows], ["", "2025-01-06", "2025-01-06", ""])
        self.assertEqual(counts["unassigned_items"], 2)

    def test_snapshot_contains_raw_clean_and_complete_manifest(self):
        news = [item("1", "Headline", "2025-01-02T09:00:00Z")]
        with tempfile.TemporaryDirectory() as folder, patch("stock_news.ingest.yf.Ticker") as ticker:
            ticker.return_value.history.return_value = prices()
            ticker.return_value.get_news.return_value = news
            run = ingest(Path(folder), date(2025, 1, 7))
            manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(len(manifest["stocks"]), 50)
            self.assertEqual(json.loads((run / "raw" / "TCS.NS-news.json").read_text(encoding="utf-8")), news)
            with (run / "clean" / "TCS.NS-news.csv").open(encoding="utf-8", newline="") as file:
                self.assertEqual(list(csv.DictReader(file))[0]["headline"], "Headline")
            self.assertEqual(manifest["stocks"]["TCS.NS"]["prices"]["invalid_rows"], 1)
            self.assertTrue(ticker.return_value.history.call_args.kwargs["keepna"])

    def test_empty_news_feed_is_recorded_without_neutral_sentiment(self):
        with tempfile.TemporaryDirectory() as folder, patch("stock_news.ingest.yf.Ticker") as ticker:
            ticker.return_value.history.return_value = prices()
            ticker.return_value.get_news.return_value = []
            with patch("stock_news.ingest.STOCKS", STOCKS[:1]):
                run = ingest(Path(folder), date(2025, 1, 7))
            manifest = json.loads((run / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["stocks"][STOCKS[0].yahoo_ticker]["news"]["clean_items"], 0)
            with (run / "clean" / f"{STOCKS[0].yahoo_ticker}-news.csv").open(newline="") as file:
                self.assertEqual(list(csv.DictReader(file)), [])

    def test_failed_snapshot_is_marked_incomplete(self):
        with tempfile.TemporaryDirectory() as folder, patch("stock_news.ingest.yf.Ticker") as ticker:
            ticker.return_value.history.return_value = prices().drop(columns="Close")
            with self.assertRaisesRegex(ValueError, "missing columns"):
                ingest(Path(folder), date(2025, 1, 7))
            run = next(Path(folder).iterdir())
            self.assertEqual(json.loads((run / "manifest.json").read_text())["status"], "incomplete")
            self.assertTrue((run / "raw" / f"{STOCKS[0].yahoo_ticker}-prices.csv").exists())


if __name__ == "__main__":
    unittest.main()
