import hashlib
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from stock_news.features import FEATURE_COLUMNS
from stock_news.historical_news import build, prepare_headlines
from stock_news.sentiment import MODEL_ID, MODEL_REVISION, SENTIMENT_COLUMNS


class HistoricalNewsTests(unittest.TestCase):
    def test_date_only_news_is_delayed_and_deduplicated(self):
        sessions = {
            "INFY.NS": [date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)],
            "BSE.NS": [date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)],
        }
        yahoo = pd.DataFrame([{
            "ticker": "INFY.NS", "headline": "Infosys repeated",
            "published_at_ist": "2025-01-03T14:00:00+05:30",
        }])
        corpus = pd.DataFrame([
            {"Title": "Infosys update", "Date": "2025-01-03", "URL": "https://example.org/1"},
            {"Title": "Infosys repeated", "Date": "2025-01-03", "URL": "https://example.org/2"},
            {"Title": "BSE news", "Date": "2025-01-03", "URL": "https://example.org/3"},
            {"Title": "Infosys late", "Date": "2025-01-07", "URL": "https://example.org/4"},
        ])
        result = prepare_headlines(corpus, sessions, yahoo)
        self.assertEqual(result["headline"].tolist(), ["Infosys update", "Infosys late"])
        self.assertEqual(result["eligible_session"].tolist(), ["2025-01-06", ""])
        self.assertEqual(result["published_at_utc"].tolist(), ["", ""])
        self.assertEqual(result["published_at_ist"].tolist(), ["", ""])
        self.assertEqual(result["published_date"].tolist(), ["2025-01-03", "2025-01-07"])

    def test_unknown_time_format_is_rejected(self):
        corpus = pd.DataFrame([{"Title": "Infosys update", "Date": "2025-01-03T10:00", "URL": "x"}])
        sessions = {"INFY.NS": [date(2025, 1, 3)]}
        yahoo = pd.DataFrame(columns=["ticker", "headline", "published_at_ist"])
        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            prepare_headlines(corpus, sessions, yahoo)

    def test_build_merges_date_only_scores_with_existing_yahoo_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sentiment"
            source.mkdir()
            snapshot = root / "snapshot"
            snapshot.mkdir()
            (snapshot / "manifest.json").write_text(json.dumps({
                "status": "complete", "stocks": {"INFY.NS": {}},
            }))
            (source / "manifest.json").write_text(json.dumps({
                "status": "complete", "source_snapshot": str(snapshot),
                "model": MODEL_ID, "model_revision": MODEL_REVISION, "input_sha256": {},
            }))
            pd.DataFrame([{
                "ticker": "INFY.NS", "article_id": "yahoo",
                "published_at_utc": "2025-01-06T09:00:00+00:00",
                "published_at_ist": "2025-01-06T14:30:00+05:30",
                "headline": "Yahoo headline", "eligible_session": "2025-01-06",
                "positive": 0.6, "negative": 0.2, "neutral": 0.2,
            }]).to_csv(source / "scored_news.csv", index=False)
            corpus = root / "input.csv"
            pd.DataFrame([{
                "Title": "Infosys update", "Date": "2025-01-03", "URL": "https://example.org/news",
            }]).to_csv(corpus, index=False)
            frame = pd.DataFrame([{
                "ticker": "INFY.NS", "date": "2025-01-06", "target_date": "2025-01-07",
                **{column: 0.0 for column in FEATURE_COLUMNS}, "label": "Up",
                "headline_count": 1, **{column: 0.0 for column in SENTIMENT_COLUMNS[1:]},
            }])
            prices = pd.DataFrame({"date": pd.to_datetime(["2025-01-03", "2025-01-06", "2025-01-07"])})
            checksum = hashlib.md5(corpus.read_bytes(), usedforsecurity=False).hexdigest()
            with (
                patch("stock_news.historical_news.DATASET_MD5", checksum),
                patch("stock_news.historical_news.load_dataset", return_value=(
                    {name: frame for name in ("train", "validation", "test")}, {}
                )),
                patch("stock_news.historical_news.load_prices", return_value=prices),
                patch("stock_news.historical_news.score_headlines", return_value=[
                    {"positive": 0.1, "negative": 0.8, "neutral": 0.1}
                ]),
            ):
                run = build(source, corpus, root / "output", root / "cache")
            merged = pd.read_csv(run / "train.csv")
            self.assertEqual(merged.loc[0, "headline_count"], 2)
            self.assertAlmostEqual(merged.loc[0, "sentiment_positive_mean"], 0.35)
            scored = pd.read_csv(run / "scored_news.csv", keep_default_na=False)
            external = scored.loc[scored["source"] == "IN-FINews"].iloc[0]
            self.assertEqual(external["published_at_utc"], "")
            self.assertEqual(external["eligible_session"], "2025-01-06")


if __name__ == "__main__":
    unittest.main()
