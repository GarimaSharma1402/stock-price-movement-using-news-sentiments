import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from stock_news.features import FEATURE_COLUMNS
from stock_news.rescore_news import NEWS_MODEL, NEWS_REVISION, build
from stock_news.sentiment import MODEL_ID, MODEL_REVISION, aggregate_news, merge_split


class RescoreNewsTests(unittest.TestCase):
    def test_rescoring_preserves_rows_and_missing_news(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sentiment"
            source.mkdir()
            news = pd.DataFrame([{
                "ticker": "TCS.NS", "headline": "Headline",
                "eligible_session": "2025-01-03", "published_at_utc": "2025-01-03T08:00:00+00:00",
            }])
            original_score = {"positive": 0.6, "negative": 0.2, "neutral": 0.2}
            scored = pd.concat([news, pd.DataFrame([original_score])], axis=1)
            scored.to_csv(source / "scored_news.csv", index=False)
            (source / "manifest.json").write_text(json.dumps({
                "status": "complete", "model": MODEL_ID, "model_revision": MODEL_REVISION,
                "headline_count": 1, "input_sha256": {},
            }), encoding="utf-8")
            prices = pd.DataFrame([{
                "ticker": "TCS.NS", "date": day, "target_date": "2025-01-06", "label": "Up",
                **{column: 0.0 for column in FEATURE_COLUMNS},
            } for day in ("2025-01-02", "2025-01-03")])
            original = merge_split(prices, aggregate_news(news, [original_score]))
            splits = {name: original for name in ("train", "validation", "test")}
            alternative = {"positive": 0.1, "negative": 0.8, "neutral": 0.1}
            with (
                patch("stock_news.rescore_news.load_dataset", return_value=(splits, {})),
                patch("stock_news.rescore_news.score_headlines_with_model", return_value=[alternative]) as score,
            ):
                run = build(source, root / "output", root / "cache")
            score.assert_called_once_with(["Headline"], root / "cache", NEWS_MODEL, NEWS_REVISION)
            result = pd.read_csv(run / "train.csv")
            self.assertEqual(len(result), 2)
            self.assertEqual(result["headline_count"].tolist(), [0, 1])
            self.assertTrue(pd.isna(result.loc[0, "sentiment_positive_mean"]))
            self.assertAlmostEqual(result.loc[1, "sentiment_negative_mean"], 0.8)
            report = json.loads((run / "manifest.json").read_text())
            self.assertEqual((report["model"], report["model_revision"]), (NEWS_MODEL, NEWS_REVISION))

    def test_mismatched_original_sentiment_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sentiment"
            source.mkdir()
            news = pd.DataFrame([{
                "ticker": "TCS.NS", "headline": "Headline", "eligible_session": "2025-01-03",
            }])
            score = {"positive": 0.6, "negative": 0.2, "neutral": 0.2}
            pd.concat([news, pd.DataFrame([score])], axis=1).to_csv(source / "scored_news.csv", index=False)
            (source / "manifest.json").write_text(json.dumps({
                "model": MODEL_ID, "model_revision": MODEL_REVISION,
                "headline_count": 1, "input_sha256": {},
            }), encoding="utf-8")
            prices = pd.DataFrame([{
                "ticker": "TCS.NS", "date": "2025-01-03", "target_date": "2025-01-06", "label": "Up",
                **{column: 0.0 for column in FEATURE_COLUMNS},
            }])
            frame = merge_split(prices, aggregate_news(news, [score]))
            frame.loc[0, "sentiment_positive_mean"] = 0.7
            with patch("stock_news.rescore_news.load_dataset", return_value=({"train": frame}, {})):
                with self.assertRaisesRegex(ValueError, "sentiment rows do not match"):
                    build(source, root / "output", root / "cache")


if __name__ == "__main__":
    unittest.main()
