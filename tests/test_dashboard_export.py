import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from stock_news.dashboard_export import export
from stock_news.sentiment import sha256


class ExampleModel:
    classes_ = np.array(["Down", "Neutral", "Up"])

    def predict_proba(self, frame):
        return np.tile([0.2, 0.3, 0.5], (len(frame), 1))

    def predict(self, frame):
        return np.repeat("Up", len(frame))


class DashboardExportTests(unittest.TestCase):
    def setup_inputs(self, root):
        model_dir, dataset, archive, news = [root / name for name in ("model", "dataset", "archive", "news")]
        for folder in (model_dir, dataset, archive, news):
            folder.mkdir()
        (model_dir / "model.joblib").write_bytes(b"trusted test model")
        for name in ("train.csv", "validation.csv", "test.csv"):
            (dataset / name).write_text("fixture", encoding="utf-8")
        archive_files = {}
        for year in (2024, 2025, 2026):
            name = f"nse-prices-{year}.parquet"
            (archive / name).write_bytes(b"fixture")
            archive_files[name] = {"sha256": sha256(archive / name)}
        (archive / "manifest.json").write_text(json.dumps({"files": archive_files}), encoding="utf-8")
        (news / "manifest.json").write_text("{}", encoding="utf-8")
        pd.DataFrame([{
            "ticker": "TCS.NS", "headline": "Example", "source": "Yahoo",
            "published_at_utc": "2026-04-24T09:00:00+00:00", "published_date": "2026-04-24",
            "positive": 0.6, "negative": 0.2, "neutral": 0.2,
        }]).to_csv(news / "scored_news.csv", index=False)
        manifest = {
            "source_scored_news": str(news),
            "input_sha256": {"scored_news": sha256(news / "scored_news.csv"),
                             "source_news_manifest": sha256(news / "manifest.json")},
        }
        (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        feature_manifest = {
            "source_archive": str(archive), "archive_manifest_sha256": sha256(archive / "manifest.json"),
            "tickers": {"TCS.NS": {}}, "excluded_tickers": {},
        }
        metrics = {"overall": {"accuracy": 0.4, "macro_f1": 0.3, "rows": 1}}
        report = {
            "status": "complete", "model_sha256": sha256(model_dir / "model.joblib"),
            "source_sentiment_dataset": str(dataset),
            "input_sha256": {name: sha256(dataset / name)
                             for name in ("manifest.json", "train.csv", "validation.csv", "test.csv")},
            "selected_model": "example", "created_at_utc": "2026-11-29T00:00:00+00:00",
            "validation": {"example": metrics}, "test": {"example": metrics},
            "training_rows": 10, "training_rows_with_headlines": 2,
        }
        path = model_dir / "report.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        splits = {
            "validation": pd.DataFrame([{"ticker": "TCS.NS", "date": "2026-04-24",
                                         "target_date": "2026-04-27", "label": "Down",
                                         "headline_count": 1, "sentiment_polarity_mean": 0.4}]),
            "test": pd.DataFrame([{"ticker": "TCS.NS", "date": "2026-08-11",
                                   "target_date": "2026-08-12", "label": "Up",
                                   "headline_count": 0, "sentiment_polarity_mean": float("nan")}]),
        }
        prices = pd.DataFrame([
            {"date": "2026-04-24", "symbol": "TCS", "series": "EQ", "close": 100.0},
            {"date": "2026-08-11", "symbol": "TCS", "series": "EQ", "close": 110.0},
        ])
        return path, splits, feature_manifest, prices

    def test_exports_model_probabilities_and_news_without_fabricating_missing_sentiment(self):
        with tempfile.TemporaryDirectory() as folder:
            path, splits, manifest, prices = self.setup_inputs(Path(folder))
            with patch("stock_news.dashboard_export.load_dataset", return_value=(splits, manifest)), \
                 patch("stock_news.dashboard_export.pd.read_parquet", side_effect=[prices.iloc[:0], prices.iloc[:0], prices]), \
                 patch("stock_news.dashboard_export.joblib.load", return_value=ExampleModel()):
                result = export(path)
            first, second = result["companies"]["TCS.NS"]["observations"]
            self.assertEqual(first["prediction"], "Up")
            self.assertEqual(first["actual"], "Down")
            self.assertEqual(first["probabilities"], {"Down": 0.2, "Neutral": 0.3, "Up": 0.5})
            self.assertEqual(first["headlines"][0]["title"], "Example")
            self.assertIsNone(second["sentiment_polarity"])
            self.assertEqual(second["headlines"], [])
            self.assertEqual(second["split"], "test")

    def test_tampered_model_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _, _, _ = self.setup_inputs(Path(folder))
            (path.parent / "model.joblib").write_bytes(b"tampered")
            with patch("stock_news.dashboard_export.joblib.load") as load:
                with self.assertRaisesRegex(ValueError, "Model hash"):
                    export(path)
                load.assert_not_called()

    def test_mismatched_news_counts_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path, splits, manifest, prices = self.setup_inputs(Path(folder))
            splits["validation"].loc[0, "headline_count"] = 2
            with patch("stock_news.dashboard_export.load_dataset", return_value=(splits, manifest)), \
                 patch("stock_news.dashboard_export.pd.read_parquet", side_effect=[prices.iloc[:0], prices.iloc[:0], prices]), \
                 patch("stock_news.dashboard_export.joblib.load", return_value=ExampleModel()):
                with self.assertRaisesRegex(ValueError, "headline count"):
                    export(path)


if __name__ == "__main__":
    unittest.main()
