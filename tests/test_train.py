import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from stock_news.features import FEATURE_COLUMNS, SESSION_CHECK_VERSION, add_price_features
from stock_news.sentiment import SENTIMENT_COLUMNS, sha256
from stock_news.train import LABELS, load_dataset, partition_tickers, train


def write_dataset(root):
    features = root / "features"
    dataset = root / "sentiment"
    features.mkdir()
    dataset.mkdir()
    dates = {
        "train": ("2025-01-02", "2025-01-03", "2025-01-06"),
        "validation": ("2025-02-03", "2025-02-04", "2025-02-05"),
        "test": ("2025-03-03", "2025-03-04", "2025-03-05"),
    }
    counts = {}
    hashes = {}
    for name, days in dates.items():
        rows = []
        for ticker_index in range(6):
            for index, day in enumerate(days):
                has_news = index == 1
                rows.append({
                    "ticker": f"COMPANY{ticker_index}.NS",
                    "date": day,
                    "target_date": (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    **{column: float(ticker_index + index) for column in FEATURE_COLUMNS},
                    "label": LABELS[index],
                    "headline_count": int(has_news),
                    **dict(zip(SENTIMENT_COLUMNS[1:],
                               (0.6, 0.2, 0.2, 0.4, 0.0) if has_news else (None,) * 5)),
                })
        frame = pd.DataFrame(rows)
        frame.drop(columns=list(SENTIMENT_COLUMNS)).to_csv(features / f"{name}.csv", index=False)
        frame.to_csv(dataset / f"{name}.csv", index=False)
        counts[name] = {"rows": len(frame), "rows_with_headlines": 6}
        hashes[f"prices:{name}"] = sha256(features / f"{name}.csv")
    feature_manifest = {
        "status": "complete",
        "session_check": SESSION_CHECK_VERSION,
        "splits": {
            "validation_start": "2025-02-03", "test_start": "2025-03-03",
            "rows": {name: counts[name]["rows"] for name in dates},
        },
    }
    (features / "manifest.json").write_text(json.dumps(feature_manifest), encoding="utf-8")
    hashes["price_manifest"] = sha256(features / "manifest.json")
    sentiment_manifest = {
        "status": "complete", "source_price_features": str(features),
        "model": "example", "model_revision": "example", "model_license": "example",
        "input_sha256": hashes, "coverage": counts,
    }
    (dataset / "manifest.json").write_text(json.dumps(sentiment_manifest), encoding="utf-8")
    return dataset, features


class TrainingTests(unittest.TestCase):
    def test_old_features_without_session_check_cannot_be_trained(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset, features = write_dataset(Path(folder))
            path = features / "manifest.json"
            manifest = json.loads(path.read_text())
            del manifest["session_check"]
            path.write_text(json.dumps(manifest), encoding="utf-8")
            sentiment_path = dataset / "manifest.json"
            sentiment = json.loads(sentiment_path.read_text())
            sentiment["input_sha256"]["price_manifest"] = sha256(path)
            sentiment_path.write_text(json.dumps(sentiment), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lack the current session and volume checks"):
                load_dataset(dataset)

    def test_company_holdout_and_saved_pipeline_use_training_data_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, _ = write_dataset(root)
            splits, _ = load_dataset(dataset)
            seen, held_out = partition_tickers(splits)
            self.assertFalse(set(seen) & set(held_out))
            run = train(dataset, root / "models")
            report = json.loads((run / "report.json").read_text())
            self.assertEqual(report["held_out_tickers"], held_out)
            self.assertEqual(report["training_rows"], len(splits["train"].loc[splits["train"]["ticker"].isin(seen)]))
            self.assertEqual(set(report["test"]), {
                "majority", "price_logistic", "combined_logistic",
                "price_extra_trees", "combined_extra_trees", "price_boosted", "combined_boosted",
            })
            model = joblib.load(run / "model.joblib")
            imputer = model.named_steps["preprocess"].named_transformers_["features"].named_steps["impute"]
            training = splits["train"].loc[splits["train"]["ticker"].isin(seen)]
            self.assertEqual(imputer.statistics_[0], training[FEATURE_COLUMNS[0]].median())
            self.assertEqual(len(model.predict(splits["test"])), len(splits["test"]))

    def test_test_labels_do_not_choose_or_fit_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, features = write_dataset(root)
            first = train(dataset, root / "models")
            for path in (dataset / "test.csv", features / "test.csv"):
                frame = pd.read_csv(path)
                frame["label"] = frame["label"].map({"Down": "Up", "Up": "Down", "Neutral": "Neutral"})
                frame.to_csv(path, index=False)
            manifest_path = dataset / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["input_sha256"]["prices:test"] = sha256(features / "test.csv")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            second = train(dataset, root / "models")
            a, b = [json.loads((run / "report.json").read_text()) for run in (first, second)]
            self.assertEqual(a["selected_model"], b["selected_model"])
            self.assertEqual(a["selection_scores"], b["selection_scores"])
            self.assertEqual(a["model_sha256"], b["model_sha256"])

    def test_tampered_prices_and_missing_training_news_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, _ = write_dataset(root)
            path = dataset / "validation.csv"
            frame = pd.read_csv(path)
            frame.loc[0, FEATURE_COLUMNS[0]] = 999
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "merged price rows do not match"):
                load_dataset(dataset)

            path = dataset / "train.csv"
            frame = pd.read_csv(path)
            frame["headline_count"] = 0
            frame.loc[:, list(SENTIMENT_COLUMNS[1:])] = float("nan")
            frame.to_csv(path, index=False)
            manifest_path = dataset / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["coverage"]["train"]["rows_with_headlines"] = 0
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            # Restore validation so this test reaches the missing-news check.
            validation = pd.read_csv(path.parent.parent / "features" / "validation.csv")
            validation["headline_count"] = [int(i % 3 == 1) for i in range(len(validation))]
            for column, value in zip(SENTIMENT_COLUMNS[1:], (0.6, 0.2, 0.2, 0.4, 0.0)):
                validation[column] = validation["headline_count"].map({0: float("nan"), 1: value})
            validation.to_csv(dataset / "validation.csv", index=False)
            with self.assertRaisesRegex(ValueError, "No training headlines"):
                train(dataset, root / "models")

    def test_invalid_sentiment_probabilities_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset, _ = write_dataset(Path(folder))
            path = dataset / "train.csv"
            frame = pd.read_csv(path)
            frame.loc[1, "sentiment_positive_mean"] = 1.5
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "invalid sentiment probabilities"):
                load_dataset(dataset)

    def test_engineered_features_do_not_depend_on_other_rows(self):
        frame = pd.DataFrame([
            {name: float(i + offset) for i, name in enumerate(FEATURE_COLUMNS)}
            for offset in (0, 10)
        ])
        result = add_price_features(frame)
        changed = frame.copy()
        changed.loc[1, :] = 9999
        pd.testing.assert_series_equal(result.loc[0], add_price_features(changed).loc[0])

    def test_engineered_pipeline_is_loadable_after_cli_training(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            script = """
import joblib
import pandas as pd
import runpy
import sys
m = runpy.run_module('stock_news.train', run_name='not_an_importable_module')
columns = m['FEATURE_COLUMNS']
x = pd.DataFrame([{name: float(i) for name in columns} for i in range(60)])
y = ['Down', 'Neutral', 'Up'] * 20
model = m['make_model'](columns, kind='extra_trees', engineer=True)
model.fit(x, y)
joblib.dump(model, sys.argv[1])
"""
            subprocess.run([sys.executable, "-c", script, str(path)], check=True, capture_output=True, text=True)
            model = joblib.load(path)
            sample = pd.DataFrame([{name: 0.0 for name in FEATURE_COLUMNS}])
            self.assertEqual(len(model.predict(sample)), 1)


if __name__ == "__main__":
    unittest.main()
