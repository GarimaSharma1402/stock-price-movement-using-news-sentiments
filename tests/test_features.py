import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock_news.features import FEATURE_COLUMNS, build, check_known_sessions, load_prices, price_features, split_by_date
from stock_news.spec import STOCKS


def example_prices():
    dates = pd.bdate_range("2025-01-01", periods=100)
    return pd.DataFrame({
        "date": dates,
        "Close": [100.0 + index for index in range(len(dates))],
        "Volume": [1000 + index * 2 for index in range(len(dates))],
        "Dividends": [0.0] * len(dates),
        "Stock Splits": [0.0] * len(dates),
    })


class FeatureTests(unittest.TestCase):
    def test_known_holiday_cannot_be_used_as_a_session(self):
        dates = pd.Series(pd.to_datetime(["2026-01-14", "2026-01-15", "2026-01-16"]))
        with self.assertRaisesRegex(ValueError, "known NSE trading holidays: 2026-01-15"):
            check_known_sessions(dates, "TCS.NS")
        check_known_sessions(dates[dates != pd.Timestamp("2026-01-15")], "TCS.NS")

    def test_known_special_sessions_must_be_present_within_each_history(self):
        dates = pd.Series(pd.to_datetime(["2026-01-30", "2026-02-02", "2026-11-06", "2026-11-09"]))
        with self.assertRaisesRegex(ValueError, "2026-02-01, 2026-11-08"):
            check_known_sessions(dates, "TCS.NS")
        complete = pd.concat([dates, pd.Series(pd.to_datetime(["2026-02-01", "2026-11-08"]))])
        with self.assertRaisesRegex(ValueError, "closing auction ended after 15:30"):
            check_known_sessions(complete, "TCS.NS")
        check_known_sessions(complete[complete < pd.Timestamp("2026-11-08")], "TCS.NS")
        check_known_sessions(pd.Series(pd.to_datetime(["2026-02-02", "2026-02-03"])), "TCS.NS")

    def test_features_use_only_information_at_or_before_each_date(self):
        original = example_prices()
        changed = original.copy()
        changed.loc[51:, "Close"] *= 0.5
        changed.loc[51:, "Volume"] *= 3
        first = price_features(original, "TCS.NS").set_index("date")
        second = price_features(changed, "TCS.NS").set_index("date")
        target = original.loc[50, "date"]
        pd.testing.assert_series_equal(first.loc[target, list(FEATURE_COLUMNS)],
                                       second.loc[target, list(FEATURE_COLUMNS)])
        self.assertNotEqual(first.loc[target, "label"], second.loc[target, "label"])
        self.assertNotIn(original.loc[99, "date"], first.index)

    def test_excludes_action_target_and_windows_including_action(self):
        prices = example_prices()
        prices.loc[50, "Dividends"] = 1.0
        result = price_features(prices, "TCS.NS").set_index("date")
        self.assertIn(prices.loc[48, "date"], result.index)
        for index in range(49, 71):
            self.assertNotIn(prices.loc[index, "date"], result.index)
        self.assertIn(prices.loc[71, "date"], result.index)

    def test_splits_purge_labels_crossing_boundaries_for_all_tickers(self):
        prices = example_prices()
        frames = [price_features(prices, symbol) for symbol in ("A", "B")]
        parts, meta = split_by_date(frames, prices["date"])
        val_start = pd.Timestamp(meta["validation_start"])
        test_start = pd.Timestamp(meta["test_start"])
        self.assertTrue((parts["train"]["target_date"] < val_start).all())
        self.assertTrue((parts["validation"]["target_date"] < test_start).all())
        self.assertTrue((parts["test"]["date"] >= test_start).all())
        self.assertEqual(meta["boundary_rows_purged"], 4)
        self.assertTrue(set(parts["train"]["date"]).isdisjoint(set(parts["validation"]["date"])))
        self.assertTrue(set(parts["validation"]["date"]).isdisjoint(set(parts["test"]["date"])))

    def test_rejects_dropped_observed_session(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "clean").mkdir()
            (root / "raw").mkdir()
            prices = example_prices()
            prices.drop(index=30).to_csv(root / "clean" / "TCS.NS-prices.csv", index=False)
            raw = prices.rename(columns={"date": "timestamp"})
            raw["timestamp"] = raw["timestamp"].dt.tz_localize("Asia/Kolkata")
            raw.to_csv(root / "raw" / "TCS.NS-prices.csv", index=False)
            manifest = {"stocks": {"TCS.NS": {"prices": {
                "first_date": prices["date"].min().date().isoformat(),
                "last_date": prices["date"].max().date().isoformat(),
            }}}}
            with self.assertRaisesRegex(ValueError, "missing or rejected"):
                load_prices(root, "TCS.NS", manifest)

    def test_zero_volume_bar_cannot_supply_a_direction_label(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "clean").mkdir()
            (root / "raw").mkdir()
            prices = example_prices()
            prices.loc[30, "Volume"] = 0
            prices[["date", "Close", "Volume"]].to_csv(root / "clean" / "TCS.NS-prices.csv", index=False)
            raw = prices.rename(columns={"date": "timestamp"})
            raw["timestamp"] = raw["timestamp"].dt.tz_localize("Asia/Kolkata")
            raw.to_csv(root / "raw" / "TCS.NS-prices.csv", index=False)
            manifest = {"stocks": {"TCS.NS": {"prices": {
                "first_date": prices["date"].min().date().isoformat(),
                "last_date": prices["date"].max().date().isoformat(),
            }}}}
            with self.assertRaisesRegex(ValueError, "zero-volume price bars"):
                load_prices(root, "TCS.NS", manifest)

    def test_end_to_end_output_records_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            snapshot = root / "snapshot"
            (snapshot / "raw").mkdir(parents=True)
            (snapshot / "clean").mkdir()
            frame = example_prices()
            stocks = {}
            for stock in STOCKS[:3]:
                symbol = stock.yahoo_ticker
                frame[["date", "Close", "Volume"]].to_csv(snapshot / "clean" / f"{symbol}-prices.csv", index=False)
                raw = frame.rename(columns={"date": "timestamp"}).copy()
                raw["timestamp"] = raw["timestamp"].dt.tz_localize("Asia/Kolkata")
                raw.to_csv(snapshot / "raw" / f"{symbol}-prices.csv", index=False)
                stocks[symbol] = {"prices": {
                    "first_date": frame["date"].min().date().isoformat(),
                    "last_date": frame["date"].max().date().isoformat(),
                }}
            (snapshot / "manifest.json").write_text(json.dumps({"status": "complete", "stocks": stocks}))
            run = build(snapshot, root / "output")
            report = json.loads((run / "manifest.json").read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["source_sha256"]), 7)
            for name in ("train", "validation", "test"):
                result = pd.read_csv(run / f"{name}.csv")
                self.assertEqual(len(result), report["splits"]["rows"][name])
                self.assertEqual(set(result["ticker"]), {stock.yahoo_ticker for stock in STOCKS[:3]})

    def test_different_start_dates_are_allowed_but_internal_gaps_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            snapshot = root / "snapshot"
            (snapshot / "raw").mkdir(parents=True)
            (snapshot / "clean").mkdir()
            stocks = {}
            for symbol, frame in (("TCS.NS", example_prices()), ("INFY.NS", example_prices().iloc[10:])):
                frame[["date", "Close", "Volume"]].to_csv(snapshot / "clean" / f"{symbol}-prices.csv", index=False)
                raw = frame.rename(columns={"date": "timestamp"}).copy()
                raw["timestamp"] = raw["timestamp"].dt.tz_localize("Asia/Kolkata")
                raw.to_csv(snapshot / "raw" / f"{symbol}-prices.csv", index=False)
                stocks[symbol] = {"prices": {
                    "first_date": frame["date"].min().date().isoformat(),
                    "last_date": frame["date"].max().date().isoformat(),
                }}
            (snapshot / "manifest.json").write_text(json.dumps({"status": "complete", "stocks": stocks}))
            run = build(snapshot, root / "output")
            self.assertEqual(set(pd.read_csv(run / "train.csv")["ticker"]), {"TCS.NS", "INFY.NS"})
            report = json.loads((run / "manifest.json").read_text())
            self.assertGreater(report["splits"]["rows_by_ticker"]["train"]["INFY.NS"], 0)
            for kind in ("raw", "clean"):
                path = snapshot / kind / "INFY.NS-prices.csv"
                pd.read_csv(path).drop(index=30).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "INFY.NS: missing observed sessions"):
                build(snapshot, root / "output")

            frame = example_prices().iloc[-20:]
            frame[["date", "Close", "Volume"]].to_csv(snapshot / "clean" / "INFY.NS-prices.csv", index=False)
            raw = frame.rename(columns={"date": "timestamp"}).copy()
            raw["timestamp"] = raw["timestamp"].dt.tz_localize("Asia/Kolkata")
            raw.to_csv(snapshot / "raw" / "INFY.NS-prices.csv", index=False)
            stocks["INFY.NS"]["prices"]["first_date"] = frame["date"].min().date().isoformat()
            (snapshot / "manifest.json").write_text(json.dumps({"status": "complete", "stocks": stocks}))
            with self.assertRaisesRegex(ValueError, "No usable price features for: INFY.NS"):
                build(snapshot, root / "output")


if __name__ == "__main__":
    unittest.main()
