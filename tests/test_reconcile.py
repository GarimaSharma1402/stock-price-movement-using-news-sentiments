import unittest

import pandas as pd

from stock_news.reconcile import compare_actions, compare_direction, expected_dates, find_lineage


class ReconciliationTests(unittest.TestCase):
    def test_calendar_includes_special_sessions_and_excludes_holiday(self):
        sessions = expected_dates()
        self.assertIn("2025-02-01", sessions)
        self.assertIn("2025-10-21", sessions)
        self.assertIn("2026-02-01", sessions)
        self.assertIn("2026-11-08", sessions)
        self.assertNotIn("2026-01-15", sessions)
        self.assertNotIn("2025-10-22", sessions)

    def test_lineage_tracks_renames_and_changed_isins(self):
        history = pd.DataFrame([
            {"symbol": "OLD", "isin": "A", "valid_from": "2024-01-01", "valid_to": "2025-03-31"},
            {"symbol": "NEW", "isin": "A", "valid_from": "2025-04-01", "valid_to": "2025-06-30"},
            {"symbol": "NEW", "isin": "B", "valid_from": "2025-07-01", "valid_to": "2026-12-31"},
            {"symbol": "OTHER", "isin": "C", "valid_from": "2024-01-01", "valid_to": "2026-12-31"},
        ])
        lineage = find_lineage(history, "NEW")
        self.assertEqual(set(lineage["symbol"]), {"OLD", "NEW"})
        self.assertEqual(set(lineage["isin"]), {"A", "B"})
        with self.assertRaisesRegex(ValueError, "no security lineage"):
            find_lineage(history, "UNKNOWN")

    def test_action_audit_flags_demerger_and_dividend_amount_difference(self):
        exchange = pd.DataFrame([
            {"ex_date": "2025-01-06", "type": "demerger", "cash_amount": None},
            {"ex_date": "2025-02-01", "type": "dividend", "cash_amount": 12.0},
            {"ex_date": "2025-03-01", "type": "split", "cash_amount": None},
        ])
        yahoo = pd.DataFrame([
            {"date": "2025-02-01", "Dividends": 1.2, "Stock Splits": 0.0},
            {"date": "2025-03-01", "Dividends": 0.0, "Stock Splits": 10.0},
        ])
        differences = compare_actions(exchange, yahoo)
        self.assertEqual([entry["date"] for entry in differences], ["2025-01-06", "2025-02-01"])
        self.assertIn("dividend amounts differ", differences[1]["reasons"])
        self.assertEqual(differences[1]["dividend_after_yahoo_splits"], 1.2)

    def test_direction_compares_only_identical_next_sessions(self):
        exchange = pd.DataFrame({
            "date": ["2025-03-17", "2025-03-18", "2025-03-19", "2025-03-20"],
            "close": [100.0, 102.0, 103.0, 104.0],
        })
        yahoo = pd.DataFrame({
            "date": ["2025-03-17", "2025-03-18", "2025-03-20"],
            "Close": [100.0, 100.0, 104.0],
        })
        result = compare_direction(exchange, yahoo)
        self.assertEqual(result["comparable_pairs"], 1)
        self.assertEqual(result["label_disagreements"][0]["yahoo_label"], "Neutral")
        self.assertEqual(result["label_disagreements"][0]["exchange_label"], "Up")


if __name__ == "__main__":
    unittest.main()
