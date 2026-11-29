import unittest
from datetime import date
from decimal import Decimal
from unittest.mock import patch

from stock_news.__main__ import check_news, news_dates
from stock_news.spec import STOCKS, historical_window, movement_label, snapshot_symbols


class ExperimentTests(unittest.TestCase):
    def test_dynamic_two_calendar_year_window(self):
        self.assertEqual(historical_window(date(2026, 11, 28)), (date(2024, 11, 28), date(2026, 11, 28)))
        self.assertEqual(historical_window(date(2028, 2, 29)), (date(2026, 2, 28), date(2028, 2, 29)))

    def test_label_thresholds_are_inclusive(self):
        close = Decimal("100")
        for next_close, expected in (
            ("100.50", "Neutral"), ("99.50", "Neutral"),
            ("100.51", "Up"), ("99.49", "Down"),
        ):
            with self.subTest(next_close=next_close):
                self.assertEqual(movement_label(close, Decimal(next_close)), expected)

    def test_invalid_prices_are_rejected(self):
        for price in ("0", "-1", "NaN", "Infinity"):
            with self.subTest(price=price), self.assertRaises(ValueError):
                movement_label(Decimal(price), Decimal("100"))

    def test_news_dates_require_headline_and_timezone_and_use_ist_window(self):
        items = [
            {"content": {"title": "Headline", "pubDate": "2024-12-31T20:00:00Z"}},
            {"content": {"title": "Older", "pubDate": "2024-12-31T18:29:00Z"}},
            {"content": {"title": "No timezone", "pubDate": "2025-01-01T12:00:00"}},
            {"content": {"title": "", "pubDate": "2025-01-01T12:00:00Z"}},
            {"content": {"title": "Invalid date", "pubDate": "bad"}},
            {"content": None},
        ]
        dates, invalid = news_dates(items, date(2025, 1, 1), date(2025, 1, 1))
        self.assertEqual(dates, [date(2025, 1, 1)])
        self.assertEqual(invalid, 4)

    def test_empty_news_feed_fails_check(self):
        with patch("yfinance.Ticker") as ticker:
            ticker.return_value.get_news.return_value = []
            self.assertFalse(check_news(date(2024, 1, 1), date(2025, 1, 1)))

    def test_one_stock_without_usable_news_fails_check(self):
        usable = [{"content": {"title": "News", "pubDate": "2024-06-01T12:00:00Z"}}]
        with patch("yfinance.Ticker") as ticker, patch("stock_news.__main__.STOCKS", STOCKS[:3]):
            ticker.return_value.get_news.side_effect = [usable, [], usable]
            self.assertFalse(check_news(date(2024, 1, 1), date(2025, 1, 1)))

    def test_snapshot_universe_is_independent_of_current_universe(self):
        self.assertEqual(len(STOCKS), 50)
        self.assertEqual(len({stock.yahoo_ticker for stock in STOCKS}), 50)
        self.assertEqual(snapshot_symbols({"stocks": {"TCS.NS": {}, "INFY.NS": {}}}),
                         ["TCS.NS", "INFY.NS"])
        for manifest in ({"stocks": {}}, {"stocks": {"../TCS.NS": {}}}):
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                snapshot_symbols(manifest)


if __name__ == "__main__":
    unittest.main()
