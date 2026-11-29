import unittest

import pandas as pd

from stock_news.exploratory import aggregate_assigned_news, aligned_prices, assign_news
from stock_news.features import price_features


class ExploratoryTests(unittest.TestCase):
    def test_missing_session_is_not_skipped_in_target_or_features(self):
        sessions = pd.bdate_range("2025-01-01", periods=80)
        prices = pd.DataFrame({
            "date": sessions.delete(40), "close": 100.0, "volume": 1000, "prev_close": 100.0,
        })
        aligned = aligned_prices(prices, set(), sessions)
        result = price_features(aligned, "TCS.NS").set_index("date")
        self.assertIn(sessions[38], result.index)
        self.assertNotIn(sessions[39], result.index)
        self.assertNotIn(sessions[40], result.index)
        self.assertNotIn(sessions[60], result.index)
        self.assertIn(sessions[61], result.index)

    def test_actions_and_previous_close_discontinuities_are_excluded(self):
        sessions = pd.bdate_range("2025-01-01", periods=90)
        prices = pd.DataFrame({
            "date": sessions, "close": 100.0, "volume": 1000, "prev_close": 100.0,
        })
        prices.loc[65, "prev_close"] = 95.0
        aligned = aligned_prices(prices, {sessions[30]}, sessions)
        result = price_features(aligned, "TCS.NS").set_index("date")
        for index in (29, 30, 50, 64, 65, 85):
            self.assertNotIn(sessions[index], result.index)
        self.assertIn(sessions[51], result.index)
        self.assertIn(sessions[86], result.index)

    def test_news_uses_calendar_and_conservative_cutoffs(self):
        sessions = pd.DatetimeIndex(pd.to_datetime(["2025-01-03", "2025-01-06", "2025-01-07"]))
        base = {"ticker": "TCS.NS", "headline": "Example", "positive": 0.3,
                "negative": 0.2, "neutral": 0.5}
        news = pd.DataFrame([
            {**base, "source": "Yahoo", "published_at_utc": "2025-01-03T09:59:00+00:00", "published_date": ""},
            {**base, "source": "Yahoo", "published_at_utc": "2025-01-03T10:00:00+00:00", "published_date": ""},
            {**base, "source": "IN-FINews", "published_at_utc": "", "published_date": "2025-01-03"},
        ])
        result = assign_news(news, sessions, {"TCS.NS"})
        self.assertEqual(result["eligible_session"].tolist(), ["2025-01-03", "2025-01-06", "2025-01-06"])
        daily = aggregate_assigned_news(result).set_index("date")
        self.assertEqual(daily.loc["2025-01-06", "headline_count"], 2)
        self.assertAlmostEqual(daily.loc["2025-01-03", "sentiment_polarity_mean"], 0.1)


if __name__ == "__main__":
    unittest.main()
