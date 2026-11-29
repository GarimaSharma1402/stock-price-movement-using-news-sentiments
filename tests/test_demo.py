import unittest

from stock_news.demo import render


class DemoTests(unittest.TestCase):
    def test_retrospective_metrics_and_untrusted_text_are_rendered_safely(self):
        report = {
            "status": "complete",
            "created_at_utc": "2026-11-28",
            "selected_model": "<model>",
            "validation": {"<model>": {"overall": {"accuracy": 0.355, "macro_f1": 0.32}}},
            "test": {"<model>": {"overall": {"accuracy": 0.36, "macro_f1": 0.31}}},
        }
        page = render(report)
        self.assertIn("&lt;model&gt;", page)
        self.assertIn("35.5%", page)
        self.assertIn("36.0%", page)
        self.assertIn("not an independent holdout", page)
        self.assertIn("does not make live", page)

    def test_invalid_metrics_are_rejected(self):
        report = {
            "status": "complete", "created_at_utc": "2026-11-28", "selected_model": "model",
            "validation": {"model": {"overall": {"accuracy": float("nan"), "macro_f1": 0.3}}},
            "test": {"model": {"overall": {"accuracy": 0.3, "macro_f1": 0.3}}},
        }
        with self.assertRaisesRegex(ValueError, "Invalid accuracy"):
            render(report)


if __name__ == "__main__":
    unittest.main()
