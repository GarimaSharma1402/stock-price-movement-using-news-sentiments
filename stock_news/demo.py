"""Generate a local, retrospective research-results page from a model report."""

import argparse
import html
import json
import math
import sys
from pathlib import Path


def render(report: dict) -> str:
    if report.get("status") != "complete":
        raise ValueError("Model report must be complete.")
    selected = report["selected_model"]
    validation = report["validation"][selected]["overall"]
    test = report["test"][selected]["overall"]

    def metric(result: dict, key: str) -> str:
        value = float(result[key])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {key} in model report.")
        return f"{value:.1%}"

    selected_text = html.escape(str(selected))
    created = html.escape(str(report["created_at_utc"]))
    validation_accuracy = metric(validation, "accuracy")
    test_accuracy = metric(test, "accuracy")
    validation_f1 = metric(validation, "macro_f1")
    test_f1 = metric(test, "macro_f1")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stock movement research results</title>
<style>
body {{ font: 16px/1.5 system-ui,sans-serif; margin: 2rem auto; padding: 0 1rem; max-width: 760px; color: #182b36; }}
.warning {{ background: #fff1d2; border-left: 4px solid #a35400; padding: 1rem; }}
table {{ border-collapse: collapse; width: 100%; }} th, td {{ border-bottom: 1px solid #ccc; padding: .6rem; text-align: left; }}
</style></head><body>
<h1>Stock movement research results</h1>
<p class="warning"><strong>Retrospective research only.</strong> This page does not make live
predictions or provide investment advice. The test period was previously inspected, so it
is not an independent holdout. Known NSE special sessions are missing from the original
50-stock snapshot; its labels and features can be wrong. The full calendar, corporate actions,
and historical data availability remain unverified.</p>
<p>Selected classifier: <strong>{selected_text}</strong><br>Report created: {created}</p>
<table><thead><tr><th>Exploratory split</th><th>Accuracy</th><th>Macro F1</th></tr></thead>
<tbody><tr><td>Validation</td><td>{validation_accuracy}</td><td>{validation_f1}</td></tr>
<tr><td>Previously inspected test</td><td>{test_accuracy}</td><td>{test_f1}</td></tr></tbody></table>
<p>Accuracy is the share of correct Up, Down and Neutral predictions, not a financial return.
These results do not demonstrate 90% accuracy or reliable future performance.</p>
<p>Do not publish this page or its data without checking applicable data and model rights.</p>
</body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New local HTML file; never overwritten.")
    args = parser.parse_args()
    try:
        with args.report.open(encoding="utf-8") as file:
            report = json.load(file)
        page = render(report)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(page)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Demo failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Local research page: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
