"""Audit an NSE-derived archive against a Yahoo snapshot without mixing prices."""

import argparse
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd

from stock_news.spec import MARKET_TIMEZONE, movement_label, snapshot_symbols

# These are transcribed from NSE CMTR59722, CMTR65587, CMTR71775 and CMTR72260.
# CMTR65729, CMTR70319, CMTR72349 and CMTR76941 specify special sessions.
HOLIDAYS = (
    "2024-12-25",
    "2025-02-26", "2025-03-14", "2025-03-31", "2025-04-10", "2025-04-14",
    "2025-04-18", "2025-05-01", "2025-08-15", "2025-08-27", "2025-10-02",
    "2025-10-22", "2025-11-05", "2025-12-25",
    "2026-01-15", "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
    "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26",
    "2026-09-14", "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24",
)
SPECIAL_SESSIONS = ("2025-02-01", "2026-02-01", "2026-11-08")
WINDOW_START, WINDOW_END = "2024-11-28", "2026-11-27"
ACTION_TYPES = ("dividend", "split", "bonus", "rights", "demerger", "merger", "other")


def expected_dates() -> set[str]:
    weekdays = {date.strftime("%Y-%m-%d") for date in pd.bdate_range(WINDOW_START, WINDOW_END)}
    return weekdays.difference(HOLIDAYS).union(SPECIAL_SESSIONS)


def find_lineage(history: pd.DataFrame, symbol: str) -> pd.DataFrame:
    relevant = history.loc[
        (history["valid_from"] <= WINDOW_END) & (history["valid_to"] >= WINDOW_START)
    ]
    symbols, identifiers = {symbol}, set()
    while True:
        before = (len(symbols), len(identifiers))
        identifiers.update(relevant.loc[relevant["symbol"].isin(symbols), "isin"].dropna())
        symbols.update(relevant.loc[relevant["isin"].isin(identifiers), "symbol"])
        if before == (len(symbols), len(identifiers)):
            break
    result = relevant.loc[relevant["symbol"].isin(symbols) & relevant["isin"].isin(identifiers)].copy()
    if result.empty or symbol not in set(result["symbol"]):
        raise ValueError(f"{symbol}: no security lineage in the archive.")
    return result.sort_values(["valid_from", "symbol", "isin"])


def compare_actions(exchange: pd.DataFrame, yahoo: pd.DataFrame) -> list[dict]:
    """Report discrepancies rather than assuming action types are interchangeable."""
    exchange = exchange.loc[exchange["type"].isin(ACTION_TYPES)]
    yahoo_history = yahoo
    yahoo = yahoo.loc[(yahoo["Dividends"] != 0) | (yahoo["Stock Splits"] != 0)]
    dates = sorted(set(exchange["ex_date"]) | set(yahoo["date"]))
    differences = []
    for date in dates:
        records = exchange.loc[exchange["ex_date"] == date]
        source = yahoo.loc[yahoo["date"] == date]
        dividend = float(source["Dividends"].sum())
        split = float(source["Stock Splits"].sum())
        types = sorted(set(records["type"]))
        exchange_dividends = records.loc[records["type"] == "dividend", "cash_amount"]
        missing_amount = bool(exchange_dividends.isna().any())
        exchange_amount = None if missing_amount else float(exchange_dividends.sum())
        reasons = []
        if ("dividend" in types) != (dividend != 0):
            reasons.append("dividend presence differs")
        if exchange_amount is None:
            reasons.append("exchange dividend amount missing")
        elif "dividend" in types and dividend != 0 and abs(exchange_amount - dividend) > 0.01:
            reasons.append("dividend amounts differ")
        if bool(set(types) & {"split", "bonus"}) != (split != 0):
            reasons.append("split or bonus presence differs")
        if set(types) & {"rights", "demerger", "merger", "other"}:
            reasons.append("action type not represented by Yahoo dividend/split columns")
        if reasons:
            later_splits = yahoo_history.loc[
                (yahoo_history["date"] > date) & (yahoo_history["Stock Splits"] > 0),
                "Stock Splits",
            ]
            factor = float(later_splits.prod())
            normalized = exchange_amount / factor if exchange_amount is not None else None
            differences.append({
                "date": date, "exchange_types": types, "exchange_dividend": exchange_amount,
                "yahoo_dividend": dividend, "yahoo_split": split, "reasons": reasons,
                "later_yahoo_split_factor_in_snapshot": factor,
                "dividend_after_yahoo_splits": normalized,
            })
    return differences


def compare_direction(exchange: pd.DataFrame, yahoo: pd.DataFrame) -> dict:
    if exchange["date"].duplicated().any() or yahoo["date"].duplicated().any():
        raise ValueError("Cannot compare direction for duplicate price dates.")
    exchange = exchange.sort_values("date").loc[:, ["date", "close"]].copy()
    yahoo = yahoo.sort_values("date").loc[:, ["date", "Close"]].copy()
    for frame, close in ((exchange, "close"), (yahoo, "Close")):
        frame["target_date"] = frame["date"].shift(-1)
        frame["target_close"] = frame[close].shift(-1)
    pairs = yahoo.dropna(subset=["target_date"]).merge(
        exchange.dropna(subset=["target_date"]), on=["date", "target_date"],
        validate="one_to_one", suffixes=("_yahoo", "_exchange"),
    )
    differences = []
    for row in pairs.itertuples(index=False):
        yahoo_label = movement_label(Decimal(str(row.Close)), Decimal(str(row.target_close_yahoo)))
        exchange_label = movement_label(Decimal(str(row.close)), Decimal(str(row.target_close_exchange)))
        if yahoo_label != exchange_label:
            differences.append({
                "date": row.date, "target_date": row.target_date,
                "yahoo_label": yahoo_label, "exchange_label": exchange_label,
                "yahoo_close": row.Close, "exchange_close": row.close,
                "yahoo_target_close": row.target_close_yahoo,
                "exchange_target_close": row.target_close_exchange,
            })
    return {"comparable_pairs": len(pairs), "label_disagreements": differences}


def audit(archive: Path, snapshot: Path) -> dict:
    archive, snapshot = archive.resolve(), snapshot.resolve()
    with (archive / "manifest.json").open(encoding="utf-8") as file:
        source = json.load(file)
    with (snapshot / "manifest.json").open(encoding="utf-8") as file:
        snapshot_manifest = json.load(file)
    if snapshot_manifest.get("status") != "complete":
        raise ValueError("Yahoo snapshot must be complete.")
    names = [f"nse-{kind}-{year}.parquet" for year in (2024, 2025, 2026)
             for kind in ("prices", "actions")] + ["nse-symbol-history.parquet"]
    for name in names:
        digest = hashlib.sha256((archive / name).read_bytes()).hexdigest()
        if digest != source["files"][name]["sha256"]:
            raise ValueError(f"Archive hash mismatch: {name}")
    prices = pd.concat([pd.read_parquet(archive / f"nse-prices-{year}.parquet")
                        for year in (2024, 2025, 2026)], ignore_index=True)
    actions = pd.concat([pd.read_parquet(archive / f"nse-actions-{year}.parquet")
                         for year in (2024, 2025, 2026)], ignore_index=True)
    history = pd.read_parquet(archive / "nse-symbol-history.parquet")
    for frame, columns in ((prices, ("date",)), (actions, ("ex_date",)),
                           (history, ("valid_from", "valid_to"))):
        for column in columns:
            frame[column] = pd.to_datetime(frame[column], errors="raise").dt.strftime("%Y-%m-%d")
    prices = prices.loc[
        (prices["series"] == "EQ") & prices["date"].between(WINDOW_START, WINDOW_END)
    ]
    actions = actions.loc[actions["ex_date"].between(WINDOW_START, WINDOW_END)]
    calendar = expected_dates()
    observed = set(prices["date"])
    result = {
        "status": "review_required",
        "window": [WINDOW_START, WINDOW_END],
        "calendar": {
            "expected_count": len(calendar), "archive_count": len(observed),
            "missing_from_archive": sorted(calendar - observed),
            "extra_in_archive": sorted(observed - calendar),
            "basis": "Selected NSE circulars; later amendments and other special sessions not exhaustively verified.",
        },
        "archive_manifest_sha256": hashlib.sha256((archive / "manifest.json").read_bytes()).hexdigest(),
        "snapshot_manifest_sha256": hashlib.sha256((snapshot / "manifest.json").read_bytes()).hexdigest(),
        "tickers": {},
        "limitations": [
            "Lineages are candidates derived from symbol and ISIN links, not identity verification.",
            "Action data can contain stale ISINs, omissions, errors and historical revisions.",
            "Split ratios, adjustment factors, data availability and publisher rights remain unverified.",
            "Direction comparisons use different price scales and include corporate-action dates; disagreements are not all errors.",
            "This audit does not create corrected prices or authorize training.",
        ],
    }
    for ticker in snapshot_symbols(snapshot_manifest):
        symbol = ticker.removesuffix(".NS")
        lineage = find_lineage(history, symbol)
        symbols, identifiers = set(lineage["symbol"]), set(lineage["isin"])
        selected = prices.merge(
            lineage[["symbol", "isin", "valid_from", "valid_to"]],
            on=["symbol", "isin"], how="inner", validate="many_to_many",
        )
        selected = selected.loc[
            (selected["date"] >= selected["valid_from"]) & (selected["date"] <= selected["valid_to"])
        ]
        duplicates = sorted(selected.loc[selected.duplicated("date", keep=False), "date"].unique())
        raw_path, clean_path = snapshot / "raw" / f"{ticker}-prices.csv", snapshot / "clean" / f"{ticker}-prices.csv"
        raw, clean = pd.read_csv(raw_path), pd.read_csv(clean_path)
        raw["date"] = pd.to_datetime(raw["timestamp"], utc=True, errors="raise").dt.tz_convert(
            MARKET_TIMEZONE
        ).dt.strftime("%Y-%m-%d")
        raw = raw.loc[raw["date"].between(WINDOW_START, WINDOW_END)]
        clean = clean.loc[clean["date"].between(WINDOW_START, WINDOW_END)]
        if raw.empty or clean.empty:
            raise ValueError(f"{ticker}: no Yahoo data in the audit window.")
        if raw["date"].duplicated().any() or clean["date"].duplicated().any():
            raise ValueError(f"{ticker}: duplicate Yahoo dates.")
        stock_actions = actions.loc[actions["symbol"].isin(symbols) | actions["isin"].isin(identifiers)]
        official_dates, yahoo_dates = set(selected["date"]), set(clean["date"])
        result["tickers"][ticker] = {
            "candidate_lineage": lineage[["symbol", "isin", "valid_from", "valid_to"]].to_dict("records"),
            "ambiguous_archive_dates": duplicates,
            "archive_only_dates": sorted(official_dates - yahoo_dates),
            "yahoo_only_dates": sorted(yahoo_dates - official_dates),
            "action_differences": compare_actions(stock_actions, raw),
            "direction_comparison": compare_direction(selected, clean),
            "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "clean_sha256": hashlib.sha256(clean_path.read_bytes()).hexdigest(),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New audit JSON file; never overwritten.")
    args = parser.parse_args()
    try:
        result = audit(args.archive, args.snapshot)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"Reconciliation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Audit: {args.output}. Review required; no prices were modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
