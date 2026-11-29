"""Build a chronological price-only dataset from a completed snapshot."""

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pandas as pd

from stock_news.spec import MARKET_TIMEZONE, movement_label, snapshot_symbols

FEATURE_COLUMNS = (
    "return_1", "return_5", "return_20", "volatility_5", "volatility_20",
    "close_to_sma_5", "close_to_sma_20", "volume_to_mean_20",
)
OUTPUT_COLUMNS = ("ticker", "date", "target_date", *FEATURE_COLUMNS, "label")

# NSE circulars CMTR72349, CMTR76941 and CMTR72260; not a complete calendar.
KNOWN_SPECIAL_SESSIONS = ("2026-02-01", "2026-11-08")
KNOWN_HOLIDAYS = ("2026-01-15",)
SESSION_CHECK_VERSION = "known-nse-sessions-and-volume-v3"
EXPLORATORY_SESSION_CHECK_VERSION = "nse-derived-calendar-v1-exploratory"


def check_known_sessions(dates: pd.Series, symbol: str) -> None:
    observed = set(dates)
    holidays = [day for day in KNOWN_HOLIDAYS if pd.Timestamp(day) in observed]
    if holidays:
        raise ValueError(f"{symbol}: prices include known NSE trading holidays: {', '.join(holidays)}.")
    first, last = dates.min(), dates.max()
    missing = [day for day in KNOWN_SPECIAL_SESSIONS
               if first <= pd.Timestamp(day) <= last and pd.Timestamp(day) not in observed]
    if missing:
        raise ValueError(
            f"{symbol}: missing known NSE special sessions: {', '.join(missing)}. "
            "Resolve the price history before building or using features."
        )
    if pd.Timestamp("2026-11-08") in observed:
        raise ValueError(
            f"{symbol}: the 2026-11-08 NSE closing auction ended after 15:30; its prediction "
            "time and news cutoff are not supported. Do not use the regular 15:30 cutoff."
        )


def add_price_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["short_momentum_change"] = frame["return_1"] - frame["return_5"] / 5
    result["medium_momentum_change"] = frame["return_5"] / 5 - frame["return_20"] / 20
    result["moving_average_spread"] = frame["close_to_sma_5"] - frame["close_to_sma_20"]
    result["volatility_change"] = frame["volatility_5"] - frame["volatility_20"]
    return result


def load_prices(snapshot: Path, symbol: str, manifest: dict) -> pd.DataFrame:
    clean = pd.read_csv(snapshot / "clean" / f"{symbol}-prices.csv")
    raw = pd.read_csv(snapshot / "raw" / f"{symbol}-prices.csv")
    if not {"date", "Close", "Volume"} <= set(clean.columns):
        raise ValueError(f"{symbol}: cleaned prices are missing required columns.")
    if not {"timestamp", "Dividends", "Stock Splits"} <= set(raw.columns):
        raise ValueError(f"{symbol}: raw prices are missing dates or corporate actions.")
    clean["date"] = pd.to_datetime(clean["date"], format="%Y-%m-%d", errors="raise")
    raw["date"] = pd.to_datetime(raw["timestamp"], utc=True, errors="raise").dt.tz_convert(
        MARKET_TIMEZONE
    ).dt.tz_localize(None).dt.normalize()
    if clean.empty or clean["date"].duplicated().any() or raw["date"].duplicated().any():
        raise ValueError(f"{symbol}: empty prices or duplicate dates.")
    start = pd.Timestamp(manifest["stocks"][symbol]["prices"]["first_date"])
    end = pd.Timestamp(manifest["stocks"][symbol]["prices"]["last_date"])
    raw = raw.loc[raw["date"].between(start, end)].copy()
    if set(raw["date"]) != set(clean["date"]):
        raise ValueError(f"{symbol}: missing or rejected prices within the observed sessions.")
    clean = clean.merge(raw[["date", "Dividends", "Stock Splits"]], on="date", validate="one_to_one")
    clean = clean.sort_values("date").reset_index(drop=True)
    for column in ("Close", "Volume", "Dividends", "Stock Splits"):
        clean[column] = pd.to_numeric(clean[column], errors="raise")
        if not clean[column].map(math.isfinite).all():
            raise ValueError(f"{symbol}: invalid {column} values.")
    if (clean["Close"] <= 0).any() or (clean["Volume"] < 0).any():
        raise ValueError(f"{symbol}: invalid close or volume.")
    if (clean["Volume"] == 0).any():
        dates = clean.loc[clean["Volume"] == 0, "date"].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(
            f"{symbol}: zero-volume price bars cannot establish a traded close: {', '.join(dates)}. "
            "Verify these sessions against another source."
        )
    check_known_sessions(clean["date"], symbol)
    return clean


def price_features(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    frame = prices.copy()
    close, volume = frame["Close"], frame["Volume"]
    action = (frame["Dividends"] != 0) | (frame["Stock Splits"] != 0)
    returns = close.pct_change(fill_method=None)
    frame["return_1"] = returns
    frame["return_5"] = close / close.shift(5) - 1
    frame["return_20"] = close / close.shift(20) - 1
    frame["volatility_5"] = returns.rolling(5).std()
    frame["volatility_20"] = returns.rolling(20).std()
    frame["close_to_sma_5"] = close / close.rolling(5).mean() - 1
    frame["close_to_sma_20"] = close / close.rolling(20).mean() - 1
    frame["volume_to_mean_20"] = volume / volume.rolling(20).mean() - 1
    frame["target_date"] = frame["date"].shift(-1)
    frame["label"] = [
        movement_label(Decimal(str(current)), Decimal(str(future)))
        if pd.notna(current) and pd.notna(future) and not is_action else None
        for current, future, is_action in zip(
            close, close.shift(-1),
            action.shift(-1, fill_value=True),
        )
    ]
    # Exclude windows affected by reported actions; do not treat them as normal returns.
    safe_window = action.astype(int).rolling(21, min_periods=21).sum().eq(0)
    frame = frame.loc[safe_window & frame["label"].notna()].copy()
    frame["ticker"] = ticker
    finite = frame[list(FEATURE_COLUMNS)].map(math.isfinite).all(axis=1)
    return frame.loc[finite, list(OUTPUT_COLUMNS)].reset_index(drop=True)


def split_by_date(
    frames: list[pd.DataFrame], session_dates: pd.Series
) -> tuple[dict[str, pd.DataFrame], dict]:
    dates = pd.DatetimeIndex(session_dates).sort_values().unique()
    if len(dates) < 30:
        raise ValueError("At least 30 observed sessions are required for chronological splits.")
    validation_start, test_start = dates[int(len(dates) * 0.70)], dates[int(len(dates) * 0.85)]
    data = pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"])
    splits = {
        "train": data.loc[(data["date"] < validation_start) & (data["target_date"] < validation_start)].copy(),
        "validation": data.loc[
            (data["date"] >= validation_start) & (data["date"] < test_start)
            & (data["target_date"] < test_start)
        ].copy(),
        "test": data.loc[data["date"] >= test_start].copy(),
    }
    if any(part.empty for part in splits.values()):
        raise ValueError("A chronological split is empty after feature and boundary filtering.")
    metadata = {
        "validation_start": validation_start.date().isoformat(),
        "test_start": test_start.date().isoformat(),
        "boundary_rows_purged": len(data) - sum(len(part) for part in splits.values()),
        "rows": {name: len(part) for name, part in splits.items()},
    }
    return splits, metadata


def build(snapshot: Path, output: Path) -> Path:
    snapshot = snapshot.resolve()
    with (snapshot / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest.get("status") != "complete":
        raise ValueError("Input snapshot must have a complete manifest.")
    prices = {}
    hashes = {"manifest.json": hashlib.sha256((snapshot / "manifest.json").read_bytes()).hexdigest()}
    symbols = snapshot_symbols(manifest)
    for symbol in symbols:
        prices[symbol] = load_prices(snapshot, symbol, manifest)
        for kind in ("raw", "clean"):
            path = snapshot / kind / f"{symbol}-prices.csv"
            hashes[str(path.relative_to(snapshot))] = hashlib.sha256(path.read_bytes()).hexdigest()
    reference = pd.Series(pd.DatetimeIndex(
        sorted(set().union(*(set(frame["date"]) for frame in prices.values())))
    ))
    for symbol, frame in prices.items():
        expected = reference.loc[reference.between(frame["date"].iloc[0], frame["date"].iloc[-1])]
        if not frame["date"].reset_index(drop=True).equals(expected.reset_index(drop=True)):
            raise ValueError(f"{symbol}: missing observed sessions within its price history.")
    frames = [price_features(prices[symbol], symbol) for symbol in symbols]
    missing_features = [symbol for symbol, frame in zip(symbols, frames) if frame.empty]
    if missing_features:
        raise ValueError(f"No usable price features for: {', '.join(missing_features)}.")
    splits, metadata = split_by_date(frames, reference)
    metadata["rows_by_ticker"] = {
        name: {symbol: int((frame["ticker"] == symbol).sum()) for symbol in symbols}
        for name, frame in splits.items()
    }
    run = output / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    for name, frame in splits.items():
        frame.to_csv(run / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    report = {
        "status": "complete",
        "source_snapshot": str(snapshot),
        "source_sha256": hashes,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "features": list(FEATURE_COLUMNS),
        "label": "next observed session Yahoo Close-to-Close; neutral within +/-0.5%",
        "actions": "exclude next-session actions and action-affected 21-session feature windows",
        "calendar": "observed sessions; two special sessions and one holiday checked, not a complete NSE calendar",
        "session_check": SESSION_CHECK_VERSION,
        "tickers": symbols,
        "splits": metadata,
        "pandas_version": pd.__version__,
    }
    with (run / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Completed ingestion snapshot directory.")
    parser.add_argument("--output", type=Path, default=Path("data") / "features")
    args = parser.parse_args()
    try:
        run = build(args.snapshot, args.output)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Feature build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Features: {run}")
    print("WARNING: session calendar and historical point-in-time price availability are unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
