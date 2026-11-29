"""Print the experiment definition and optionally probe data availability."""

import argparse
import sys
from datetime import date, timedelta

from stock_news.news import parse_headline
from stock_news.spec import MARKET_TIMEZONE, NEWS_COUNT, STOCKS, historical_window, market_today


def check_prices(start: date, end: date) -> bool:
    try:
        import yfinance as yf
        from yfinance.exceptions import YFException
    except ImportError:
        print("Price check requires yfinance; install requirements.txt.", file=sys.stderr)
        return False

    yf.config.debug.hide_exceptions = False
    success = True
    for stock in STOCKS:
        try:
            frame = yf.Ticker(stock.yahoo_ticker).history(
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),
                interval="1d",
                auto_adjust=False,
            )
            if frame.empty:
                print(f"{stock.yahoo_ticker}: no price rows returned.")
                success = False
                continue
            first = frame.index.min().date()
            last = frame.index.max().date()
            print(f"{stock.yahoo_ticker}: {len(frame)} price rows, {first} to {last}.")
            if first > start + timedelta(days=14) or last < end - timedelta(days=14):
                print("  WARNING: price history does not reach within 14 days of both boundaries.")
                success = False
        except YFException as exc:
            print(f"{stock.yahoo_ticker}: price check failed: {type(exc).__name__}: {exc}")
            success = False
    return success


def news_dates(items: list, start: date, end: date) -> tuple[list[date], int]:
    """Return local dates of valid, in-window headlines and invalid item count."""
    dates = []
    invalid = 0
    for item in items:
        headline = parse_headline(item)
        if headline is None:
            invalid += 1
            continue
        _, published = headline
        local_date = published.astimezone(MARKET_TIMEZONE).date()
        if start <= local_date <= end:
            dates.append(local_date)
    return dates, invalid


def check_news(start: date, end: date) -> bool:
    try:
        import yfinance as yf
        from yfinance.exceptions import YFException
    except ImportError:
        print("News check requires yfinance; install requirements.txt.", file=sys.stderr)
        return False
    yf.config.debug.hide_exceptions = False
    success = True
    for stock in STOCKS:
        symbol = stock.yahoo_ticker
        try:
            items = yf.Ticker(symbol).get_news(count=NEWS_COUNT)
        except YFException as exc:
            print(f"{symbol}: news check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            success = False
            continue
        dates, invalid = news_dates(items, start, end)
        print(f"{symbol}: {len(items)} returned; {len(dates)} usable in price window; {invalid} invalid.")
        if dates:
            print(f"  Observed dates (IST): {min(dates)} to {max(dates)}; {len(set(dates))} distinct days.")
        else:
            print("  No usable headlines returned in the price window.")
            success = False
        if len(items) >= NEWS_COUNT:
            print("  Requested limit reached; older results may be omitted.")
    return success


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-prices", action="store_true", help="Probe Yahoo Finance prices.")
    parser.add_argument("--check-news", action="store_true", help="Check recent Yahoo Finance news.")
    args = parser.parse_args()
    start, end = historical_window(market_today())
    print(f"Price window: {start} to {end} inclusive (Asia/Kolkata, recalculated each run)")
    for stock in STOCKS:
        print(f"{stock.name}: Yahoo {stock.yahoo_ticker} for prices and news")
    print("Cutoff: 15:30 Asia/Kolkata on each NSE trading session; use news strictly before cutoff.")
    print("Target: next trading-session close / current close - 1; neutral within +/-0.5%, inclusive.")
    print("Price check uses Yahoo split-adjusted OHLC and reports availability, not point-in-time quality.")
    ok = True
    if args.check_prices:
        ok = check_prices(start, end) and ok
    if args.check_news:
        ok = check_news(start, end) and ok
    if args.check_prices or args.check_news:
        print("Probes do not prove complete coverage, point-in-time availability, or licensing.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
