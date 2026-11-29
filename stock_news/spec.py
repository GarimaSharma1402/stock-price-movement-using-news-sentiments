"""Experiment definition shared by the feasibility checks and later stages."""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
import re
from zoneinfo import ZoneInfo

MARKET_TIMEZONE = ZoneInfo("Asia/Kolkata")
NEUTRAL_THRESHOLD = Decimal("0.005")
NEWS_COUNT = 100


@dataclass(frozen=True)
class Stock:
    name: str
    yahoo_ticker: str


STOCKS = (
    # Nifty 50 constituent list retrieved from NSE on 2026-11-28.
    Stock("Adani Enterprises", "ADANIENT.NS"),
    Stock("Adani Ports and Special Economic Zone", "ADANIPORTS.NS"),
    Stock("Apollo Hospitals Enterprise", "APOLLOHOSP.NS"),
    Stock("Asian Paints", "ASIANPAINT.NS"),
    Stock("Axis Bank", "AXISBANK.NS"),
    Stock("BSE", "BSE.NS"),
    Stock("Bajaj Auto", "BAJAJ-AUTO.NS"),
    Stock("Bajaj Finance", "BAJFINANCE.NS"),
    Stock("Bajaj Finserv", "BAJAJFINSV.NS"),
    Stock("Bharat Electronics", "BEL.NS"),
    Stock("Bharti Airtel", "BHARTIARTL.NS"),
    Stock("Cipla", "CIPLA.NS"),
    Stock("Coal India", "COALINDIA.NS"),
    Stock("Dr. Reddy's Laboratories", "DRREDDY.NS"),
    Stock("Eicher Motors", "EICHERMOT.NS"),
    Stock("Eternal", "ETERNAL.NS"),
    Stock("Grasim Industries", "GRASIM.NS"),
    Stock("HCL Technologies", "HCLTECH.NS"),
    Stock("HDFC Bank", "HDFCBANK.NS"),
    Stock("HDFC Life Insurance", "HDFCLIFE.NS"),
    Stock("Hindalco Industries", "HINDALCO.NS"),
    Stock("Hindustan Unilever", "HINDUNILVR.NS"),
    Stock("ICICI Bank", "ICICIBANK.NS"),
    Stock("ITC", "ITC.NS"),
    Stock("Infosys", "INFY.NS"),
    Stock("InterGlobe Aviation", "INDIGO.NS"),
    Stock("JSW Steel", "JSWSTEEL.NS"),
    Stock("Jio Financial Services", "JIOFIN.NS"),
    Stock("Kotak Mahindra Bank", "KOTAKBANK.NS"),
    Stock("Larsen & Toubro", "LT.NS"),
    Stock("Mahindra & Mahindra", "M&M.NS"),
    Stock("Maruti Suzuki India", "MARUTI.NS"),
    Stock("Max Healthcare Institute", "MAXHEALTH.NS"),
    Stock("NTPC", "NTPC.NS"),
    Stock("Nestle India", "NESTLEIND.NS"),
    Stock("Oil & Natural Gas Corporation", "ONGC.NS"),
    Stock("Power Grid Corporation of India", "POWERGRID.NS"),
    Stock("Reliance Industries", "RELIANCE.NS"),
    Stock("SBI Life Insurance", "SBILIFE.NS"),
    Stock("Shriram Finance", "SHRIRAMFIN.NS"),
    Stock("State Bank of India", "SBIN.NS"),
    Stock("Sun Pharmaceutical Industries", "SUNPHARMA.NS"),
    Stock("Tata Consultancy Services", "TCS.NS"),
    Stock("Tata Consumer Products", "TATACONSUM.NS"),
    Stock("Tata Motors Passenger Vehicles", "TMPV.NS"),
    Stock("Tata Steel", "TATASTEEL.NS"),
    Stock("Tech Mahindra", "TECHM.NS"),
    Stock("Titan Company", "TITAN.NS"),
    Stock("Trent", "TRENT.NS"),
    Stock("UltraTech Cement", "ULTRACEMCO.NS"),
)


def snapshot_symbols(manifest: dict) -> list[str]:
    stocks = manifest.get("stocks")
    if not isinstance(stocks, dict) or not stocks:
        raise ValueError("Snapshot manifest must contain stocks.")
    symbols = list(stocks)
    if any(not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9&-]+\.NS", symbol)
           for symbol in symbols):
        raise ValueError("Snapshot manifest contains an invalid NSE ticker.")
    return symbols


def historical_window(today: date) -> tuple[date, date]:
    """Return two calendar years ending on today, inclusive."""
    try:
        start = today.replace(year=today.year - 2)
    except ValueError:  # February 29 has no equivalent in the target year.
        start = today.replace(year=today.year - 2, day=28)
    return start, today


def market_today() -> date:
    return datetime.now(MARKET_TIMEZONE).date()


def movement_label(current_close: Decimal, next_close: Decimal) -> str:
    """Classify the next-session close-to-close return."""
    if not current_close.is_finite() or not next_close.is_finite():
        raise ValueError("Closing prices must be finite.")
    if current_close <= 0 or next_close <= 0:
        raise ValueError("Closing prices must be positive.")
    change = (next_close - current_close) / current_close
    if change > NEUTRAL_THRESHOLD:
        return "Up"
    if change < -NEUTRAL_THRESHOLD:
        return "Down"
    return "Neutral"
