"""Experiment definition shared by the feasibility checks and later stages."""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

MARKET_TIMEZONE = ZoneInfo("Asia/Kolkata")
NEUTRAL_THRESHOLD = Decimal("0.005")
NEWS_COUNT = 100


@dataclass(frozen=True)
class Stock:
    name: str
    yahoo_ticker: str


STOCKS = (
    Stock("Reliance Industries", "RELIANCE.NS"),
    Stock("Tata Consultancy Services", "TCS.NS"),
    Stock("Infosys", "INFY.NS"),
)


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
