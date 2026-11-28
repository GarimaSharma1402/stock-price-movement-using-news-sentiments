"""Validation shared by the Yahoo news probe and ingestion pipeline."""

from datetime import datetime, timezone


def parse_headline(item: object) -> tuple[str, datetime] | None:
    if not isinstance(item, dict):
        return None
    content = item.get("content")
    if not isinstance(content, dict):
        return None
    title, timestamp = content.get("title"), content.get("pubDate")
    if not isinstance(title, str) or not title.strip() or not isinstance(timestamp, str):
        return None
    try:
        published = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if published.utcoffset() is None:
        return None
    return " ".join(title.split()), published.astimezone(timezone.utc)
