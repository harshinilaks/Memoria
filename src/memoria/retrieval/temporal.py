"""Time ranges from relative phrases in a query, e.g. "in the past two months",
"three weeks ago", "last Saturday", "in March". Rule-based and conservative: a query
without a recognised phrase gets no range, and "how many weeks ago ..." asks for a
duration, so it gets none either.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "couple of": 2, "few": 3, "a few": 3,
}
UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
# Memories are stored when something was mentioned, which can be a little after it happened.
PADDING = timedelta(days=1)

_NUM = r"(?P<n>\d+|a few|couple of|" + "|".join(k for k in NUMBERS if k not in ("a few", "couple of")) + r")"
_UNIT = r"(?P<unit>day|week|month|year)s?"
_PAST = re.compile(rf"\b(?:past|last|previous)\s+(?:{_NUM}\s+)?{_UNIT}\b", re.IGNORECASE)
_AGO = re.compile(rf"\b{_NUM}\s+{_UNIT}\s+ago\b", re.IGNORECASE)
_WEEKDAY = re.compile(r"\blast\s+(?P<day>" + "|".join(WEEKDAYS) + r"|weekend)\b", re.IGNORECASE)
_MONTH = re.compile(r"\b(?:in|during|of|since)\s+(?P<month>" + "|".join(MONTHS) + r")(?:\s+(?P<year>\d{4}))?\b", re.IGNORECASE)
_THIS = re.compile(rf"\bthis\s+{_UNIT}\b", re.IGNORECASE)
_YESTERDAY = re.compile(r"\byesterday\b", re.IGNORECASE)
_BEFORE_TODAY = re.compile(r"\bbefore\s+today\b", re.IGNORECASE)


@dataclass(frozen=True)
class TimeRange:
    start: datetime | None
    end: datetime | None
    phrase: str


def _number(value: str | None) -> int:
    if value is None:
        return 1
    value = value.lower()
    return int(value) if value.isdigit() else NUMBERS[value]


def _midnight(value: datetime) -> datetime:
    return value.replace(hour=0, minute=0, second=0, microsecond=0)


def parse_time_range(query: str, now: datetime) -> TimeRange | None:
    """The time range `query` refers to, relative to `now`, or None."""
    if m := _AGO.search(query):
        days = _number(m["n"]) * UNIT_DAYS[m["unit"].lower()]
        centre = now - timedelta(days=days)
        half = timedelta(days=max(1.0, UNIT_DAYS[m["unit"].lower()] / 2))
        return TimeRange(centre - half, min(now, centre + half), m[0])
    if m := _PAST.search(query):
        days = _number(m["n"]) * UNIT_DAYS[m["unit"].lower()]
        return TimeRange(now - timedelta(days=days) - PADDING, now, m[0])
    if m := _WEEKDAY.search(query):
        today = _midnight(now)
        if m["day"].lower() == "weekend":
            back = (today.weekday() - 5) % 7 or 7
            start = today - timedelta(days=back)
            return TimeRange(start, start + timedelta(days=2) + PADDING, m[0])
        back = (today.weekday() - WEEKDAYS.index(m["day"].lower())) % 7 or 7
        start = today - timedelta(days=back)
        return TimeRange(start, start + timedelta(days=1) + PADDING, m[0])
    if m := _THIS.search(query):
        unit = m["unit"].lower()
        today = _midnight(now)
        start = {
            "day": today,
            "week": today - timedelta(days=today.weekday()),
            "month": today.replace(day=1),
            "year": today.replace(month=1, day=1),
        }[unit]
        return TimeRange(start, now, m[0])
    if m := _MONTH.search(query):
        month = MONTHS.index(m["month"].lower()) + 1
        year = int(m["year"]) if m["year"] else now.year if month <= now.month else now.year - 1
        start = now.replace(year=year, month=month, day=1, hour=0, minute=0, second=0, microsecond=0)
        end = start.replace(year=year + 1, month=1) if month == 12 else start.replace(month=month + 1)
        if m[0].lower().startswith("since"):
            return TimeRange(start, now, m[0])
        return TimeRange(start, min(now, end + PADDING), m[0])
    if m := _YESTERDAY.search(query):
        today = _midnight(now)
        return TimeRange(today - timedelta(days=1), today + PADDING, m[0])
    if m := _BEFORE_TODAY.search(query):
        return TimeRange(None, _midnight(now), m[0])
    return None
