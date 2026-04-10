"""
Entity extractor — pulls day, duration, time, and task title from raw user text.
Uses regex patterns; no ML required.
"""

import re
from datetime import date, timedelta
from typing import Optional

# ── Day patterns ────────────────────────────────────────────────────────────
_RELATIVE_DAYS = {
    "today": 0,
    "tonight": 0,
    "tomorrow": 1,
    "day after tomorrow": 2,
}

_WEEKDAY_NAMES = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

# ── Duration patterns ────────────────────────────────────────────────────────
_DURATION_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(hours?|hrs?|h\b|minutes?|mins?|m\b)",
    re.IGNORECASE,
)

# ── Time patterns ─────────────────────────────────────────────────────────────
# Matches: "at 10 PM", "at 10:30 pm", "at 22:00", "10am", "10 am", "10:30"
_TIME_RE = re.compile(
    r"\bat\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b"
    r"|"
    r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
    re.IGNORECASE,
)

# Words to strip when guessing the task title
_NOISE_WORDS = re.compile(
    r"\b(i need to|i want to|i have to|i'd like to|please|can you|"
    r"add|schedule|plan|book|create|set up|block time for|"
    r"remove|delete|cancel|reschedule|move|change|push|"
    r"a|an|the|my|for|on|at|to|this|next|every|morning|afternoon|evening)\b",
    re.IGNORECASE,
)


def extract_day(text: str) -> Optional[str]:
    """Return an ISO date string (YYYY-MM-DD) or None."""
    lower = text.lower()
    today = date.today()

    # Relative: today / tonight / tomorrow / day after tomorrow
    for word, delta in _RELATIVE_DAYS.items():
        if word in lower:
            return (today + timedelta(days=delta)).isoformat()

    # "next Monday" or plain "Monday"
    next_match = re.search(r"\bnext\s+(\w+)\b", lower)
    plain_match = re.search(
        r"\b(" + "|".join(_WEEKDAY_NAMES.keys()) + r")\b", lower
    )

    target = None
    add_week = False

    if next_match:
        word = next_match.group(1)
        if word in _WEEKDAY_NAMES:
            target = _WEEKDAY_NAMES[word]
            add_week = True
    elif plain_match:
        target = _WEEKDAY_NAMES[plain_match.group(1)]

    if target is not None:
        days_ahead = (target - today.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7  # same weekday → next week
        if add_week:
            days_ahead += 7
        return (today + timedelta(days=days_ahead)).isoformat()

    return None


def extract_time(text: str) -> Optional[str]:
    """Return preferred start time as 'HH:MM' (24-hour), or None."""
    match = _TIME_RE.search(text)
    if not match:
        return None

    # Group layout: (at_hour, at_min, at_ampm, bare_hour, bare_min, bare_ampm)
    if match.group(1) is not None:
        hour = int(match.group(1))
        minute = int(match.group(2)) if match.group(2) else 0
        ampm = (match.group(3) or "").lower()
    else:
        hour = int(match.group(4))
        minute = int(match.group(5)) if match.group(5) else 0
        ampm = (match.group(6) or "").lower()

    if ampm == "pm" and hour != 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0

    # Clamp to valid range
    hour = max(0, min(hour, 23))
    return f"{hour:02d}:{minute:02d}"


def extract_duration(text: str) -> Optional[int]:
    """Return duration in minutes, or None."""
    match = _DURATION_RE.search(text)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit.startswith("h"):
        return int(value * 60)
    return int(value)


def extract_title(text: str) -> str:
    """Best-effort task title from user text."""
    cleaned = text.lower()

    # Remove duration phrases
    cleaned = _DURATION_RE.sub("", cleaned)

    # Remove day references
    for word in list(_RELATIVE_DAYS.keys()) + list(_WEEKDAY_NAMES.keys()):
        cleaned = re.sub(r"\b" + word + r"\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bnext\b", "", cleaned, flags=re.IGNORECASE)

    # Remove time references like "at 10 PM", "at 10:30", "10am"
    cleaned = _TIME_RE.sub("", cleaned)

    # Remove noise command words
    cleaned = _NOISE_WORDS.sub(" ", cleaned)

    # Collapse whitespace and strip punctuation edges
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Title-case result
    return cleaned.title() if cleaned else "Task"


def extract_entities(text: str) -> dict:
    """Return a dict with keys: day, time, duration_minutes, title."""
    return {
        "day": extract_day(text),
        "time": extract_time(text),
        "duration_minutes": extract_duration(text),
        "title": extract_title(text),
    }
