from datetime import date, timedelta
from functools import lru_cache

import exchange_calendars as calendars


@lru_cache(maxsize=32)
def sessions(start: date, end: date) -> tuple[date, ...]:
    if start >= end:
        return ()
    # Build beyond the requested edges so weekends/holidays at boundaries slice correctly.
    exchange = calendars.get_calendar("XNYS", start=str(start - timedelta(days=7)), end=str(end + timedelta(days=7)))
    return tuple(stamp.date() for stamp in exchange.sessions if start <= stamp.date() < end)
