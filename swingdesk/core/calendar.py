"""Trading-day logic. The trading calendar is learned from the dates that have a bhavcopy."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import duckdb

IST = ZoneInfo("Asia/Kolkata")
PUBLISH_TIME = time(18, 30)  # bhavcopy with delivery is usually out by 7-8 PM IST


def now_ist() -> datetime:
    return datetime.now(IST)


def weekdays(start: date, end: date) -> list[date]:
    """All Monday-Friday dates between start and end, inclusive."""
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def target_date() -> date:
    """The session update.py should load: today after publish time, else the previous weekday."""
    n = now_ist()
    d = n.date()
    if n.time() < PUBLISH_TIME:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def loaded_dates(con: duckdb.DuckDBPyConnection) -> set[date]:
    return {r[0] for r in con.execute("SELECT DISTINCT date FROM prices_raw").fetchall()}


def refresh_calendar(con: duckdb.DuckDBPyConnection) -> None:
    """Rebuild trading_calendar from loaded price dates (weekdays without data = holidays)."""
    con.execute("DELETE FROM trading_calendar")
    con.execute("""
        INSERT INTO trading_calendar
        WITH d AS (SELECT DISTINCT date FROM prices_raw),
             r AS (SELECT min(date) lo, max(date) hi FROM d),
             days AS (SELECT CAST(x AS DATE) AS date FROM r, range(r.lo, r.hi + INTERVAL 1 DAY, INTERVAL 1 DAY) t(x))
        SELECT days.date, d.date IS NOT NULL,
               CASE WHEN d.date IS NULL AND dayofweek(days.date) NOT IN (0, 6) THEN 'holiday' END
        FROM days LEFT JOIN d USING (date)
        WHERE dayofweek(days.date) NOT IN (0, 6)""")
