"""Event calendar (V2 M3): data/events.csv that you edit, plus rule-based F&O expiry dates and exchange holidays."""
from __future__ import annotations

import calendar as cal
from datetime import date, datetime, timedelta

import duckdb
import pandas as pd

from ..core import config

HEADER = "date,event,region,impact,note\n"
SEED = HEADER + (
    "2027-02-01,Union Budget,India,High,Every year on 1 Feb (special session if a weekend)\n"
    "# Add RBI MPC, FOMC, India/US CPI, GDP, OPEC and election dates here. Impact = High, Medium or Low.\n"
)


def events_path():
    p = config.ROOT / "data" / "events.csv"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(SEED, encoding="utf-8")
    return p


def themes_path():
    p = config.ROOT / "data" / "themes.csv"
    if not p.exists():
        p.write_text("symbol,theme\n", encoding="utf-8")
    return p


def expiry_dates(start: date, end: date, weekday: int, rule: str = "last") -> list[date]:
    """Monthly F&O expiry: the last `weekday` (0 = Monday) of each month. Holidays shift it a day earlier."""
    out = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        last_day = cal.monthrange(y, m)[1]
        d = date(y, m, last_day)
        while d.weekday() != weekday:
            d -= timedelta(days=1)
        if start <= d <= end:
            out.append(d)
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def load(con: duckdb.DuckDBPyConnection) -> int:
    rows = []
    try:
        ev = pd.read_csv(events_path(), comment="#", skip_blank_lines=True)
        ev = ev.dropna(subset=["date", "event"])
        for r in ev.itertuples():
            d = pd.to_datetime(r.date, errors="coerce")
            if pd.notna(d):
                rows.append({"date": d, "event": str(r.event), "region": str(getattr(r, "region", "") or ""),
                             "impact": str(getattr(r, "impact", "Medium") or "Medium").title(),
                             "note": str(getattr(r, "note", "") or "") if pd.notna(getattr(r, "note", None)) else "",
                             "source": "events.csv"})
    except (ValueError, KeyError):
        pass
    today = date.today()
    wd = int(config.get_v2("gate.expiry_weekday", 1))
    hol = {r[0] for r in con.execute("SELECT date FROM trading_calendar WHERE NOT is_trading").fetchall()}
    for d in expiry_dates(today - timedelta(days=400), today + timedelta(days=120), wd):
        while d in hol or d.weekday() >= 5:
            d -= timedelta(days=1)
        rows.append({"date": pd.Timestamp(d), "event": "Monthly F&O expiry", "region": "India", "impact": "Medium",
                     "note": f"rule: last {cal.day_name[wd]} of the month (config v2.gate.expiry_weekday)", "source": "rule"})
    for d in sorted(hol):
        if d >= today - timedelta(days=400):
            rows.append({"date": pd.Timestamp(d), "event": "Exchange holiday", "region": "India", "impact": "Low", "note": "",
                         "source": "calendar"})
    con.execute("DELETE FROM event_calendar")
    if not rows:
        return 0
    df = pd.DataFrame(rows).assign(updated_at=datetime.now())
    con.register("_ev", df)
    con.execute("INSERT INTO event_calendar BY NAME SELECT * FROM _ev")
    con.unregister("_ev")
    return len(df)


def upcoming(con: duckdb.DuckDBPyConnection, asof, sessions: int = 2, impact: str | None = "High") -> pd.DataFrame:
    """Events from asof through the next `sessions` trading sessions (weekdays)."""
    end = pd.Timestamp(asof)
    n = 0
    while n < sessions:
        end += pd.Timedelta(days=1)
        if end.weekday() < 5:
            n += 1
    q = "SELECT date, event, region, impact, note FROM event_calendar WHERE date BETWEEN ? AND ?"
    df = con.execute(q + (" AND impact = ?" if impact else "") + " ORDER BY date",
                     [pd.Timestamp(asof), end] + ([impact] if impact else [])).df()
    return df


__all__ = ["load", "upcoming", "expiry_dates", "events_path", "themes_path"]
