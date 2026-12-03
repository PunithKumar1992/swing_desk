"""Global cues (V2 M3): Brent, WTI, gold, dollar index, USDINR, US 10Y, S&P 500, Nasdaq, Nikkei, Hang Seng."""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

import duckdb
import pandas as pd

from ..core import config, db
from .net import yf_session

log = logging.getLogger("swingdesk.global_cues")

CUES = {"Brent": "BZ=F", "WTI": "CL=F", "Gold": "GC=F", "Dollar index": "DX-Y.NYB", "USDINR": "INR=X",
        "US 10Y": "^TNX", "S&P 500": "^GSPC", "Nasdaq": "^IXIC", "Nikkei": "^N225", "Hang Seng": "^HSI"}


def fetch(con: duckdb.DuckDBPyConnection, days: int = 420) -> int:
    import yfinance as yf

    cues = config.get_v2("cues.symbols") or CUES
    sess = yf_session()
    start = (date.today() - timedelta(days=days)).isoformat()
    total = 0
    for name, tk in cues.items():
        try:
            h = yf.download(tk, start=start, progress=False, auto_adjust=False, threads=False, **({"session": sess} if sess else {}))
        except Exception as e:  # noqa: BLE001
            log.warning("cue %s (%s) failed: %s", name, tk, e)
            continue
        if h is None or h.empty:
            log.warning("cue %s (%s): no data", name, tk)
            continue
        if isinstance(h.columns, pd.MultiIndex):
            h.columns = h.columns.get_level_values(0)
        c = h["Close"].dropna()
        df = pd.DataFrame({"date": pd.to_datetime(c.index).tz_localize(None).normalize(), "name": name, "close": c.to_numpy()})
        df["chg_1d_pct"] = df["close"].pct_change() * 100
        df["chg_5d_pct"] = df["close"].pct_change(5) * 100
        if name == "US 10Y":  # yields: show the change in basis points instead of percent
            df["chg_1d_pct"] = df["close"].diff() * 100
            df["chg_5d_pct"] = df["close"].diff(5) * 100
        df["updated_at"] = datetime.now()
        total += db.replace_rows(con, "global_cues", df, ["date", "name"])
    return total


def summary(con: duckdb.DuckDBPyConnection, asof=None) -> str:
    """'Brent +2.1%, USDINR +0.3%, US 10Y +6 bp, S&P -0.8%, Nikkei -1.1%' using the latest value on or before asof."""
    q = con.execute("""SELECT name, arg_max(chg_1d_pct, date) chg FROM global_cues WHERE (? IS NULL OR date <= ?)
                       GROUP BY name""", [asof, asof]).df()
    if q.empty:
        return "Global cues not loaded yet"
    order = ["Brent", "USDINR", "US 10Y", "S&P 500", "Nasdaq", "Nikkei", "Hang Seng", "Gold", "Dollar index", "WTI"]
    parts = []
    for n in order:
        r = q[q["name"] == n]
        if r.empty or pd.isna(r["chg"].iloc[0]):
            continue
        v = float(r["chg"].iloc[0])
        parts.append(f"{n} {v:+.0f} bp" if n == "US 10Y" else f"{n} {v:+.1f}%")
    return ", ".join(parts)
