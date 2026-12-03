"""Cached, read-only data access for the app. Cache keys include the database file's mtime so a
finished update shows up immediately; pages only read precomputed tables."""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from swingdesk.core import config, db


def stamp() -> float:
    """Changes whenever the pipeline writes (marker file) or the database files change."""
    p = config.path("db")
    out = 0.0
    for f in (db.marker_path(), p, p.with_suffix(p.suffix + ".wal")):
        try:
            st_ = os.stat(f)
            out = max(out, st_.st_mtime_ns / 1e9) + st_.st_size * 1e-12
        except OSError:
            pass
    return out


@st.cache_data(ttl=3600, show_spinner=False, max_entries=256)
def _q(sql: str, params: tuple, _stamp: float) -> pd.DataFrame:
    return db.query(sql, list(params))


def q(sql: str, *params) -> pd.DataFrame:
    """Cached read-only query. Raises db.DatabaseBusy while an update holds the write lock."""
    return _q(sql, tuple(params), stamp())


def uq(sql: str, *params) -> pd.DataFrame:
    """User store (SQLite) - never cached, always fresh."""
    return db.user_query(sql, list(params))


def latest_date():
    d = q("SELECT max(date) d FROM indicators")["d"].iloc[0]
    return None if pd.isna(d) else pd.Timestamp(d)


def screen_dates() -> list:
    return list(q("SELECT DISTINCT date FROM screen_results ORDER BY date DESC LIMIT 260")["date"])


def regime_row(d=None) -> pd.Series | None:
    df = q("SELECT * FROM regime WHERE date = coalesce(?, (SELECT max(date) FROM regime))", d)
    return None if df.empty else df.iloc[0]


def symbols() -> pd.DataFrame:
    return q("""SELECT u.symbol, u.name, u.sector, u.cap_bucket, u.is_fno FROM universe u
                WHERE u.symbol IN (SELECT DISTINCT symbol FROM indicators WHERE date >= (SELECT max(date) - INTERVAL 30 DAY FROM indicators))
                ORDER BY u.symbol""")


def band() -> dict:
    """Key-number band: index levels and changes, FII/DII, regime."""
    idx = q("""SELECT index_name, close, (close / prev - 1) * 100 chg, date FROM (
                 SELECT index_name, date, close, lag(close) OVER (PARTITION BY index_name ORDER BY date) prev,
                        row_number() OVER (PARTITION BY index_name ORDER BY date DESC) rk
                 FROM index_prices) WHERE rk = 1""")
    flows = q("SELECT * FROM fii_dii ORDER BY date DESC LIMIT 1")
    return {"idx": idx.set_index("index_name") if not idx.empty else idx, "flows": flows.iloc[0] if not flows.empty else None,
            "regime": regime_row()}


def ticker_items(d) -> list[str]:
    out = []
    if d is None:
        return out
    r = q("""SELECT s.symbol, s.signal_type, u.sector FROM interest_signals s LEFT JOIN universe u USING (symbol)
             WHERE s.date = ? AND s.signal_type LIKE 'AWAKE%' ORDER BY s.score DESC LIMIT 8""", d)
    out += [f"<span class='am'>{x.symbol}</span> woke up <span class='mut'>({x.sector})</span>" for x in r.itertuples()]
    sec = q("SELECT sector FROM sector_daily WHERE date = ? AND sudden_flag", d)
    out += [f"<span class='key'>{x.sector.upper()}</span> sector sudden interest" for x in sec.itertuples()]
    c = q("""SELECT screen_id, count(*) n FROM screen_results WHERE date = ? AND screen_id IN ('S5','S7','S13','S6')
             GROUP BY 1""", d)
    names = {"S5": "VCP setups", "S7": "breakouts today", "S13": "episodic pivots", "S6": "pocket pivots"}
    out += [f"<span class='up'>{x.n}</span> {names[x.screen_id]}" for x in c.itertuples()]
    wl = uq("SELECT symbol, tier FROM watchlist WHERE tier IN ('TRIGGERED','NEAR PIVOT')")
    out += [f"<span class='am'>{x.symbol}</span> {x.tier.lower()}" for x in wl.itertuples()]
    return out


def details(js: str | None) -> dict:
    try:
        return json.loads(js) if js else {}
    except (TypeError, ValueError):
        return {}


def prices(symbol: str, days: int = 520) -> pd.DataFrame:
    return q("""SELECT a.date, a.o, a.h, a.l, a.c, a.v, a.turnover, a.deliv_pct, a.prev_c,
                       i.ema10, i.ema20, i.ema21, i.sma50, i.sma200, i.atr14, i.rvol, i.composite, i.turnover_sma10,
                       i.sig10, i.sig21, i.sig50, i.sig200, i.up_heat, i.down_heat, i.heat_label, i.stage,
                       i.high_52w, i.low_52w, i.liquid, i.vol_sma50, i.vol_sma20, i.atr_pct, i.ext10, i.ext21, i.ext50, i.ext200,
                       r.rs_rating, r.rs_chg_21, r.rs_line, r.rs_line_high_flag
                FROM prices_adj a LEFT JOIN indicators i USING (symbol, date) LEFT JOIN rs_daily r USING (symbol, date)
                WHERE a.symbol = ? ORDER BY a.date DESC LIMIT ?""", symbol, days).sort_values("date").reset_index(drop=True)
