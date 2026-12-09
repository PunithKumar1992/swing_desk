"""Database helpers.

Two stores, chosen so the app and the nightly updater never block each other:

* data/swing.duckdb  - market data and every computed table. Written only by update.py /
  backfill.py. The app opens it read-only with short-lived connections.
* data/user.sqlite   - watchlist, trades, notes, backtests. Written by the app (SQLite handles
  several processes safely), read by update.py for watchlist tier updates.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterator, Sequence

import duckdb
import pandas as pd

from . import config

MARKET_SCHEMA = """
CREATE TABLE IF NOT EXISTS trading_calendar (date DATE PRIMARY KEY, is_trading BOOLEAN, note VARCHAR);
CREATE TABLE IF NOT EXISTS universe (
    symbol VARCHAR PRIMARY KEY, name VARCHAR, isin VARCHAR, series VARCHAR, listing_date DATE,
    sector VARCHAR, industry VARCHAR, cap_bucket VARCHAR, is_fno BOOLEAN, is_surveillance BOOLEAN,
    is_active BOOLEAN, updated_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS symbol_map (old_symbol VARCHAR, new_symbol VARCHAR, change_date DATE);
CREATE TABLE IF NOT EXISTS fundamentals (
    symbol VARCHAR PRIMARY KEY, pe DOUBLE, eps_ttm DOUBLE, mcap DOUBLE, promoter_pct DOUBLE,
    total_debt DOUBLE, total_cash DOUBLE, debt_to_equity DOUBLE, current_ratio DOUBLE, quick_ratio DOUBLE,
    return_on_equity DOUBLE, return_on_assets DOUBLE, profit_margin DOUBLE, operating_margin DOUBLE,
    revenue_growth DOUBLE, earnings_growth DOUBLE, free_cash_flow DOUBLE, total_revenue DOUBLE,
    fundamentals_source VARCHAR, updated_on DATE);
CREATE TABLE IF NOT EXISTS quarterly_results (
    symbol VARCHAR, quarter VARCHAR, sales DOUBLE, sales_chg_pct DOUBLE, eps DOUBLE,
    eps_chg_pct DOUBLE, is_annual BOOLEAN);
CREATE TABLE IF NOT EXISTS earnings_calendar (symbol VARCHAR, date DATE, purpose VARCHAR, source VARCHAR);
CREATE TABLE IF NOT EXISTS index_members (index_name VARCHAR, symbol VARCHAR, updated_on DATE);

CREATE TABLE IF NOT EXISTS prices_raw (
    symbol VARCHAR, date DATE, series VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
    prev_close DOUBLE, last DOUBLE, avg_price DOUBLE, volume DOUBLE, turnover DOUBLE, trades DOUBLE,
    deliv_qty DOUBLE, deliv_pct DOUBLE, PRIMARY KEY (symbol, date));
CREATE TABLE IF NOT EXISTS adj_factors (symbol VARCHAR, date DATE, factor DOUBLE, source VARCHAR, status VARCHAR);
CREATE TABLE IF NOT EXISTS prices_adj (
    symbol VARCHAR, date DATE, o DOUBLE, h DOUBLE, l DOUBLE, c DOUBLE, v DOUBLE, turnover DOUBLE,
    trades DOUBLE, deliv_pct DOUBLE, deliv_qty DOUBLE, prev_c DOUBLE);
CREATE TABLE IF NOT EXISTS index_prices (
    index_name VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
    PRIMARY KEY (index_name, date));
CREATE TABLE IF NOT EXISTS fno_oi (
    symbol VARCHAR, date DATE, fut_oi DOUBLE, fut_oi_chg DOUBLE, fut_oi_chg_pct DOUBLE,
    fut_close DOUBLE, fut_volume DOUBLE, oi_signal VARCHAR);
CREATE TABLE IF NOT EXISTS participant_oi (
    date DATE, participant VARCHAR, fut_idx_long DOUBLE, fut_idx_short DOUBLE,
    fut_stk_long DOUBLE, fut_stk_short DOUBLE);
CREATE TABLE IF NOT EXISTS fii_dii (
    date DATE PRIMARY KEY, fii_buy DOUBLE, fii_sell DOUBLE, fii_net DOUBLE,
    dii_buy DOUBLE, dii_sell DOUBLE, dii_net DOUBLE);
CREATE TABLE IF NOT EXISTS deals (
    date DATE, symbol VARCHAR, client VARCHAR, side VARCHAR, type VARCHAR, qty DOUBLE, price DOUBLE,
    pct_of_volume DOUBLE);

CREATE TABLE IF NOT EXISTS indicators (
    symbol VARCHAR, date DATE, c DOUBLE,
    ema10 DOUBLE, ema20 DOUBLE, ema21 DOUBLE, ema50 DOUBLE, ema100 DOUBLE,
    sma50 DOUBLE, sma150 DOUBLE, sma200 DOUBLE, sma50_lag10 DOUBLE, sma200_lag DOUBLE,
    atr14 DOUBLE, atr_pct DOUBLE, tr DOUBLE,
    vol_sma10 DOUBLE, vol_sma20 DOUBLE, vol_sma50 DOUBLE, rvol DOUBLE,
    turnover_sma20 DOUBLE, turnover_sma10 DOUBLE, ticket DOUBLE, ticket_ratio DOUBLE,
    deliv_sma20 DOUBLE, deliv_ratio DOUBLE, delivqty_sma20 DOUBLE,
    high_52w DOUBLE, low_52w DOUBLE,
    ret_1 DOUBLE, ret_21 DOUBLE, ret_63 DOUBLE, ret_126 DOUBLE, ret_189 DOUBLE, ret_252 DOUBLE,
    ext10 DOUBLE, ext21 DOUBLE, ext50 DOUBLE, ext200 DOUBLE,
    sig10 DOUBLE, sig21 DOUBLE, sig50 DOUBLE, sig200 DOUBLE,
    composite DOUBLE, up_heat INTEGER, down_heat INTEGER, heat_label VARCHAR,
    stage INTEGER, n_hist INTEGER, liquid BOOLEAN);
CREATE TABLE IF NOT EXISTS rs_daily (
    symbol VARCHAR, date DATE, rs_score DOUBLE, rs_rating DOUBLE, rs_rating_cap DOUBLE,
    rs_chg_21 DOUBLE, rs_line DOUBLE, rs_line_high_flag BOOLEAN, rs_leads_price_flag BOOLEAN);
CREATE TABLE IF NOT EXISTS ext_thresholds (
    ma VARCHAR, cap_bucket VARCHAR, side VARCHAR, s1 DOUBLE, s2 DOUBLE, s3 DOUBLE, n BIGINT,
    calibrated_on DATE);
CREATE TABLE IF NOT EXISTS market_breadth (
    date DATE PRIMARY KEY, n_liquid INTEGER, adv INTEGER, dec INTEGER, unch INTEGER, adv_ratio DOUBLE,
    pct_above_ema10 DOUBLE, pct_above_ema20 DOUBLE, pct_above_ema50 DOUBLE, pct_above_ema100 DOUBLE,
    n_above_ema10 INTEGER, n_above_ema20 INTEGER, n_above_ema50 INTEGER, n_above_ema100 INTEGER,
    pct_above20 DOUBLE, pct_above50 DOUBLE, pct_above200 DOUBLE, new_highs INTEGER, new_lows INTEGER,
    up4 INTEGER, down4 INTEGER, up25q INTEGER, down25q INTEGER, up_vol DOUBLE, down_vol DOUBLE,
    total_vol DOUBLE, stage2_pct DOUBLE, ad_line DOUBLE, thrust_flag BOOLEAN, cap_divergence DOUBLE);
CREATE TABLE IF NOT EXISTS index_breadth (
    index_name VARCHAR, date DATE, close DOUBLE, ret_1d DOUBLE, members INTEGER, adv INTEGER,
    dec INTEGER, unch INTEGER, pct_above_ema20 DOUBLE, pct_above_ema50 DOUBLE);
CREATE TABLE IF NOT EXISTS regime (
    date DATE PRIMARY KEY, score DOUBLE, state VARCHAR, risk_mult DOUBLE, c_trend DOUBLE,
    c_breadth DOUBLE, c_leadership DOUBLE, c_distribution DOUBLE, c_vol DOUBLE, c_flow DOUBLE,
    c_leaders DOUBLE, dist_days INTEGER, ftd_flag BOOLEAN, notes VARCHAR);
CREATE TABLE IF NOT EXISTS sector_daily (
    sector VARCHAR, date DATE, members INTEGER, idx_value DOUBLE, ret_1d DOUBLE, ret_5d DOUBLE,
    ret_21d DOUBLE, ret_63d DOUBLE, rs_ratio DOUBLE, rs_momentum DOUBLE, quadrant VARCHAR,
    adv INTEGER, dec INTEGER, adv_pct DOUBLE, pct_above50 DOUBLE, turnover DOUBLE,
    turnover_ratio DOUBLE, deliv_chg DOUBLE, net_highs INTEGER, wake_count INTEGER,
    big_buy_turnover DOUBLE, big_sell_turnover DOUBLE, interest_score DOUBLE, sudden_flag BOOLEAN);
CREATE TABLE IF NOT EXISTS interest_signals (
    symbol VARCHAR, date DATE, signal_type VARCHAR, dormant_days INTEGER, rvol DOUBLE,
    turnover_x DOUBLE, deliv_x DOUBLE, ticket_x DOUBLE, range_x DOUBLE, ret_1 DOUBLE,
    deliv_pct DOUBLE, money_type VARCHAR, direction VARCHAR, oi_signal VARCHAR, deal_flag VARCHAR,
    cluster BOOLEAN, score DOUBLE);
CREATE TABLE IF NOT EXISTS screen_results (
    date DATE, screen_id VARCHAR, symbol VARCHAR, score DOUBLE, rank INTEGER, setup VARCHAR,
    "pivot" DOUBLE, stop DOUBLE, details_json VARCHAR);
CREATE TABLE IF NOT EXISTS meta (key VARCHAR PRIMARY KEY, value VARCHAR);
CREATE TABLE IF NOT EXISTS run_log (
    run_id VARCHAR, step VARCHAR, status VARCHAR, rows BIGINT, seconds DOUBLE, message VARCHAR,
    run_time TIMESTAMP);
"""

USER_SCHEMA = """
CREATE TABLE IF NOT EXISTS watchlist (
    symbol TEXT PRIMARY KEY, tier TEXT, tier_locked INTEGER DEFAULT 0, added_on TEXT, pivot REAL,
    stop REAL, target REAL, setup TEXT, notes TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, side TEXT, setup TEXT, entry_date TEXT,
    entry REAL, stop REAL, qty REAL, exit_date TEXT, exit REAL, fees REAL, r_multiple REAL,
    regime_at_entry TEXT, sector TEXT, cap_bucket TEXT, notes TEXT, screenshot TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS notes (symbol TEXT PRIMARY KEY, text TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id TEXT PRIMARY KEY, screen_id TEXT, params_json TEXT, started TEXT, stats_json TEXT);
CREATE TABLE IF NOT EXISTS backtest_trades (
    run_id TEXT, symbol TEXT, entry_date TEXT, exit_date TEXT, entry REAL, exit REAL, stop REAL,
    r_multiple REAL, pnl_pct REAL, exit_reason TEXT, regime TEXT, sector TEXT, cap_bucket TEXT);
CREATE TABLE IF NOT EXISTS paper_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, setup TEXT, kind TEXT, plan_date TEXT, created_at TEXT,
    plan_entry REAL, max_buy REAL, stop REAL, t1 REAL, t2 REAL, qty INTEGER, valid_sessions INTEGER,
    regime_state TEXT, verdict TEXT, score REAL, status TEXT, entry_date TEXT, entry REAL, exit_date TEXT, exit REAL,
    exit_reason TEXT, r_multiple REAL, pnl REAL, t1_hit INTEGER DEFAULT 0, cur_stop REAL, last_close REAL, notes TEXT,
    updated_at TEXT);
CREATE TABLE IF NOT EXISTS user_settings (key TEXT PRIMARY KEY, value TEXT, updated_at TEXT);
"""


class DatabaseBusy(RuntimeError):
    """Raised when the market database is locked by a running update."""


_INIT_LOCK = threading.Lock()


WRITER_WAIT_S = 180.0   # how long a writer keeps trying while the app's short reads hold the file
_WAITING_FRESH_S = 15.0  # a waiting flag older than this is stale (its writer stopped refreshing it)


def _waiting_path():
    """Flag a writer keeps fresh while it waits for the lock. Readers in other processes back off while it
    is fresh, so the app's constant short reads (every page, every viewer) cannot starve an update."""
    p = config.path("db")
    return p.with_name(p.name + ".writer-waiting")


def _writer_waiting() -> bool:
    f = _waiting_path()
    try:
        if time.time() - f.stat().st_mtime > _WAITING_FRESH_S:
            return False
        return f.read_text(encoding="utf-8").strip() != str(os.getpid())  # never block the writer's own reads
    except (OSError, ValueError):
        return False


def connect(read_only: bool = False, retries: int = 5) -> duckdb.DuckDBPyConnection:
    """Open the market DuckDB file. Read-only opens retry briefly if an update holds the lock;
    write opens wait up to WRITER_WAIT_S, asking readers to step aside meanwhile."""
    p = config.path("db")
    p.parent.mkdir(parents=True, exist_ok=True)
    if read_only and not p.exists():
        with _INIT_LOCK:
            if not p.exists():
                init_market()
    last: Exception | None = None
    if read_only:
        if _writer_waiting():
            raise DatabaseBusy("database is busy (an update is starting)")
        for i in range(retries):
            try:
                return duckdb.connect(str(p), read_only=True)
            except duckdb.IOException as e:  # locked by another process
                last = e
                time.sleep(0.4 * (i + 1))
        raise DatabaseBusy(f"database is busy (an update is probably running): {last}")
    flag = _waiting_path()
    deadline = time.time() + WRITER_WAIT_S
    try:
        while True:
            try:
                return duckdb.connect(str(p), read_only=False)
            except duckdb.IOException as e:  # readers (the app) or another writer hold the file
                last = e
                if time.time() >= deadline:
                    raise DatabaseBusy(f"database is busy (another process kept it open for "
                                       f"{WRITER_WAIT_S:.0f} s): {last}") from e
                try:
                    flag.write_text(str(os.getpid()), encoding="utf-8")  # refreshes the mtime too
                except OSError:
                    pass
                time.sleep(0.5)
    finally:
        try:
            if flag.read_text(encoding="utf-8").strip() == str(os.getpid()):
                flag.unlink()
        except OSError:
            pass


def marker_path():
    """File touched after every write session; the app uses its mtime to invalidate cached queries."""
    p = config.path("db")
    return p.with_name(p.name + ".updated")


@contextmanager
def market(read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    con = connect(read_only=read_only)
    try:
        yield con
    finally:
        con.close()
        if not read_only:
            try:
                marker_path().write_text(str(time.time()), encoding="utf-8")
            except OSError:
                pass


def init_market() -> None:
    with market() as con:
        con.execute(MARKET_SCHEMA)
        _migrate(con)
        from .migrate_v2 import migrate_market
        migrate_market(con)
        con.execute("""CREATE OR REPLACE VIEW v_latest AS
            SELECT 'prices_raw' AS tbl, max(date) AS last_date, count(*) AS rows FROM prices_raw
            UNION ALL SELECT 'prices_adj', max(date), count(*) FROM prices_adj
            UNION ALL SELECT 'index_prices', max(date), count(*) FROM index_prices
            UNION ALL SELECT 'indicators', max(date), count(*) FROM indicators
            UNION ALL SELECT 'rs_daily', max(date), count(*) FROM rs_daily
            UNION ALL SELECT 'market_breadth', max(date), count(*) FROM market_breadth
            UNION ALL SELECT 'regime', max(date), count(*) FROM regime
            UNION ALL SELECT 'sector_daily', max(date), count(*) FROM sector_daily
            UNION ALL SELECT 'interest_signals', max(date), count(*) FROM interest_signals
            UNION ALL SELECT 'screen_results', max(date), count(*) FROM screen_results
            UNION ALL SELECT 'fno_oi', max(date), count(*) FROM fno_oi
            UNION ALL SELECT 'participant_oi', max(date), count(*) FROM participant_oi
            UNION ALL SELECT 'fii_dii', max(date), count(*) FROM fii_dii
            UNION ALL SELECT 'deals', max(date), count(*) FROM deals
            UNION ALL SELECT 'earnings_calendar', max(date), count(*) FROM earnings_calendar""")


def _migrate(con: duckdb.DuckDBPyConnection) -> None:
    """Add columns introduced after a database was first created."""
    want = {"adj_factors": {"status": "VARCHAR"}, "fundamentals": {
        "total_debt": "DOUBLE", "total_cash": "DOUBLE", "debt_to_equity": "DOUBLE",
        "current_ratio": "DOUBLE", "quick_ratio": "DOUBLE", "return_on_equity": "DOUBLE",
        "return_on_assets": "DOUBLE", "profit_margin": "DOUBLE", "operating_margin": "DOUBLE",
        "revenue_growth": "DOUBLE", "earnings_growth": "DOUBLE", "free_cash_flow": "DOUBLE",
        "total_revenue": "DOUBLE", "fundamentals_source": "VARCHAR"}}
    for tbl, cols in want.items():
        have = {r[0] for r in con.execute(f"DESCRIBE {tbl}").fetchall()}
        for c, t in cols.items():
            if c not in have:
                con.execute(f"ALTER TABLE {tbl} ADD COLUMN {c} {t}")


MARKET_TABLES = ["prices_raw", "prices_adj", "adj_factors", "indicators", "rs_daily", "ext_thresholds", "market_breadth",
                 "index_breadth", "regime", "sector_daily", "interest_signals", "screen_results", "universe", "index_prices",
                 "index_members", "fii_dii", "participant_oi", "fno_oi", "deals", "earnings_calendar", "fundamentals",
                 "quarterly_results", "trading_calendar"]


def is_demo(con: duckdb.DuckDBPyConnection) -> bool:
    rows = con.execute("SELECT value FROM meta WHERE key = 'demo'").fetchall()
    return bool(rows and rows[0][0] == "1")


def set_demo(con: duckdb.DuckDBPyConnection, on: bool) -> None:
    con.execute("DELETE FROM meta WHERE key = 'demo'")
    if on:
        con.execute("INSERT INTO meta VALUES ('demo', '1')")


def wipe_market(con: duckdb.DuckDBPyConnection) -> None:
    for t in MARKET_TABLES:
        con.execute(f"DELETE FROM {t}")
    set_demo(con, False)


def replace_rows(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame,
                 keys: Sequence[str]) -> int:
    """Idempotent write: delete rows whose keys appear in df, then insert df (by column name)."""
    if df is None or df.empty:
        return 0
    con.register("_incoming", df)
    try:
        cond = " AND ".join(f"{table}.{k} = _incoming.{k}" for k in keys)
        con.execute(f"DELETE FROM {table} USING (SELECT DISTINCT {', '.join(keys)} FROM _incoming) _incoming WHERE {cond}")
        con.execute(f"INSERT INTO {table} BY NAME SELECT * FROM _incoming")
    finally:
        con.unregister("_incoming")
    return len(df)


def replace_dates(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame,
                  date_col: str = "date", extra_where: str = "") -> int:
    """Delete every row on the dates present in df, then insert df. Faster than key matching."""
    if df is None or df.empty:
        return 0
    con.register("_incoming", df)
    try:
        where = f" AND {extra_where}" if extra_where else ""
        con.execute(f"DELETE FROM {table} WHERE {date_col} IN (SELECT DISTINCT {date_col} FROM _incoming){where}")
        con.execute(f"INSERT INTO {table} BY NAME SELECT * FROM _incoming")
    finally:
        con.unregister("_incoming")
    return len(df)


def query(sql: str, params: Sequence | None = None) -> pd.DataFrame:
    """Read-only query against the market database (used by the app)."""
    with market(read_only=True) as con:
        return con.execute(sql, params or []).df()


# ---------------------------------------------------------------- user store (SQLite)
def user_conn() -> sqlite3.Connection:
    con = sqlite3.connect(str(config.path("user_db")), timeout=10)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(USER_SCHEMA)
    _migrate_user(con)
    return con


def _migrate_user(con: sqlite3.Connection) -> None:
    have = {r[1] for r in con.execute("PRAGMA table_info(trades)").fetchall()}
    for col, typ in (("cap_bucket", "TEXT"), ("screenshot", "TEXT")):
        if col not in have:
            con.execute(f"ALTER TABLE trades ADD COLUMN {col} {typ}")
    from .migrate_v2 import migrate_user
    migrate_user(con)


def user_query(sql: str, params: Sequence | None = None) -> pd.DataFrame:
    con = user_conn()
    try:
        return pd.read_sql_query(sql, con, params=params or [])
    finally:
        con.close()


def user_setting(key: str, default: str | None = None) -> str | None:
    """A small preference kept in the user store (so it is backed up with the journal)."""
    df = user_query("SELECT value FROM user_settings WHERE key = ?", [key])
    return default if df.empty else df["value"].iloc[0]


def set_user_setting(key: str, value: str) -> None:
    from datetime import datetime
    user_exec("INSERT INTO user_settings (key, value, updated_at) VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET "
              "value=excluded.value, updated_at=excluded.updated_at", [key, str(value), datetime.now().isoformat(timespec="seconds")])


def user_exec(sql: str, params: Sequence | None = None) -> int:
    con = user_conn()
    try:
        cur = con.execute(sql, params or [])
        con.commit()
        return cur.lastrowid or cur.rowcount
    finally:
        con.close()
