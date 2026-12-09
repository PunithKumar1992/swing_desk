"""Fundamentals (PE, EPS, market cap, promoter %, quarterly results) and the earnings calendar.

Sources: Screener.in-style CSV exports dropped in data/fundamentals/ win; yfinance fills the rest.
Missing values stay empty - a page never breaks on them.
"""
from __future__ import annotations

import json
import logging
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from ..core import config, db
from .net import NotPublished, client, yf_session

log = logging.getLogger("swingdesk.fundamentals")


def _due(con: duckdb.DuckDBPyConnection) -> bool:
    last = con.execute("SELECT max(updated_on) FROM fundamentals").fetchall()[0][0]
    return last is None or (date.today() - last).days >= int(config.get("data.fundamentals_refresh_days", 7))


def load_exports(con: duckdb.DuckDBPyConnection) -> int:
    """Read data/fundamentals/fundamentals.csv (symbol,pe,eps_ttm,mcap,promoter_pct) and
    quarterly.csv (symbol,quarter,sales,eps[,is_annual]) when present."""
    folder = config.path("fundamentals_dir")
    folder.mkdir(parents=True, exist_ok=True)
    n = 0
    f = folder / "fundamentals.csv"
    if f.exists():
        df = pd.read_csv(f)
        if "updated_on" not in df.columns and "as_of_date" in df.columns:
            df["updated_on"] = df["as_of_date"]
        if "updated_on" not in df.columns:
            # Do not make an undated export look current just because it was imported today.
            df["updated_on"] = pd.NaT
        df["updated_on"] = pd.to_datetime(df["updated_on"], errors="coerce").dt.date
        if "fundamentals_source" not in df.columns:
            df["fundamentals_source"] = "CSV export; source date must be supplied separately"
        else:
            df["fundamentals_source"] = df["fundamentals_source"].fillna("CSV export; source date must be supplied separately")
        n += db.replace_rows(con, "fundamentals", df[[c for c in df.columns if c in
                             ("symbol", "pe", "eps_ttm", "mcap", "promoter_pct", "total_debt", "total_cash",
                              "debt_to_equity", "current_ratio", "quick_ratio", "return_on_equity", "return_on_assets",
                              "profit_margin", "operating_margin", "revenue_growth", "earnings_growth", "free_cash_flow",
                              "total_revenue", "fundamentals_source", "updated_on")]], ["symbol"])
    q = folder / "quarterly.csv"
    if q.exists():
        df = pd.read_csv(q)
        df["is_annual"] = df.get("is_annual", False)
        df = _with_changes(df)
        n += db.replace_rows(con, "quarterly_results", df, ["symbol", "is_annual"])
    return n


def _with_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Year-on-year % change (4 quarters back for quarterly, 1 year back for annual)."""
    df = df.sort_values(["symbol", "is_annual", "quarter"]).reset_index(drop=True)
    k = np.where(df["is_annual"].astype(bool), 1, 4)
    g = df.groupby(["symbol", "is_annual"], sort=False)
    prev_s = np.where(k == 1, g["sales"].shift(1), g["sales"].shift(4))
    prev_e = np.where(k == 1, g["eps"].shift(1), g["eps"].shift(4))
    df["sales_chg_pct"] = np.where(prev_s > 0, (df["sales"] / prev_s - 1) * 100, np.nan)
    df["eps_chg_pct"] = np.where(np.abs(prev_e) > 0, (df["eps"] - prev_e) / np.abs(prev_e) * 100, np.nan)
    return df


def refresh_yfinance(con: duckdb.DuckDBPyConnection, force: bool = False) -> int:
    """Weekly refresh for the most liquid stocks (limit in config)."""
    if not force and not _due(con):
        return 0
    import yfinance as yf

    limit = int(config.get("data.fundamentals_max_symbols", 600))
    syms = [r[0] for r in con.execute("""
        SELECT symbol FROM indicators WHERE date = (SELECT max(date) FROM indicators)
        ORDER BY turnover_sma20 DESC NULLS LAST LIMIT ?""", [limit]).fetchall()]
    fund, quarters = [], []
    sess = yf_session()
    for s in syms:
        try:
            t = yf.Ticker(s + ".NS", session=sess) if sess else yf.Ticker(s + ".NS")
            info = t.info or {}
            fund.append({"symbol": s, "pe": info.get("trailingPE"), "eps_ttm": info.get("trailingEps"),
                         "mcap": info.get("marketCap"), "promoter_pct": (info.get("heldPercentInsiders") or np.nan) * 100,
                         "total_debt": info.get("totalDebt"), "total_cash": info.get("totalCash"),
                         "debt_to_equity": info.get("debtToEquity"), "current_ratio": info.get("currentRatio"),
                         "quick_ratio": info.get("quickRatio"), "return_on_equity": info.get("returnOnEquity"),
                         "return_on_assets": info.get("returnOnAssets"), "profit_margin": info.get("profitMargins"),
                         "operating_margin": info.get("operatingMargins"), "revenue_growth": info.get("revenueGrowth"),
                         "earnings_growth": info.get("earningsGrowth"), "free_cash_flow": info.get("freeCashflow"),
                         "total_revenue": info.get("totalRevenue"), "fundamentals_source": "Yahoo Finance via yfinance",
                         "updated_on": date.today()})
            for annual, stmt in ((False, t.quarterly_income_stmt), (True, t.income_stmt)):
                if stmt is None or stmt.empty:
                    continue
                sales = stmt.loc["Total Revenue"] if "Total Revenue" in stmt.index else None
                eps = stmt.loc["Diluted EPS"] if "Diluted EPS" in stmt.index else (
                    stmt.loc["Basic EPS"] if "Basic EPS" in stmt.index else None)
                if sales is None:
                    continue
                for col in stmt.columns[:8]:
                    quarters.append({"symbol": s, "quarter": pd.Timestamp(col).strftime("%Y-%m"),
                                     "sales": sales.get(col), "eps": eps.get(col) if eps is not None else np.nan,
                                     "is_annual": annual})
        except Exception as e:  # noqa: BLE001 - one bad ticker never stops the refresh
            log.debug("fundamentals %s failed: %s", s, e)
    n = db.replace_rows(con, "fundamentals", pd.DataFrame(fund), ["symbol"]) if fund else 0
    if quarters:
        q = _with_changes(pd.DataFrame(quarters))
        db.replace_rows(con, "quarterly_results", q, ["symbol", "is_annual"])
    load_exports(con)  # exports always win
    return n


def refresh_earnings(con: duckdb.DuckDBPyConnection) -> int:
    """Board-meeting / results calendar from the NSE event calendar (best effort)."""
    try:
        rows = json.loads(client().get(config.get("sources.event_calendar"), needs_cookies=True))
    except (NotPublished, ConnectionError, ValueError) as e:
        log.info("event calendar unavailable: %s", e)
        return 0
    df = pd.DataFrame(rows)
    if df.empty or "symbol" not in df:
        return 0
    df = pd.DataFrame({
        "symbol": df["symbol"].astype(str).str.strip(),
        "date": pd.to_datetime(df.get("date"), format="%d-%b-%Y", errors="coerce"),
        "purpose": df.get("purpose", "").astype(str),
        "source": "nse",
    }).dropna(subset=["date"])
    df = df[df["purpose"].str.contains("result|financial", case=False, na=False)]
    return db.replace_rows(con, "earnings_calendar", df, ["symbol", "date"])


def next_and_last_result(con: duckdb.DuckDBPyConnection, symbol: str, today: date) -> tuple[date | None, date | None]:
    r = con.execute("""SELECT min(date) FILTER (WHERE date >= ?), max(date) FILTER (WHERE date < ?)
                       FROM earnings_calendar WHERE symbol = ?""", [today, today, symbol]).fetchall()
    return (r[0][0], r[0][1]) if r else (None, None)

