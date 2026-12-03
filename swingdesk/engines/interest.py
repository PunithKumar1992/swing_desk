"""Interest Radar (Part 5.6): dormant-to-awake detector, quiet build-up, big vs small money proxy,
futures OI confirmation, deal flags, sector clusters and a 0-100 radar score."""
from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from ..core import config, db

log = logging.getLogger("swingdesk.interest")


def _streak(flag: pd.Series, sym: pd.Series) -> pd.Series:
    """Length of the current run of True values per symbol."""
    f = flag.fillna(False).astype(bool)
    brk = (~f).astype(int).groupby(sym, sort=False).cumsum()
    return f.astype(int).groupby([sym, brk], sort=False).cumsum()


def frame_signals(p: pd.DataFrame) -> pd.DataFrame:
    """p: long frame (symbol, date sorted) with prices_adj + indicator columns + sector.
    Returns every row with radar features; signal_type is None where nothing fired."""
    rc = config.get("radar")
    liq = config.get("liquidity")
    L = int(rc["dormancy_lookback"])
    W = int(rc["dormant_prior_window"])
    p = p.sort_values(["symbol", "date"]).reset_index(drop=True)
    sym = p["symbol"]
    g = p.groupby(sym, sort=False)

    def roll(col: str, n: int, how: str) -> pd.Series:
        return getattr(g[col].rolling(n, min_periods=max(3, n // 2)), how)().reset_index(level=0, drop=True)

    avg_l = roll("v", L, "mean").groupby(sym, sort=False).shift(1)
    prior = roll("v", W, "mean").groupby(sym, sort=False).shift(L + 1)
    max_rv = roll("rvol", L, "max").groupby(sym, sort=False).shift(1)
    rng = ((roll("h", L, "max") - roll("l", L, "min")) / p["c"]).groupby(sym, sort=False).shift(1) * 100
    dormant = (avg_l <= rc["dormant_vol_ratio"] * prior) & (max_rv <= rc["dormant_max_rvol"]) & (rng <= rc["dormant_max_range_pct"])
    p["dormant_prev"] = dormant.fillna(False)
    p["dormant_days"] = np.where(p["dormant_prev"], L + _streak(dormant, sym) - 1, 0)

    t20 = roll("turnover", 20, "mean").groupby(sym, sort=False).shift(1)
    p["turnover_x"] = p["turnover"] / t20.replace(0, np.nan)
    atr_prev = g["atr14"].shift(1)
    p["range_x"] = p["tr"] / atr_prev.replace(0, np.nan)
    p["deliv_x"] = p["deliv_qty"] / p["delivqty_sma20"].replace(0, np.nan)
    a = (p["rvol"] >= rc["awake_min_rvol"]) | (p["turnover_x"] >= rc["awake_min_turnover_x"])
    b = (p["range_x"] >= rc["awake_min_range_atr"]) | (p["ret_1"].abs() * 100 >= rc["awake_min_move_pct"])
    c = p["deliv_x"] >= rc["awake_min_deliv_ratio"]
    n = a.fillna(False).astype(int) + b.fillna(False).astype(int) + c.fillna(False).astype(int)
    awake = p["dormant_prev"] & (n >= 2)
    hc = awake & (n == 3)

    lo, hi = rc["small_build_rvol"]
    dpts = (p["deliv_pct"] - p["deliv_sma20"]) >= rc["small_build_deliv_pts"]
    k = int(rc["small_build_days"])
    dpts_run = dpts.astype(float).groupby(sym, sort=False).rolling(k, min_periods=k).min().reset_index(level=0, drop=True) == 1
    hi15 = roll("h", L, "max")
    quiet = ((p["rvol"] >= lo) & (p["rvol"] < hi) & dpts_run & (p["c"] > g["c"].shift(k)) & (p["ret_1"] > 0)
             & (p["c"] >= hi15 * (1 - rc["small_build_near_high_pct"] / 100)))

    rngd = (p["h"] - p["l"]).replace(0, np.nan)
    cpos = ((p["c"] - p["l"]) / rngd).fillna(0.5)
    big = ((p["rvol"] >= rc["big_min_rvol"]) & (p["ticket_ratio"] >= rc["big_ticket_ratio"])
           & ((p["deliv_pct"] >= rc["big_deliv_pct"]) | (p["deliv_ratio"] >= rc["big_deliv_ratio"])))
    big_buy = big & (p["ret_1"] > 0) & (cpos >= 0.5)
    big_sell = big & (p["ret_1"] < 0) & (cpos < 0.5)
    churn = (p["rvol"] >= rc["big_min_rvol"]) & (p["ticket_ratio"] < rc["retail_ticket_ratio"]) & (p["deliv_pct"] < rc["retail_deliv_pct"])
    p["money_type"] = np.select([big_buy, big_sell, churn], ["BIG BUY", "BIG SELL", "RETAIL CHURN"], "MIXED")
    p["direction"] = np.where(p["ret_1"] >= 0, "UP", "DOWN")

    tradable = (p["c"] >= liq["min_price"]) & (p["turnover"] >= liq["min_turnover_20d_cr"] * 1e7)
    p["signal_type"] = np.select(
        [hc & tradable, awake & tradable, quiet & tradable, big_buy & tradable, big_sell & tradable],
        ["AWAKE HC", "AWAKE", "QUIET BUILD", "BIG BUY", "BIG SELL"], "")
    p["signal_type"] = p["signal_type"].replace("", None)
    p["ticket_x"] = p["ticket_ratio"]
    return p


def _score(s: pd.DataFrame) -> pd.Series:
    clip = lambda x: x.clip(lower=0, upper=1).fillna(0)  # noqa: E731
    oi_or_deal = (s["oi_signal"].isin(["LONG BUILD-UP", "SHORT COVERING"]) | s["deal_flag"].notna()).astype(float)
    return (clip(s["rvol"] / 5) * 25 + clip(s["dormant_days"] / 45) * 15 + clip((s["ticket_x"] - 1) / 2) * 15
            + clip((s["deliv_x"] - 1) / 3) * 15 + clip((s["range_x"] - 1) / 2) * 10 + oi_or_deal * 10
            + s["cluster"].astype(float) * 10).round(1)


def compute(con: duckdb.DuckDBPyConnection, days: int | None = None) -> int:
    """Recompute the last `days` sessions of interest_signals (idempotent)."""
    days = days or int(config.get("data.history_interest_days", 120))
    dates = [r[0] for r in con.execute("SELECT DISTINCT date FROM indicators ORDER BY date DESC LIMIT ?",
                                       [days + 100]).fetchall()]
    if not dates:
        return 0
    keep_from = dates[min(days, len(dates)) - 1]
    p = con.execute("""
        SELECT a.symbol, a.date, a.o, a.h, a.l, a.c, a.v, a.turnover, a.trades, a.deliv_pct, a.deliv_qty,
               i.rvol, i.tr, i.atr14, i.ret_1, i.ticket_ratio, i.deliv_sma20, i.deliv_ratio, i.delivqty_sma20,
               coalesce(u.sector, 'Unmapped') AS sector
        FROM prices_adj a JOIN indicators i USING (symbol, date) LEFT JOIN universe u USING (symbol)
        WHERE a.date >= ? ORDER BY a.symbol, a.date""", [min(dates)]).df()
    f = frame_signals(p)
    s = f[f["signal_type"].notna() & (f["date"] >= pd.Timestamp(keep_from))].copy()
    if s.empty:
        con.execute("DELETE FROM interest_signals WHERE date >= ?", [keep_from])
        return 0
    oi = con.execute("SELECT symbol, date, oi_signal FROM fno_oi WHERE date >= ?", [keep_from]).df()
    s = s.merge(oi, on=["symbol", "date"], how="left")
    deals = con.execute("""SELECT symbol, date, string_agg(upper(type) || ' ' || side || ' ' ||
                                  coalesce(printf('%.1f%%', pct_of_volume), ''), ', ') AS deal_flag
                           FROM deals WHERE date >= ? GROUP BY 1, 2""", [keep_from]).df()
    s = s.merge(deals, on=["symbol", "date"], how="left")
    awake = s["signal_type"].str.startswith("AWAKE")
    cnt = s[awake].groupby(["sector", "date"]).size().rename("n_awake")
    s = s.merge(cnt, left_on=["sector", "date"], right_index=True, how="left")
    s["cluster"] = (s["n_awake"].fillna(0) >= int(config.get("radar.cluster_min", 3))) & (s["sector"] != "Unmapped")
    s["score"] = _score(s)
    cols = ["symbol", "date", "signal_type", "dormant_days", "rvol", "turnover_x", "deliv_x", "ticket_x",
            "range_x", "ret_1", "deliv_pct", "money_type", "direction", "oi_signal", "deal_flag", "cluster", "score"]
    con.execute("DELETE FROM interest_signals WHERE date >= ?", [keep_from])
    db.replace_rows(con, "interest_signals", s[cols], ["symbol", "date"])
    return len(s)
