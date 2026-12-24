"""Shared feature panel for the screeners.

`load_panel` reads prices + indicators + RS + universe for a date window and adds the rolling
features every screener needs (all computed per symbol from past rows only - no look-ahead).
Each screener is a function `run(P, dates) -> DataFrame` with columns
    symbol, date, setup, pivot, stop, pq (pattern quality 0-1), vq (volume quality 0-1), details (dict)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import duckdb
import numpy as np
import pandas as pd

from ...core import config

LONG, SHORT = "long", "short"


@dataclass(frozen=True)
class Screen:
    id: str
    name: str
    tab: str
    side: str
    kind: str          # breakout | pullback | trend | watch | short | meanrev
    run: Callable[[pd.DataFrame, list], pd.DataFrame]
    purpose: str = ""


def S(key: str):
    return config.get(f"screens.{key}")


def load_panel(con: duckdb.DuckDBPyConnection, start_date, end_date, lookback: int = 140) -> pd.DataFrame:
    """Rows from `lookback` trading days before start_date up to end_date, with features."""
    cal = [r[0] for r in con.execute("SELECT DISTINCT date FROM indicators WHERE date <= ? ORDER BY date",
                                     [end_date]).fetchall()]
    if not cal:
        return pd.DataFrame()
    pos = max(0, int(np.searchsorted(np.array(cal, dtype="datetime64[ns]"), np.datetime64(pd.Timestamp(start_date))) - lookback))
    lo = cal[pos]
    liq = config.get("liquidity")
    P = con.execute("""
        SELECT a.symbol, a.date, a.o, a.h, a.l, a.c, a.v, a.turnover, a.deliv_pct, a.prev_c,
               i.* EXCLUDE (symbol, date, c),
               r.rs_rating, r.rs_chg_21, r.rs_line_high_flag,
               coalesce(u.sector, 'Unmapped') sector, coalesce(u.cap_bucket, 'micro') cap_bucket,
               coalesce(u.is_fno, FALSE) is_fno, coalesce(u.is_surveillance, FALSE) is_surveillance,
               u.listing_date, u.name
        FROM prices_adj a JOIN indicators i USING (symbol, date)
        LEFT JOIN rs_daily r USING (symbol, date) LEFT JOIN universe u USING (symbol)
        WHERE a.date BETWEEN ? AND ?
          AND a.symbol IN (SELECT symbol FROM indicators WHERE date BETWEEN ? AND ?
                           GROUP BY symbol HAVING max(c) >= ? AND (max(turnover_sma20) >= ? OR max(vol_sma50) >= ?))
        ORDER BY a.symbol, a.date""",
                    [lo, end_date, lo, end_date, liq["min_price"] * 0.8, liq["min_turnover_20d_cr"] * 0.3e7,
                     liq["min_avg_volume_50d"] * 0.5]).df()
    if P.empty:
        return P
    sq = con.execute("""SELECT s.date, s.quadrant, s.sector, s.interest_score FROM sector_daily s
                        WHERE s.date BETWEEN ? AND ?""", [lo, end_date]).df()
    P = P.merge(sq, on=["sector", "date"], how="left")
    rg = con.execute("SELECT date, state AS regime, score AS regime_score FROM regime WHERE date BETWEEN ? AND ?",
                     [lo, end_date]).df()
    P = P.merge(rg, on="date", how="left")
    return add_features(P.sort_values(["symbol", "date"]).reset_index(drop=True))


def add_features(P: pd.DataFrame) -> pd.DataFrame:
    sym = P["symbol"]
    g = P.groupby(sym, sort=False)

    def roll(col: str, n: int, how: str, minp: int | None = None) -> pd.Series:
        return getattr(g[col].rolling(n, min_periods=minp or n), how)().reset_index(level=0, drop=True)

    def shift(s: pd.Series, n: int) -> pd.Series:
        return s.groupby(sym, sort=False).shift(n)

    rng = (P["h"] - P["l"]).replace(0, np.nan)
    P["cpos"] = ((P["c"] - P["l"]) / rng).fillna(0.5)
    P["up_day"] = (P["c"] > P["prev_c"]) & (P["c"] > P["o"])
    P["hh21_prev"] = shift(roll("h", 21, "max"), 1)
    # base pivot: highest high 15..65 bars ago, with nothing higher in the last 14 bars
    piv = shift(roll("h", 51, "max", 30), 15)
    recent = shift(roll("h", 14, "max"), 1)
    P["base_pivot"] = piv.where(recent <= piv)
    P["base_low"] = shift(roll("l", 50, "min", 15), 1)
    P["ll20_prev"] = shift(roll("l", 20, "min"), 1)
    P["vol_sma30"] = roll("v", 30, "mean")
    dv = P["v"].where(P["c"] < P["prev_c"], 0.0)
    P["_dv"] = dv
    g = P.groupby(sym, sort=False)
    P["maxdownvol10"] = shift(roll("_dv", int(S("s6_lookback_down_vol")), "max"), 1)
    P["big5_day"] = (P["c"] / P["o"] >= 1.05).astype(float)
    P["vol1m_day"] = (P["v"] >= 1_000_000).astype(float)
    P["big_vol_day"] = ((P["rvol"] >= S("s3_min_rvol")) & (P["turnover"] >= S("s3_min_turnover_cr") * 1e7)).astype(float)
    P["big5_on_vol"] = P["big5_day"] * P["big_vol_day"]
    P["_hh126"] = roll("h", 126, "max", 20)
    P["hh126_flag"] = (P["h"] >= P["_hh126"]).astype(float)
    P["ema20_above"] = (P["c"] > P["ema20"]).astype(float)
    P["_lockday"] = (P["h"] == P["l"]).astype(float)
    g = P.groupby(sym, sort=False)
    for col, n in (("big5_day", 50), ("vol1m_day", 50), ("big_vol_day", 50), ("big5_on_vol", 50),
                   ("hh126_flag", 126), ("ema20_above", 15)):
        P[f"{col}_n{n}"] = roll(col, n, "sum", 1)
    for col, n in (("big5_day", 21), ("vol1m_day", 21), ("big_vol_day", 21), ("big5_on_vol", 21)):
        P[f"{col}_n{n}"] = roll(col, n, "sum", 1)
    P["sma200_lag69"] = shift(P["sma200"], 69)
    P["sma10"], P["sma20"] = roll("c", 10, "mean"), roll("c", 20, "mean")  # V2 mentor scans
    P["sma10_lag5"], P["sma20_lag5"] = shift(P["sma10"], 5), shift(P["sma20"], 5)
    P["hh10"] = roll("h", 10, "max")
    P["ll10"] = roll("l", 10, "min")
    P["hh5"], P["ll5"] = roll("h", 5, "max"), roll("l", 5, "min")
    P["range5_prev"] = shift((P["hh5"] - P["ll5"]), 5)
    P["vol5"] = roll("v", 5, "mean")
    P["c_lag3"] = shift(P["c"], 3)
    P["ret_60"] = P["c"] / shift(P["c"], 60) - 1
    P["c_lag21"] = shift(P["c"], 21)
    # prior phase window for S2: bars T-81..T-22
    P["pw_max"] = shift(roll("h", 60, "max", 40), 22)
    P["pw_min"] = shift(roll("l", 60, "min", 40), 22)
    P["_below50"] = (P["c"] < P["sma50"]).astype(float)
    g = P.groupby(sym, sort=False)
    P["pw_below50"] = shift(roll("_below50", 60, "mean", 40), 22)
    P["lock20"] = roll("_lockday", 20, "sum", 1)
    P["brk_flag"] = ((P["c"] > P["base_pivot"]) & (P["rvol"] >= S("s7_min_rvol"))).astype(float)
    g = P.groupby(sym, sort=False)
    P["brk_recent"] = roll("brk_flag", int(S("fresh_breakout_days")), "max", 1) > 0
    P["sig21_up"] = P["sig21"] > shift(P["sig21"], 1)
    P["days_since_ema21"] = _days_since(P["l"] <= P["ema21"], sym)
    P["gap_pct"] = (P["o"] / P["prev_c"] - 1) * 100
    P["h_prev"] = shift(P["h"], 1)
    P["l_prev"] = shift(P["l"], 1)
    brk_piv = P["base_pivot"].where(P["brk_flag"] > 0)
    P["last_brk_pivot_prev"] = shift(brk_piv.groupby(sym, sort=False).ffill(limit=4), 1)
    # S14 breakout retest: pivot of the most recent volume breakout (kept for 16 bars), how long ago it was,
    # the highest high of the prior 15 bars, and yesterday's open/low for engulfing-candle checks
    P["retest_pivot"] = brk_piv.groupby(sym, sort=False).ffill(limit=16)
    P["bars_since_brk"] = _days_since(P["brk_flag"] > 0, sym)
    P["hh15_prev"] = shift(roll("h", 15, "max"), 1)
    P["minc5"] = roll("c", 5, "min")
    P["o_prev"] = shift(P["o"], 1)
    tr5 = roll("tr", 5, "mean")
    tr50 = roll("tr", 50, "mean", 20)
    P["atr5_ratio"] = tr5 / tr50.replace(0, np.nan)
    return P.drop(columns=[c for c in P.columns if c.startswith("_")])


def _days_since(flag: pd.Series, sym: pd.Series) -> pd.Series:
    idx = pd.Series(np.arange(len(flag)), index=flag.index, dtype=float)
    last = idx.where(flag.fillna(False)).groupby(sym, sort=False).ffill()
    return idx - last


def common_ok(D: pd.DataFrame) -> pd.Series:
    """Common filters (Improved mode): liquidity floor, surveillance."""
    ok = D["liquid"].fillna(False).astype(bool)
    if config.get("liquidity.exclude_surveillance", True):
        ok &= ~D["is_surveillance"].fillna(False).astype(bool)
    return ok


def not_extended(D: pd.DataFrame) -> pd.Series:
    return (D["sig50"].fillna(0) <= S("max_sig50_for_longs")) | D["brk_recent"].fillna(False)


def stage2(D: pd.DataFrame, min_rs: float | None = None) -> pd.Series:
    st = config.get("stage")
    lo = 1 + st["min_above_52w_low_pct"] / 100
    hi = 1 - st["max_below_52w_high_pct"] / 100
    m = (D["c"] > D["sma150"]) & (D["c"] > D["sma200"]) & (D["sma150"] > D["sma200"]) & (D["sma200"] > D["sma200_lag"]) \
        & (D["sma50"] > D["sma150"]) & (D["sma50"] > D["sma200"]) & (D["c"] > D["sma50"]) \
        & (D["c"] >= D["low_52w"] * lo) & (D["c"] >= D["high_52w"] * hi)
    if min_rs is not None:
        m &= D["rs_rating"].fillna(0) >= min_rs
    return m.fillna(False)


def emit(D: pd.DataFrame, mask: pd.Series, setup, pivot=None, stop=None, pq=0.5, vq=0.5,
         details: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    """Package hits in the standard shape."""
    m = mask.fillna(False).astype(bool)
    if not m.any():
        return pd.DataFrame(columns=["symbol", "date", "setup", "pivot", "stop", "pq", "vq", "details"])
    H = D.loc[m]

    def pick(v):
        if isinstance(v, pd.Series):
            return v.loc[m].to_numpy()
        return np.full(len(H), v, dtype=object if isinstance(v, str) or v is None else float)

    out = pd.DataFrame({"symbol": H["symbol"].to_numpy(), "date": H["date"].to_numpy(),
                        "setup": pick(setup), "pivot": pick(pivot), "stop": pick(stop),
                        "pq": np.clip(pick(pq).astype(float), 0, 1), "vq": np.clip(pick(vq).astype(float), 0, 1)})
    det = {k: (v.loc[m].to_numpy() if isinstance(v, pd.Series) else np.full(len(H), v)) for k, v in (details or {}).items()}
    out["details"] = [
        {k: (None if (isinstance(x[i], float) and np.isnan(x[i])) else (round(float(x[i]), 3) if isinstance(x[i], (float, np.floating)) else
                                                                      (x[i].item() if hasattr(x[i], "item") else x[i])))
         for k, x in det.items()} for i in range(len(H))]
    return out


def clip01(x: pd.Series | float) -> pd.Series | float:
    return np.clip(x, 0, 1)
