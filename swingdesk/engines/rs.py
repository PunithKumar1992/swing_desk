"""RS rating (Part 5.2): weighted multi-horizon return, percentile-ranked 1-99 among liquid stocks."""
from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from ..core import config

log = logging.getLogger("swingdesk.rs")

HORIZONS = {"r63": "ret_63", "r126": "ret_126", "r189": "ret_189", "r252": "ret_252"}


def rs_score(df: pd.DataFrame) -> pd.Series:
    """2*r63 + r126 + r189 + r252, rescaled over the horizons a young stock actually has."""
    w = config.get("rs.weights")
    total = sum(w.values())
    num = pd.Series(0.0, index=df.index)
    den = pd.Series(0.0, index=df.index)
    for k, col in HORIZONS.items():
        has = df[col].notna()
        num = num + df[col].fillna(0) * w[k]
        den = den + has * w[k]
    score = num / den.replace(0, np.nan) * total
    ok = (df["n_hist"] >= int(config.get("rs.min_days", 126))) & df["ret_126"].notna()
    return score.where(ok)


def _rate(scores: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Percentile of each score within the reference distribution, scaled 1..99."""
    ref = np.sort(ref[~np.isnan(ref)])
    out = np.full(scores.shape, np.nan)
    if ref.size < 5:
        return out
    m = ~np.isnan(scores)
    lo = np.searchsorted(ref, scores[m], side="left")
    hi = np.searchsorted(ref, scores[m], side="right")
    pct = (lo + hi) / 2 / ref.size
    out[m] = np.clip(np.round(1 + pct * 98), 1, 99)
    return out


def _rate_grouped(keys: pd.Series, scores: np.ndarray, liquid: np.ndarray) -> np.ndarray:
    """Rate scores within each key group against that group's liquid scores (numpy, no row loops)."""
    codes, _ = pd.factorize(keys, sort=False)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    out = np.full(scores.shape, np.nan)
    for seg in np.split(order, bounds):
        s = scores[seg]
        out[seg] = _rate(s, s[liquid[seg]])
    return out


def ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Add rs_rating (vs all liquid stocks that day) and rs_rating_cap (vs the same cap bucket)."""
    df = df.copy()
    sc = df["rs_score"].to_numpy(float)
    liq = df["liquid"].fillna(False).to_numpy(bool)
    df["rs_rating"] = _rate_grouped(df["date"], sc, liq)
    df["rs_rating_cap"] = _rate_grouped(df["date"].astype(str) + "|" + df["cap_bucket"].astype(str), sc, liq)
    return df


def compute(con: duckdb.DuckDBPyConnection, full: bool = False, from_date=None) -> int:
    """Incremental by default; from_date recomputes every date on/after it (after adjustments)."""
    if from_date is not None:
        last = con.execute("SELECT max(date) FROM rs_daily WHERE date < ?", [from_date]).fetchall()[0][0]
    else:
        last = None if full else con.execute("SELECT max(date) FROM rs_daily").fetchall()[0][0]
    maxd = con.execute("SELECT max(date) FROM indicators").fetchall()[0][0]
    if maxd is None or (last is not None and last >= maxd):
        return 0
    bench = config.get("benchmark", "NIFTY 500")
    since = "TRUE" if last is None else f"i.date >= DATE '{last}' - INTERVAL 420 DAY"
    df = con.execute(f"""
        SELECT i.symbol, i.date, i.c, i.high_52w, i.ret_63, i.ret_126, i.ret_189, i.ret_252, i.n_hist, i.liquid,
               coalesce(u.cap_bucket, 'micro') AS cap_bucket, b.close AS bench
        FROM indicators i LEFT JOIN universe u USING (symbol)
        ASOF LEFT JOIN (SELECT date, close FROM index_prices WHERE index_name = ?) b ON i.date >= b.date
        WHERE {since} ORDER BY i.symbol, i.date""", [bench]).df()
    if df.empty:
        return 0
    df["rs_score"] = rs_score(df)
    df = ratings(df)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = df.groupby("symbol", sort=False)
    df["rs_chg_21"] = df["rs_rating"] - g["rs_rating"].shift(21)
    df["rs_line"] = df["c"] / df["bench"] if df["bench"].notna().any() else np.nan
    rl_hi = g["rs_line"].rolling(252, min_periods=50).max().reset_index(level=0, drop=True)
    df["rs_line_high_flag"] = (df["rs_line"] >= rl_hi * 0.9999).fillna(False)
    df["rs_leads_price_flag"] = df["rs_line_high_flag"] & (df["c"] < df["high_52w"] * 0.99)
    out = df[["symbol", "date", "rs_score", "rs_rating", "rs_rating_cap", "rs_chg_21", "rs_line",
              "rs_line_high_flag", "rs_leads_price_flag"]]
    if last is not None:
        out = out[out["date"] > pd.Timestamp(last)]
        con.execute("DELETE FROM rs_daily WHERE date > ?", [last])
    else:
        con.execute("DELETE FROM rs_daily")
    con.register("_rs", out)
    con.execute("INSERT INTO rs_daily BY NAME SELECT * FROM _rs")
    con.unregister("_rs")
    return len(out)

