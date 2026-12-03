"""Market breadth (Part 5.3) and per-index breadth. Aggregations run in DuckDB over the whole
history every night (a few seconds), so the A/D line and thrust are always consistent."""
from __future__ import annotations

import duckdb
import numpy as np

from ..core import db


def compute(con: duckdb.DuckDBPyConnection) -> int:
    df = con.execute("""
        SELECT i.date, count(*) n_liquid,
            count(*) FILTER (WHERE a.c > a.prev_c) adv, count(*) FILTER (WHERE a.c < a.prev_c) dec,
            count(*) FILTER (WHERE a.c = a.prev_c) unch,
            count(*) FILTER (WHERE i.c > i.ema10) n_above_ema10, count(*) FILTER (WHERE i.c > i.ema20) n_above_ema20,
            count(*) FILTER (WHERE i.c > i.ema50) n_above_ema50, count(*) FILTER (WHERE i.c > i.ema100) n_above_ema100,
            count(*) FILTER (WHERE i.c >= i.high_52w * 0.9999 AND i.n_hist >= 252) new_highs,
            count(*) FILTER (WHERE a.l <= i.low_52w * 1.0001 AND i.n_hist >= 252) new_lows,
            count(*) FILTER (WHERE i.ret_1 >= 0.04 AND a.v > lag_v) up4,
            count(*) FILTER (WHERE i.ret_1 <= -0.04 AND a.v > lag_v) down4,
            count(*) FILTER (WHERE i.ret_63 >= 0.25) up25q, count(*) FILTER (WHERE i.ret_63 <= -0.25) down25q,
            sum(a.v) FILTER (WHERE a.c > a.prev_c) up_vol, sum(a.v) FILTER (WHERE a.c < a.prev_c) down_vol,
            sum(a.v) total_vol,
            avg(CAST(i.stage = 2 AS INT)) * 100 stage2_pct,
            avg(CASE WHEN i.sma50 IS NOT NULL THEN CAST(i.c > i.sma50 AS INT) END) * 100 pct_above50,
            avg(CASE WHEN i.sma200 IS NOT NULL THEN CAST(i.c > i.sma200 AS INT) END) * 100 pct_above200,
            avg(CASE WHEN i.ema20 IS NOT NULL THEN CAST(i.c > i.ema20 AS INT) END) * 100 pct_above20,
            avg(i.ret_21) FILTER (WHERE u.cap_bucket = 'large') ret21_large,
            avg(i.ret_21) FILTER (WHERE u.cap_bucket IN ('small', 'micro')) ret21_small
        FROM indicators i
        JOIN (SELECT *, lag(v) OVER (PARTITION BY symbol ORDER BY date) lag_v FROM prices_adj) a USING (symbol, date)
        LEFT JOIN universe u USING (symbol)
        WHERE i.liquid GROUP BY i.date ORDER BY i.date""").df()
    if df.empty:
        return 0
    n = df["n_liquid"].replace(0, np.nan)
    for k in (10, 20, 50, 100):
        df[f"pct_above_ema{k}"] = df[f"n_above_ema{k}"] / n * 100
    df["adv_ratio"] = df["adv"] / (df["adv"] + df["dec"]).replace(0, np.nan)
    df["ad_line"] = (df["adv"] - df["dec"]).cumsum()
    ema = df["adv_ratio"].ewm(span=10, adjust=False).mean()
    low = ema.rolling(10, min_periods=1).min()
    df["thrust_flag"] = (ema > 0.615) & (low < 0.40)
    df["cap_divergence"] = (df["ret21_large"] - df["ret21_small"]) * 100
    cols = [c for c in df.columns if c not in ("ret21_large", "ret21_small")]
    con.execute("DELETE FROM market_breadth")
    db.replace_rows(con, "market_breadth", df[cols], ["date"])
    _index_breadth(con)
    return len(df)


def _index_breadth(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("DELETE FROM index_breadth")
    con.execute("""
        INSERT INTO index_breadth BY NAME
        SELECT m.index_name, i.date, count(*) members,
               count(*) FILTER (WHERE a.c > a.prev_c) adv, count(*) FILTER (WHERE a.c < a.prev_c) dec,
               count(*) FILTER (WHERE a.c = a.prev_c) unch,
               avg(CAST(i.c > i.ema20 AS INT)) * 100 pct_above_ema20,
               avg(CAST(i.c > i.ema50 AS INT)) * 100 pct_above_ema50,
               avg(i.ret_1) * 100 AS ret_1d
        FROM index_members m JOIN indicators i USING (symbol) JOIN prices_adj a USING (symbol, date)
        WHERE i.date >= (SELECT max(date) - INTERVAL 400 DAY FROM indicators)
        GROUP BY 1, 2""")
    # official index close / return where we have the index series
    con.execute("""
        UPDATE index_breadth SET close = p.close, ret_1d = p.ret FROM (
            SELECT index_name, date, close, (close / lag(close) OVER (PARTITION BY index_name ORDER BY date) - 1) * 100 ret
            FROM index_prices) p
        WHERE index_breadth.index_name = p.index_name AND index_breadth.date = p.date AND p.ret IS NOT NULL""")

