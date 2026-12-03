"""Sector engine (Part 5.5): own equal-weight sector indices, RRG, A/D, turnover, Sector Interest Score."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from ..core import config, db


def compute(con: duckdb.DuckDBPyConnection) -> int:
    sc = config.get("sectors")
    clip = float(sc["ret_clip"])
    agg = con.execute(f"""
        SELECT u.sector, i.date, count(*) AS members,
               avg(greatest(least(i.ret_1, {clip}), -{clip})) AS r,
               count(*) FILTER (WHERE a.c > a.prev_c) adv, count(*) FILTER (WHERE a.c < a.prev_c) dec,
               avg(CASE WHEN i.sma50 IS NOT NULL THEN CAST(i.c > i.sma50 AS INT) END) * 100 pct_above50,
               sum(a.turnover) turnover, avg(a.deliv_pct) deliv,
               count(*) FILTER (WHERE i.c >= i.high_52w * 0.9999) - count(*) FILTER (WHERE a.l <= i.low_52w * 1.0001) net_highs
        FROM indicators i JOIN prices_adj a USING (symbol, date) JOIN universe u USING (symbol)
        WHERE i.liquid AND u.sector IS NOT NULL AND u.sector <> 'Unmapped'
        GROUP BY 1, 2 ORDER BY 1, 2""").df()
    if agg.empty:
        return 0
    bench = con.execute("SELECT date, close FROM index_prices WHERE index_name = ? ORDER BY date",
                        [config.get("benchmark", "NIFTY 500")]).df().set_index("date")["close"]
    if bench.empty:  # equal-weight market proxy
        m = con.execute("SELECT date, avg(ret_1) r FROM indicators WHERE liquid GROUP BY 1 ORDER BY 1").df().set_index("date")["r"]
        bench = (1 + m.fillna(0)).cumprod() * 100
    sig = con.execute("""SELECT coalesce(u.sector, 'Unmapped') sector, s.date,
                count(*) FILTER (WHERE s.signal_type LIKE 'AWAKE%') wake_count,
                sum(a.turnover) FILTER (WHERE s.money_type = 'BIG BUY') big_buy_turnover,
                sum(a.turnover) FILTER (WHERE s.money_type = 'BIG SELL') big_sell_turnover
            FROM interest_signals s JOIN prices_adj a USING (symbol, date) LEFT JOIN universe u USING (symbol)
            GROUP BY 1, 2""").df()

    frames = []
    min_n = int(sc["min_liquid_members"])
    for sector, g in agg.groupby("sector", sort=False):
        g = g.set_index("date").sort_index()
        r = g["r"].where(g["members"] >= min_n, 0.0).fillna(0.0)
        idx = (1 + r).cumprod() * 100
        out = pd.DataFrame(index=g.index)
        out["sector"] = sector
        out["members"] = g["members"]
        out["idx_value"] = idx
        out["ret_1d"] = r * 100
        for n, col in ((5, "ret_5d"), (21, "ret_21d"), (63, "ret_63d")):
            out[col] = (idx / idx.shift(n) - 1) * 100
        b = bench.reindex(g.index).ffill()
        rs = idx / b
        out["rs_ratio"] = 100 * rs / rs.rolling(int(sc["rrg_sma"]), min_periods=20).mean()
        out["rs_momentum"] = 100 * out["rs_ratio"] / out["rs_ratio"].shift(int(sc["rrg_momentum_lag"]))
        out["adv"], out["dec"] = g["adv"], g["dec"]
        out["adv_pct"] = g["adv"] / (g["adv"] + g["dec"]).replace(0, np.nan) * 100
        out["pct_above50"] = g["pct_above50"]
        out["turnover"] = g["turnover"]
        out["turnover_ratio"] = g["turnover"] / g["turnover"].rolling(20, min_periods=5).mean().shift(1)
        out["deliv_chg"] = g["deliv"] - g["deliv"].rolling(20, min_periods=5).mean().shift(1)
        out["net_highs"] = g["net_highs"]
        out = out[g["members"] >= min_n]
        frames.append(out.reset_index())
    df = pd.concat(frames, ignore_index=True)
    rr, rm = df["rs_ratio"], df["rs_momentum"]
    df["quadrant"] = np.select([(rr >= 100) & (rm >= 100), (rr >= 100) & (rm < 100), (rr < 100) & (rm < 100),
                                (rr < 100) & (rm >= 100)], ["Leading", "Weakening", "Lagging", "Improving"], None)
    df = df.merge(sig, on=["sector", "date"], how="left")
    df["wake_count"] = df["wake_count"].fillna(0).astype(int)
    for c in ("big_buy_turnover", "big_sell_turnover"):
        df[c] = df[c].fillna(0.0)

    w = sc["interest_weights"]
    pr = lambda col: df.groupby("date")[col].rank(pct=True).fillna(0.5)  # noqa: E731
    df["interest_score"] = (100 * (w["turnover_ratio"] * pr("turnover_ratio") + w["adv_pct"] * pr("adv_pct")
                                   + w["wake_count"] * pr("wake_count") + w["deliv_chg"] * pr("deliv_chg")
                                   + w["rs_momentum"] * pr("rs_momentum"))).round(1)
    # "at least 3 wake-ups, or 10% of the sector's liquid stocks" -> whichever bar is lower
    wake_need = np.minimum(sc["sudden_min_wakeups"], np.ceil(df["members"] * sc["sudden_min_wake_share"])).clip(lower=1)
    df["sudden_flag"] = ((df["turnover_ratio"] >= sc["sudden_turnover_ratio"]) & (df["adv_pct"] >= sc["sudden_adv_pct"])
                         & (df["wake_count"] >= wake_need)).fillna(False)
    con.execute("DELETE FROM sector_daily")
    db.replace_rows(con, "sector_daily", df, ["sector", "date"])
    return len(df)
