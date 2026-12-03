"""Market regime engine (Part 5.4): seven transparent components, score 0-100, state, risk multiplier."""
from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from ..core import config, db

log = logging.getLogger("swingdesk.regime")


def _bands(x: pd.Series, edges: list[tuple[float, float]], default: float = 0.0) -> pd.Series:
    """Map x to points: edges = [(lower_bound, points), ...] highest first."""
    out = pd.Series(default, index=x.index, dtype=float)
    done = pd.Series(False, index=x.index)
    for lo, pts in edges:
        hit = (x >= lo) & ~done
        out[hit] = pts
        done |= hit
    return out.where(x.notna(), np.nan)


def state_for(score: float) -> str:
    r = config.get("regime")
    if score >= r["green_min"]:
        return "GREEN"
    if score >= r["yellow_min"]:
        return "YELLOW"
    if score >= r["orange_min"]:
        return "ORANGE"
    return "RED"


def leader_events(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """S7-style breakouts per day and how many still closed above entry 5 sessions later."""
    rv = float(config.get("regime.breakout_rvol", 1.4))
    return con.execute(f"""
        WITH x AS (
            SELECT a.symbol, a.date, a.c, i.rvol, i.liquid,
                   max(a.h) OVER w1 AS piv, max(a.h) OVER w2 AS recent, lead(a.c, 5) OVER w0 AS c5
            FROM prices_adj a JOIN indicators i USING (symbol, date)
            WINDOW w0 AS (PARTITION BY a.symbol ORDER BY a.date),
                   w1 AS (PARTITION BY a.symbol ORDER BY a.date ROWS BETWEEN 65 PRECEDING AND 15 PRECEDING),
                   w2 AS (PARTITION BY a.symbol ORDER BY a.date ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING))
        SELECT date, count(*) AS n, sum(CAST(c5 > c AS INT)) AS held
        FROM x WHERE liquid AND c > piv AND recent <= piv AND rvol >= {rv} AND c5 IS NOT NULL
        GROUP BY date ORDER BY date""").df()


def follow_through(close: pd.Series, vol: pd.Series, min_gain: float) -> pd.Series:
    """Flag O'Neil-style follow-through days: day 4-7 of a rally attempt, +min_gain% on higher volume."""
    flags = np.zeros(len(close), dtype=bool)
    c, v = close.to_numpy(float), vol.to_numpy(float)
    low_idx, day = None, 0
    roll_low = pd.Series(c).rolling(25, min_periods=5).min().to_numpy()
    for t in range(1, len(c)):
        if np.isnan(c[t]):
            continue
        if c[t] <= roll_low[t]:          # new correction low resets the attempt
            low_idx, day = t, 0
            continue
        if low_idx is None:
            continue
        if c[t] < c[low_idx]:
            low_idx, day = t, 0
            continue
        day += 1
        gain = (c[t] / c[t - 1] - 1) * 100
        if 4 <= day <= 7 and gain >= min_gain and v[t] > v[t - 1]:
            flags[t] = True
            low_idx = None
    return pd.Series(flags, index=close.index)


def compute(con: duckdb.DuckDBPyConnection) -> int:
    rc = config.get("regime")
    bench = config.get("benchmark", "NIFTY 500")
    br = con.execute("SELECT * FROM market_breadth ORDER BY date").df()
    if br.empty:
        return 0
    idx = con.execute("SELECT date, close, volume FROM index_prices WHERE index_name = ? ORDER BY date", [bench]).df()
    vix = con.execute("SELECT date, close AS vix FROM index_prices WHERE index_name = 'INDIA VIX' ORDER BY date").df()
    flows = con.execute("SELECT date, fii_net, dii_net FROM fii_dii ORDER BY date").df()
    part = con.execute("""SELECT date, fut_idx_long / nullif(fut_idx_long + fut_idx_short, 0) AS fii_long_share
                          FROM participant_oi WHERE participant = 'FII' ORDER BY date""").df()
    d = br.set_index("date")
    notes: dict = {}
    if idx.empty:  # no index history yet: equal-weight proxy from breadth so the engine still runs
        notes["trend"] = "benchmark missing: using liquid-universe proxy"
        proxy = con.execute("SELECT date, avg(ret_1) r FROM indicators WHERE liquid GROUP BY 1 ORDER BY 1").df().set_index("date")["r"]
        idx = pd.DataFrame({"date": proxy.index, "close": (1 + proxy.fillna(0)).cumprod().to_numpy() * 100, "volume": 0.0})
    i = idx.set_index("date").reindex(d.index).ffill()
    close = i["close"]
    vol = i["volume"].fillna(0)
    if (vol > 0).mean() < 0.8:  # yfinance index volume is often missing -> use universe volume
        vol = d["total_vol"].fillna(0)
    sma50, sma200 = close.rolling(50, min_periods=30).mean(), close.rolling(200, min_periods=120).mean()

    c_trend = (close > sma50) * 6 + (close > sma200) * 6 + (sma50 > sma200) * 4 + (sma50 > sma50.shift(10)) * 4

    c_breadth = (_bands(d["pct_above50"], [(60, 10), (50, 7), (40, 4), (30, 2)]).fillna(0)
                 + _bands(d["pct_above200"], [(55, 8), (45, 5), (35, 3)]).fillna(0)
                 + (d["ad_line"] > d["ad_line"].rolling(20, min_periods=5).mean()) * 7)

    net_hi = (d["new_highs"] - d["new_lows"]).rolling(5, min_periods=1).mean()
    up4, dn4 = d["up4"].rolling(10, min_periods=1).sum(), d["down4"].rolling(10, min_periods=1).sum()
    ratio = up4 / dn4.replace(0, np.nan)
    ratio = ratio.where(dn4 > 0, np.where(up4 > 0, 9.9, 1.0))
    c_lead = (_bands(net_hi, [(20.0001, 8), (0, 5), (-20, 2)]).fillna(0)
              + _bands(ratio, [(1.5, 7), (1.0, 4)]).fillna(0))

    ret = close.pct_change() * 100
    dist = ((ret <= -rc["distribution_drop_pct"]) & (vol > vol.shift(1))).astype(int)
    dist_n = dist.rolling(int(rc["distribution_window"]), min_periods=1).sum()
    c_dist = pd.Series(np.select([dist_n <= 2, dist_n <= 4, dist_n == 5], [10, 6, 3], 0), index=d.index)

    if not vix.empty:
        vx = vix.set_index("date")["vix"].reindex(d.index).ffill()
        c_vol = _bands(-vx, [(-15, 10), (-20, 7), (-25, 3)], 0).fillna(5)
        c_vol = (c_vol - ((vx / vx.shift(5) - 1) > 0.15) * 3).clip(lower=0)
    else:
        c_vol = pd.Series(5.0, index=d.index)
        notes["vol"] = "VIX missing: neutral 5"

    if not flows.empty:
        f = flows.set_index("date").reindex(d.index)
        has = f["fii_net"].notna().rolling(5, min_periods=1).sum() > 0
        net5 = (f["fii_net"].fillna(0) + f["dii_net"].fillna(0)).rolling(5, min_periods=1).sum()
        fii20 = f["fii_net"].fillna(0).rolling(20, min_periods=1).sum()
        c_flow = (net5 > 0) * 4 + (fii20 > 0) * 3
        if not part.empty:
            ls = part.set_index("date")["fii_long_share"].reindex(d.index).ffill()
            c_flow = c_flow + _bands(ls, [(0.5, 3), (0.3, 1)]).fillna(1.5)
        else:
            c_flow = c_flow + 1.5
        c_flow = c_flow.where(has, 5.0).astype(float)
    else:
        c_flow = pd.Series(5.0, index=d.index)
        notes["flow"] = "FII/DII missing: neutral 5"

    ev = leader_events(con).set_index("date").reindex(d.index).fillna(0)
    n_win = ev["n"].shift(10).rolling(11, min_periods=1).sum()
    h_win = ev["held"].shift(10).rolling(11, min_periods=1).sum()
    share = (h_win / n_win.replace(0, np.nan)) * 100
    c_leaders = _bands(share, [(60, 10), (45, 6), (30, 3)], 0).fillna(5)
    c_leaders = c_leaders.where(n_win >= int(rc["leader_min_samples"]), 5.0)

    out = pd.DataFrame({
        "date": d.index, "c_trend": c_trend.astype(float).to_numpy(), "c_breadth": c_breadth.astype(float).to_numpy(),
        "c_leadership": c_lead.astype(float).to_numpy(), "c_distribution": c_dist.astype(float).to_numpy(),
        "c_vol": c_vol.astype(float).to_numpy(), "c_flow": c_flow.astype(float).to_numpy(),
        "c_leaders": c_leaders.astype(float).to_numpy(), "dist_days": dist_n.astype(int).to_numpy(),
    })
    comp = ["c_trend", "c_breadth", "c_leadership", "c_distribution", "c_vol", "c_flow", "c_leaders"]
    out["score"] = out[comp].sum(axis=1).clip(0, 100)
    out["state"] = out["score"].map(state_for)
    below_both = ((close < sma50) & (close < sma200)).to_numpy()
    capped = below_both & out["state"].isin(["GREEN", "YELLOW"]).to_numpy()
    out.loc[capped, "state"] = "ORANGE"
    out["risk_mult"] = out["state"].str.lower().map(rc["risk_mult"]).astype(float)
    out["ftd_flag"] = follow_through(close, vol, float(rc["ftd_min_gain_pct"])).to_numpy()
    base_note = "; ".join(f"{k}: {v}" for k, v in notes.items())
    out["notes"] = np.where(capped, ("capped at ORANGE: index below 50 and 200 DMA; " + base_note).strip("; "), base_note)
    con.execute("DELETE FROM regime")
    db.replace_rows(con, "regime", out, ["date"])
    return len(out)
