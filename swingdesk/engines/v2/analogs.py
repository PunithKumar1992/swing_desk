"""V2 Y3 historical analog finder: for each current candidate, the k nearest past setups (z-scored feature distance)
with known outcomes. Disabled until at least analog.min_history setups with outcomes exist. numpy only."""
from __future__ import annotations

from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from ...core import config, db
from .. import backtest

FEATURES = ["tightness_score", "pullback_depth_pct", "dots_60", "fast_score", "rvol", "ext21", "atr5_atr20", "trend_r2", "range_pctile_120"]


def _features(con: duckdb.DuckDBPyConnection, where: str, params: list) -> pd.DataFrame:
    return con.execute(f"""
        SELECT s.symbol, s.date, s.tightness_score, q.pullback_depth_pct, q.dots_60, q.fast_score, i.rvol, i.ext21, c.atr5_atr20,
               q.trend_r2, c.range_pctile_120
        FROM setup_signals s JOIN stock_quality q USING (symbol, date) JOIN contraction_stats c USING (symbol, date)
        JOIN indicators i USING (symbol, date) WHERE s.setup_type = 'TIGHT' AND {where}""", params).df()


def history(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Past tight setups (tightness >= 60) with an order-plan + ladder outcome in R."""
    H = _features(con, "s.tightness_score >= 60 AND s.date < (SELECT max(date) - INTERVAL 30 DAY FROM setup_signals)", [])
    if H.empty:
        return H
    px = con.execute("""SELECT a.symbol, a.date, a.o, a.h, a.l, a.c, i.ema21, i.ema10, i.atr14 FROM prices_adj a JOIN indicators i USING (symbol, date)
                        WHERE list_contains(?, a.symbol) AND a.date >= ? ORDER BY a.symbol, a.date""",
                     [sorted(H["symbol"].unique()), H["date"].min()]).df()
    by = {s: g.reset_index(drop=True) for s, g in px.groupby("symbol", sort=False)}
    p = backtest.BTParams(entry="order_plan", exit_mode="ladder", max_open=10**6)
    out = []
    for r in H.itertuples():
        g = by.get(r.symbol)
        if g is None:
            out.append(np.nan)
            continue
        pos = np.searchsorted(g["date"].to_numpy(), np.datetime64(pd.Timestamp(r.date)))
        t = backtest._simulate(g, int(pos), None, None, p, 0.002, g["atr14"].iat[pos]) if pos < len(g) else None
        out.append(t["r_multiple"] if t else np.nan)  # not filled -> no outcome
    H["outcome_r"] = out
    return H.dropna(subset=["outcome_r"])


def compute(con: duckdb.DuckDBPyConnection) -> int:
    d = con.execute("SELECT max(date) FROM entry_cards").fetchall()[0][0]
    if d is None:
        return 0
    H = history(con)
    if len(H) < int(config.get_v2("analog.min_history", 200)):
        con.execute("DELETE FROM analogs WHERE date = ?", [d])
        return 0
    C = _features(con, "s.date = ? AND list_contains(?, s.symbol)",
                  [d, con.execute("SELECT list(symbol) FROM entry_cards WHERE date = ?", [d]).fetchall()[0][0] or []])
    if C.empty:
        return 0
    mu, sd = H[FEATURES].mean(), H[FEATURES].std().replace(0, 1)
    Hz = ((H[FEATURES] - mu) / sd).fillna(0).to_numpy()
    k = int(config.get_v2("analog.k", 10))
    excl = int(config.get_v2("analog.exclude_same_stock_days", 30))
    rows = []
    for r in C.itertuples():
        z = ((pd.Series({f: getattr(r, f) for f in FEATURES}) - mu) / sd).fillna(0).to_numpy()
        dist = np.sqrt(((Hz - z) ** 2).sum(1))
        same = (H["symbol"] == r.symbol) & ((pd.Timestamp(r.date) - H["date"]).dt.days.abs() <= excl)
        dist = np.where(same, np.inf, dist)
        for rank, j in enumerate(np.argsort(dist)[:k], 1):
            rows.append({"symbol": r.symbol, "date": pd.Timestamp(d), "rank": rank, "analog_symbol": H["symbol"].iat[j],
                         "analog_date": H["date"].iat[j], "distance": round(float(dist[j]), 3), "outcome_r": round(float(H["outcome_r"].iat[j]), 3),
                         "updated_at": datetime.now()})
    con.execute("DELETE FROM analogs WHERE date = ?", [d])
    if rows:
        db.replace_rows(con, "analogs", pd.DataFrame(rows), ["date", "symbol", "rank"])
    return len(rows)
