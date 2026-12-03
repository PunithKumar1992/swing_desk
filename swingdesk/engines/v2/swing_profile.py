"""V2 Q4 swing profile: each stock's typical up-swing (median and 80th-percentile gain, days, pullback) from a zigzag
over its last 500 sessions. Sets the per-stock exit zone, capped at 50% (25% for large caps). Recomputed weekly."""
from __future__ import annotations

from datetime import date, datetime

import duckdb
import numpy as np
import pandas as pd

from ...core import config
from ..screeners.patterns import zigzag


def _profile(h: np.ndarray, l: np.ndarray, atr_pct: float) -> dict:
    thr = max(config.get_v2("swing.reversal_min_pct", 10) / 100, config.get_v2("swing.reversal_atr_mult", 3) * atr_pct / 100)
    piv = zigzag(h, l, thr)
    gains, days, pulls = [], [], []
    min_leg = config.get_v2("swing.min_leg_pct", 15)
    for a, b in zip(piv, piv[1:]):
        if a[2] == "L" and b[2] == "H":
            g = (b[1] / a[1] - 1) * 100
            if g >= min_leg:
                gains.append(g)
                days.append(b[0] - a[0])
        elif a[2] == "H" and b[2] == "L":
            pulls.append((a[1] - b[1]) / a[1] * 100)
    return {"n_swings": len(gains), "med_gain_pct": float(np.median(gains)) if gains else None,
            "p80_gain_pct": float(np.percentile(gains, 80)) if gains else None,
            "med_days": float(np.median(days)) if days else None, "med_pullback_pct": float(np.median(pulls)) if pulls else None}


def compute(con: duckdb.DuckDBPyConnection, force: bool = False) -> int:
    last = con.execute('SELECT max("asof") FROM swing_profile').fetchall()[0][0]
    if not force and last is not None and (date.today() - last).days < 7:
        return 0
    n = int(config.get_v2("swing.lookback_sessions", 500))
    asof = con.execute("SELECT max(date) FROM prices_adj").fetchall()[0][0]
    df = con.execute(f"""
        SELECT a.symbol, a.h, a.l, i.atr_pct, coalesce(u.cap_bucket, 'micro') cap FROM (
            SELECT *, row_number() OVER (PARTITION BY symbol ORDER BY date DESC) rk FROM prices_adj) a
        JOIN indicators i USING (symbol, date) LEFT JOIN universe u USING (symbol)
        WHERE a.rk <= {n} AND a.symbol IN (SELECT symbol FROM indicators WHERE date = ? AND c >= ?)
        ORDER BY a.symbol, a.date""", [asof, config.get_v2("mentor.min_price", 30) * 0.8]).df()
    rows = []
    for sym, g in df.groupby("symbol", sort=False):
        if len(g) < 120:
            continue
        p = _profile(g["h"].to_numpy(float), g["l"].to_numpy(float), float(g["atr_pct"].dropna().median() or 3))
        p.update(symbol=sym, cap=g["cap"].iat[-1])
        rows.append(p)
    P = pd.DataFrame(rows)
    if P.empty:
        return 0
    ok = P["n_swings"] >= int(config.get_v2("swing.min_swings", 4))
    bucket = P[ok].groupby("cap")[["med_gain_pct", "p80_gain_pct", "med_days", "med_pullback_pct"]].median()
    P["source"] = np.where(ok, "own", "bucket_default")
    for col in ("med_gain_pct", "p80_gain_pct", "med_days", "med_pullback_pct"):
        P.loc[~ok, col] = P.loc[~ok, "cap"].map(bucket[col]) if not bucket.empty else np.nan
    capg = np.where(P["cap"] == "large", config.get_v2("manage.cap_gain_large_pct", 25), config.get_v2("manage.cap_gain_pct", 50))
    lo_def, hi_def = config.get_v2("manage.exit_zone_default", [40, 50])
    P["exit_lo_pct"] = np.minimum(P["med_gain_pct"].fillna(lo_def), capg)
    P["exit_hi_pct"] = np.minimum(np.maximum(P["p80_gain_pct"].fillna(hi_def), P["exit_lo_pct"]), capg)
    P["asof"] = asof
    P["updated_at"] = datetime.now()
    con.execute("DELETE FROM swing_profile")
    cols = ["symbol", "asof", "n_swings", "med_gain_pct", "p80_gain_pct", "med_days", "med_pullback_pct", "exit_lo_pct",
            "exit_hi_pct", "source", "updated_at"]
    con.register("_sp", P[cols])
    con.execute("INSERT INTO swing_profile BY NAME SELECT * FROM _sp")
    con.unregister("_sp")
    return len(P)
