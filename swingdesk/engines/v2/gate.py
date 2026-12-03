"""V2 market gate (Part 4.1): M1 mentor state and risk dial, M2 list health, M4 geo-stress modifier.

Final state = the more cautious of the mentor state and the V1 regime (GREEN; YELLOW/ORANGE -> AMBER; RED),
then geo-stress may move it one step down. Geo-stress only ever makes the app more cautious.
"""
from __future__ import annotations

import json
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from ...core import config, db

ORDER = {"GREEN": 0, "AMBER": 1, "RED": 2}
V1_MAP = {"GREEN": "GREEN", "YELLOW": "AMBER", "ORANGE": "AMBER", "RED": "RED"}


def _g(key, default=None):
    return config.get_v2(f"gate.{key}", default)


def _z_scaled(x: pd.Series, window: int = 250, positive_only: bool = False, absolute: bool = False) -> pd.Series:
    """z-score vs the trailing window, capped at 3, scaled to 0..100."""
    v = x.abs() if absolute else x
    mu = v.rolling(window, min_periods=60).mean().shift(1)
    sd = v.rolling(window, min_periods=60).std().shift(1)
    z = (v - mu) / sd.replace(0, np.nan)
    if positive_only:
        z = z.clip(lower=0)
    else:
        z = z.abs() if not absolute else z.clip(lower=0)
    return (z.clip(upper=3) / 3 * 100)


def _pctile(x: pd.Series, window: int = 250) -> pd.Series:
    return x.rolling(window, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean() * 100 if len(a) > 1 else np.nan, raw=True)


def geo_stress(con: duckdb.DuckDBPyConnection, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """M4 geo-stress 0..100 per date with an explainable components_json."""
    w = config.get_v2("geo.weights")
    cues = con.execute("SELECT date, name, close FROM global_cues").df()
    piv = cues.pivot_table(index="date", columns="name", values="close") if not cues.empty else pd.DataFrame()
    allidx = dates.union(piv.index) if not piv.empty else dates
    piv = piv.reindex(allidx).sort_index().ffill() if not piv.empty else pd.DataFrame(index=allidx)
    comp = pd.DataFrame(index=allidx)
    vix = con.execute("SELECT date, close FROM index_prices WHERE index_name = 'INDIA VIX' ORDER BY date").df()
    if not vix.empty:
        comp["vix"] = _pctile(vix.set_index("date")["close"]).reindex(allidx).ffill()
    if "Brent" in piv:
        comp["brent"] = _z_scaled(piv["Brent"].pct_change(5) * 100, absolute=True)
    if "Gold" in piv:
        comp["gold"] = _z_scaled(piv["Gold"].pct_change(5) * 100, positive_only=True)
    if "USDINR" in piv:
        comp["usdinr"] = _z_scaled(piv["USDINR"].pct_change(5) * 100, positive_only=True)
    if "US 10Y" in piv:
        comp["us10y"] = _z_scaled(piv["US 10Y"].diff(5) * 100, absolute=True)
    fl = con.execute("SELECT date, fii_net FROM fii_dii ORDER BY date").df()
    if len(fl) >= 20:
        sell = (-fl.set_index("date")["fii_net"].rolling(5, min_periods=1).sum()).clip(lower=0)
        comp["fii"] = _pctile(sell).reindex(allidx).ffill()
    idx = con.execute("SELECT date, close FROM index_prices WHERE index_name = ? ORDER BY date", [_g("index_names")[0]]).df()
    if not idx.empty:
        s = idx.set_index("date")["close"]
        comp["drawdown"] = ((1 - s / s.rolling(20, min_periods=1).max()) * 100 / 10 * 100).clip(0, 100).reindex(allidx).ffill()
    comp = comp.reindex(dates)
    rows = []
    for d, r in comp.iterrows():
        have = {k: float(r[k]) for k in w if k in r and pd.notna(r[k])}
        if not have:
            rows.append({"date": d, "score": np.nan, "state": "UNKNOWN", "components_json": "{}"})
            continue
        tw = sum(w[k] for k in have)
        score = sum(w[k] * v for k, v in have.items()) / tw
        state = "EXTREME" if score >= config.get_v2("geo.block_at") else "HIGH" if score >= config.get_v2("geo.downgrade_at") \
            else "ELEVATED" if score >= 50 else "CALM"
        rows.append({"date": d, "score": round(score, 1), "state": state,
                     "components_json": json.dumps({k: round(v, 1) for k, v in have.items()})})
    return pd.DataFrame(rows)


def compute(con: duckdb.DuckDBPyConnection) -> int:
    """Rebuild market_gate and geo_stress for the whole history (a few seconds)."""
    reg = con.execute("SELECT date, state, risk_mult FROM regime ORDER BY date").df()
    if reg.empty:
        return 0
    dates = pd.DatetimeIndex(reg["date"])
    idx = None
    for name in _g("index_names"):
        idx = con.execute("SELECT date, close, low FROM index_prices WHERE index_name = ? ORDER BY date", [name]).df()
        if not idx.empty:
            break
    i = idx.set_index("date").reindex(dates).ffill() if idx is not None and not idx.empty else pd.DataFrame(index=dates)
    ma = int(_g("ma_len", 20))
    llw = int(_g("ll_window", 10))
    below = (i["close"] < i["close"].rolling(ma, min_periods=ma // 2).mean()) if "close" in i else pd.Series(False, index=dates)
    low = i["low"] if "low" in i else i.get("close")
    lower_low = (low.rolling(llw).min() < low.shift(llw).rolling(llw).min()) if low is not None else pd.Series(False, index=dates)

    nw = int(_g("nh_window", 21))
    nh = con.execute(f"""
        WITH x AS (SELECT a.date, a.c, i.liquid,
                          max(a.h) OVER (PARTITION BY a.symbol ORDER BY a.date ROWS BETWEEN {nw} PRECEDING AND 1 PRECEDING) AS hh
                   FROM prices_adj a JOIN indicators i USING (symbol, date))
        SELECT date, count(*) FILTER (WHERE liquid AND c >= hh) AS n FROM x GROUP BY date ORDER BY date""").df()
    nhs = nh.set_index("date")["n"].reindex(dates).fillna(0)
    nh10 = nhs.rolling(10, min_periods=3).mean()
    td, tp = int(_g("nh_trend_days", 10)), float(_g("nh_trend_pct", 15)) / 100
    ratio = nh10 / nh10.shift(td).replace(0, np.nan)
    trend = pd.Series(np.select([ratio < 1 - tp, ratio > 1 + tp], ["FALLING", "RISING"], "FLAT"), index=dates)
    med60 = nhs.rolling(60, min_periods=20).median()

    mentor = pd.Series("AMBER", index=dates)
    mentor[below.fillna(False) & lower_low.fillna(False) & (trend == "FALLING")] = "RED"
    mentor[~below.fillna(True) & ~lower_low.fillna(True) & (nhs >= med60.fillna(np.inf))] = "GREEN"

    geo = geo_stress(con, dates).set_index("date")
    focus_pct = _focus_above20(con, dates[-1]) if len(dates) else None

    rm, tm = _g("risk_mult"), _g("target_mult")
    mx, mg = _g("max_new_entries"), _g("min_grade")
    down, block = config.get_v2("geo.downgrade_at"), config.get_v2("geo.block_at")
    rows = []
    reg = reg.set_index("date")
    for k, d in enumerate(dates):
        v1 = reg.at[d, "state"]
        v1m = V1_MAP.get(v1, "AMBER")
        ms = mentor.iat[k]
        final = ms if ORDER[ms] >= ORDER[v1m] else v1m
        reasons = []
        if bool(below.iat[k]):
            reasons.append(f"Index below its {ma}-day average")
        if bool(lower_low.iat[k]):
            reasons.append(f"Lower low in the last {llw} sessions")
        reasons.append(f"1-month highs {trend.iat[k].lower()} ({int(nhs.iat[k])} today, 10-day avg {nh10.iat[k]:.0f})"
                       if pd.notna(nh10.iat[k]) else f"1-month highs: {int(nhs.iat[k])} today")
        if ORDER[v1m] > ORDER[ms]:
            reasons.append(f"V1 regime is {v1} (more cautious than the mentor view)")
        gs = geo["score"].get(d, np.nan) if not geo.empty else np.nan
        blocked = False
        if pd.notna(gs) and gs >= down:
            final = {"GREEN": "AMBER", "AMBER": "RED", "RED": "RED"}[final]
            reasons.append(f"Geo-stress {gs:.0f} ≥ {down}: state moved one step down")
        if pd.notna(gs) and gs >= block:
            blocked = True
            reasons.append(f"Geo-stress {gs:.0f} ≥ {block}: only grade A, max 1 new entry")
        alerts = []
        if k >= 5 and pd.notna(nh10.iat[k]) and pd.notna(nh10.iat[k - 5]) and nh10.iat[k - 5] > 0 \
                and nh10.iat[k] <= nh10.iat[k - 5] * 0.7:
            alerts.append("1-month-high count fell 30% in 5 sessions")
        fp = focus_pct if k == len(dates) - 1 else None
        if fp is not None and fp < 40:
            alerts.append(f"Only {fp:.0f}% of focus-list stocks are above their 20-day average")
        rows.append({
            "date": d, "v1_state": v1, "v1_risk_mult": float(reg.at[d, "risk_mult"]), "mentor_state": ms,
            "idx_below_ma20": bool(below.iat[k]), "lower_low_flag": bool(lower_low.iat[k]), "nh_1m_count": int(nhs.iat[k]),
            "nh_1m_sma10": float(nh10.iat[k]) if pd.notna(nh10.iat[k]) else None, "nh_trend": trend.iat[k],
            "pct_focus_above20": fp, "geo_score": float(gs) if pd.notna(gs) else None, "final_state": final,
            "risk_mult": min(float(rm[final]), float(reg.at[d, "risk_mult"])),  # take the more cautious, never multiply
            "target_mult": float(tm[final]), "max_new_entries": 1 if blocked else int(mx[final]),
            "min_grade": "A" if blocked else mg[final], "reasons_json": json.dumps({"reasons": reasons, "alerts": alerts}),
            "updated_at": datetime.now()})
    out = pd.DataFrame(rows)
    con.execute("DELETE FROM market_gate")
    db.replace_rows(con, "market_gate", out, ["date"])
    if not geo.empty:
        g = geo.reset_index().assign(updated_at=datetime.now())
        con.execute("DELETE FROM geo_stress")
        db.replace_rows(con, "geo_stress", g, ["date"])
    return len(out)


def _focus_above20(con: duckdb.DuckDBPyConnection, d) -> float | None:
    syms = db.user_query("SELECT symbol FROM focus_list WHERE status IN ('active', 'stopped_out', 'resetup')")["symbol"].tolist()
    if not syms:
        return None
    r = con.execute("""SELECT avg(CASE WHEN c > ema20 THEN 1.0 ELSE 0.0 END) * 100 FROM indicators
                       WHERE date = ? AND list_contains(?, symbol)""", [d, syms]).fetchall()[0][0]
    return float(r) if r is not None else None


def latest(con: duckdb.DuckDBPyConnection, d=None) -> dict | None:
    df = con.execute("SELECT * FROM market_gate WHERE date = coalesce(?, (SELECT max(date) FROM market_gate))", [d]).df()
    if df.empty:
        return None
    r = df.iloc[0].to_dict()
    r.update(json.loads(r.get("reasons_json") or "{}"))
    return r
