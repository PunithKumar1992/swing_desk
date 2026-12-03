"""Base indicators (Part 5.1), the extension engine (5.7) and stage classification (5.8).

Order inside a pipeline run:
    compute()            pandas, per symbol batch: MAs, ATR, volume stats, returns, raw extension, liquidity
    calibrate_extension() SQL percentiles per MA / cap bucket / side -> ext_thresholds
    apply_sigma()        SQL: sigma, composite stretch, up/down heat, heat label
    (rs.compute())       RS rating needs the liquidity flag and returns from compute()
    apply_stage()        SQL: Stage 1-4 using the S4 trend template (needs RS rating)
No look-ahead: every value on date T uses rows up to T only.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd

from ..core import config

log = logging.getLogger("swingdesk.indicators")

MAS = {"ema10": "ext10", "ema21": "ext21", "sma50": "ext50", "sma200": "ext200"}
SIG = {"ema10": "sig10", "ema21": "sig21", "sma50": "sig50", "sma200": "sig200"}
INDICATOR_COLS = [
    "symbol", "date", "c", "ema10", "ema20", "ema21", "ema50", "ema100", "sma50", "sma150", "sma200",
    "sma50_lag10", "sma200_lag", "atr14", "atr_pct", "tr", "vol_sma10", "vol_sma20", "vol_sma50", "rvol",
    "turnover_sma20", "turnover_sma10", "ticket", "ticket_ratio", "deliv_sma20", "deliv_ratio",
    "delivqty_sma20", "high_52w", "low_52w", "ret_1", "ret_21", "ret_63", "ret_126", "ret_189", "ret_252",
    "ext10", "ext21", "ext50", "ext200", "n_hist", "liquid",
]


def _roll(g, col: str, n: int, how: str, minp: int | None = None) -> pd.Series:
    r = g[col].rolling(n, min_periods=minp or n)
    return getattr(r, how)().reset_index(level=0, drop=True)


def frame_indicators(p: pd.DataFrame, di: pd.Series | None = None) -> pd.DataFrame:
    """Compute indicator columns for a long price frame sorted by symbol, date.

    p needs: symbol, date, o, h, l, c, v, turnover, trades, deliv_pct, deliv_qty, prev_c.
    di (optional) is the global trading-day index of each row, used for the days-traded test.
    """
    liq = config.get("liquidity")
    p = p.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = p.groupby("symbol", sort=False)
    out = p[["symbol", "date", "c"]].copy()
    for n in (10, 20, 21, 50, 100):
        out[f"ema{n}"] = g["c"].transform(lambda x, n=n: x.ewm(span=n, adjust=False, min_periods=n).mean())
    for n in (50, 150, 200):
        out[f"sma{n}"] = _roll(g, "c", n, "mean")
    go = out.groupby(p["symbol"], sort=False)
    out["sma50_lag10"] = go["sma50"].shift(10)
    out["sma200_lag"] = go["sma200"].shift(int(config.get("stage.sma200_rising_days", 22)))

    prev_c = p["prev_c"].where(p["prev_c"].notna(), g["c"].shift(1))
    tr = pd.concat([p["h"] - p["l"], (p["h"] - prev_c).abs(), (p["l"] - prev_c).abs()], axis=1).max(axis=1)
    p = p.assign(_tr=tr)
    g = p.groupby("symbol", sort=False)
    out["tr"] = tr
    out["atr14"] = g["_tr"].transform(lambda x: x.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean())
    out["atr_pct"] = out["atr14"] / p["c"] * 100

    out["vol_sma10"] = _roll(g, "v", 10, "mean")
    out["vol_sma50"] = _roll(g, "v", 50, "mean")
    vol20 = _roll(g, "v", 20, "mean")
    out["vol_sma20"] = vol20.groupby(p["symbol"], sort=False).shift(1)        # excludes today
    out["rvol"] = p["v"] / out["vol_sma20"].replace(0, np.nan)
    out["turnover_sma20"] = _roll(g, "turnover", 20, "mean")
    out["turnover_sma10"] = _roll(g, "turnover", 10, "mean")
    p = p.assign(_ticket=p["turnover"] / p["trades"].replace(0, np.nan))
    g = p.groupby("symbol", sort=False)
    out["ticket"] = p["_ticket"]
    tk20 = _roll(g, "_ticket", 20, "mean", 10).groupby(p["symbol"], sort=False).shift(1)
    out["ticket_ratio"] = p["_ticket"] / tk20
    d20 = _roll(g, "deliv_pct", 20, "mean", 10).groupby(p["symbol"], sort=False).shift(1)
    out["deliv_sma20"] = d20
    out["deliv_ratio"] = p["deliv_pct"] / d20.replace(0, np.nan)
    out["delivqty_sma20"] = _roll(g, "deliv_qty", 20, "mean", 10).groupby(p["symbol"], sort=False).shift(1)
    out["high_52w"] = _roll(g, "h", 252, "max", 20)
    out["low_52w"] = _roll(g, "l", 252, "min", 20)
    for n in (1, 21, 63, 126, 189, 252):
        out[f"ret_{n}"] = p["c"] / g["c"].shift(n) - 1
    for ma, ext in MAS.items():
        out[ext] = (p["c"] - out[ma]) / out["atr14"].replace(0, np.nan)

    # liquidity floor (applied to screeners/ranking, never to storage)
    out["n_hist"] = g.cumcount() + 1
    ok = (p["c"] >= liq["min_price"]) & (out["turnover_sma20"] >= liq["min_turnover_20d_cr"] * 1e7)
    if liq.get("use_volume_floor"):
        ok &= out["vol_sma50"] >= liq["min_avg_volume_50d"]
    need = int(liq["min_trading_days_60"])
    if di is not None:
        di = pd.Series(np.asarray(di), index=p.index)
        span = di - di.groupby(p["symbol"], sort=False).shift(need - 1)
        ok &= span.fillna(10**9) <= 59
    else:
        ok &= out["n_hist"] >= need
    locked = (p["h"] == p["l"]).astype(float)
    circuit = locked.groupby(p["symbol"], sort=False).rolling(20, min_periods=1).sum().reset_index(level=0, drop=True)
    ok &= circuit <= liq["max_circuit_days_20"]
    ok &= out["n_hist"] >= int(liq["min_history_days"])
    out["liquid"] = ok.fillna(False).astype(bool)
    return out[INDICATOR_COLS]


def _calendar(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute("SELECT date, row_number() OVER (ORDER BY date) AS di FROM (SELECT DISTINCT date FROM prices_adj)").df()


def compute(con: duckdb.DuckDBPyConnection, full: bool = False, symbols: list[str] | None = None,
            batch: int = 400) -> int:
    """Compute indicators.

    Default: incremental, only dates after the last computed one (with a warm-up lookback).
    full=True: rebuild everything. symbols=[...]: rebuild the whole history of those symbols
    (used after a new split/bonus changes their adjusted prices).
    """
    maxd = con.execute("SELECT max(date) FROM prices_adj").fetchall()[0][0]
    if maxd is None:
        return 0
    cal = _calendar(con)
    last = None
    if symbols:
        con.execute("DELETE FROM indicators WHERE list_contains(?, symbol)", [symbols])
        cond = "TRUE"
        syms = sorted(symbols)
    else:
        last = None if full else con.execute("SELECT max(date) FROM indicators").fetchall()[0][0]
        if last is not None and last >= maxd:
            return 0
        if last is None:
            con.execute("DELETE FROM indicators")
            cond = "TRUE"
        else:
            con.execute("DELETE FROM indicators WHERE date > ?", [last])
            lookback = int(config.get("data.indicator_lookback_days", 420))
            start = cal.loc[cal["date"] <= pd.Timestamp(last), "date"].iloc[-lookback:].min()
            cond = f"date >= DATE '{pd.Timestamp(start).date()}'"
        syms = [r[0] for r in con.execute(f"SELECT DISTINCT symbol FROM prices_adj WHERE {cond} ORDER BY 1").fetchall()]
    con.register("_cal", cal)
    inactive = {r[0] for r in con.execute("SELECT symbol FROM universe WHERE NOT coalesce(is_active, TRUE)").fetchall()}
    total = 0
    try:
        for i in range(0, len(syms), batch):
            chunk = syms[i:i + batch]
            p = con.execute(f"""SELECT a.*, _cal.di FROM prices_adj a JOIN _cal USING (date)
                                WHERE {cond} AND list_contains(?, symbol) ORDER BY symbol, date""", [chunk]).df()
            if p.empty:
                continue
            ind = frame_indicators(p, p["di"])
            if inactive:
                ind.loc[ind["symbol"].isin(inactive), "liquid"] = False  # ETFs / non-equity listings
            if last is not None:
                ind = ind[ind["date"] > pd.Timestamp(last)]
            if ind.empty:
                continue
            con.register("_ind", ind)
            con.execute("INSERT INTO indicators BY NAME SELECT * FROM _ind")
            con.unregister("_ind")
            total += len(ind)
    finally:
        con.unregister("_cal")
    return total


def calibrate_extension(con: duckdb.DuckDBPyConnection) -> int:
    """Percentiles (68.3 / 95.4 / 99.7) of positive and negative extension per MA and cap bucket."""
    q1, q2, q3 = (x / 100 for x in config.get("extension.percentiles", [68.3, 95.4, 99.7]))
    min_n = int(config.get("extension.min_samples", 500))
    defaults = config.get("extension.defaults")
    years = int(config.get("data.history_years", 5))
    since = date.today() - timedelta(days=365 * years)
    rows = []
    for ma, ext in MAS.items():
        for side, expr, cond in (("up", ext, f"{ext} > 0"), ("down", f"-{ext}", f"{ext} < 0")):
            df = con.execute(f"""
                SELECT coalesce(u.cap_bucket, 'micro') AS cap_bucket,
                       quantile_cont({expr}, {q1}) s1, quantile_cont({expr}, {q2}) s2,
                       quantile_cont({expr}, {q3}) s3, count(*) n
                FROM indicators i LEFT JOIN universe u USING (symbol)
                WHERE {cond} AND i.date >= ? AND i.liquid GROUP BY 1""", [since]).df()
            for b in ("large", "mid", "small", "micro"):
                r = df[df["cap_bucket"] == b]
                if not r.empty and int(r["n"].iloc[0]) >= min_n and r["s1"].iloc[0] > 0:
                    s1, s2, s3, n = (float(r[k].iloc[0]) for k in ("s1", "s2", "s3", "n"))
                else:
                    s1, s2, s3 = defaults[ma]
                    n = int(r["n"].iloc[0]) if not r.empty else 0
                rows.append(dict(ma=ma, cap_bucket=b, side=side, s1=s1, s2=s2, s3=s3, n=int(n),
                                 calibrated_on=date.today()))
    con.execute("DELETE FROM ext_thresholds")
    con.register("_t", pd.DataFrame(rows))
    con.execute("INSERT INTO ext_thresholds BY NAME SELECT * FROM _t")
    con.unregister("_t")
    return len(rows)


def apply_sigma(con: duckdb.DuckDBPyConnection, since: date | None = None) -> None:
    """Sigma = extension / one-sigma threshold (side-aware), status points, heat and composite."""
    if con.execute("SELECT count(*) FROM ext_thresholds").fetchall()[0][0] == 0:
        calibrate_extension(con)
    w = config.get("extension.composite_weights")
    hot, warm, over = (int(config.get(f"extension.heat_{k}")) for k in ("hot", "warm", "overheated"))
    wsum = sum(w.values())
    joins, sigs = [], []
    for ma, ext in MAS.items():
        a = f"t_{ma}"
        joins.append(f"""LEFT JOIN (SELECT cap_bucket, max(s1) FILTER (WHERE side='up') up1,
                                max(s1) FILTER (WHERE side='down') dn1 FROM ext_thresholds WHERE ma='{ma}' GROUP BY 1) {a}
                         ON {a}.cap_bucket = coalesce(u.cap_bucket, 'micro')""")
        sigs.append(f"CASE WHEN i.{ext} >= 0 THEN i.{ext} / {a}.up1 ELSE i.{ext} / {a}.dn1 END AS {SIG[ma]}")
    where = "" if since is None else f"WHERE i.date >= DATE '{since}'"
    pts = lambda s: f"(CASE WHEN abs({s}) >= 3 THEN 3 WHEN abs({s}) >= 2 THEN 2 WHEN abs({s}) >= 1 THEN 1 ELSE 0 END)"  # noqa: E731
    up = " + ".join(f"(CASE WHEN s.{s} > 0 THEN {pts('s.' + s)} ELSE 0 END)" for s in SIG.values())
    dn = " + ".join(f"(CASE WHEN s.{s} < 0 THEN {pts('s.' + s)} ELSE 0 END)" for s in SIG.values())
    comp = " + ".join(f"{w[ma]} * greatest(coalesce(s.{SIG[ma]}, 0), 0)" for ma in MAS)
    con.execute(f"""
        UPDATE indicators SET sig10 = s.sig10, sig21 = s.sig21, sig50 = s.sig50, sig200 = s.sig200,
               composite = s.composite, up_heat = s.up_heat, down_heat = s.down_heat, heat_label = s.heat_label
        FROM (
            SELECT symbol, date, sig10, sig21, sig50, sig200,
                   ({comp}) / {wsum} AS composite, {up} AS up_heat, {dn} AS down_heat,
                   CASE WHEN {up} >= {over} THEN 'OVERHEATED' WHEN {up} >= {hot} THEN 'HOT'
                        WHEN {up} >= {warm} THEN 'WARM' ELSE 'COOL' END AS heat_label
            FROM (SELECT i.symbol, i.date, {', '.join(sigs)} FROM indicators i
                  LEFT JOIN universe u USING (symbol) {' '.join(joins)} {where}) s
        ) s
        WHERE indicators.symbol = s.symbol AND indicators.date = s.date""")


def apply_stage(con: duckdb.DuckDBPyConnection, since: date | None = None) -> None:
    """Stage 2 = S4 trend template; Stage 4 declining; Stage 3 topping after a recent Stage 2; else 1."""
    st = config.get("stage")
    lo = 1 + st["min_above_52w_low_pct"] / 100
    hi = 1 - st["max_below_52w_high_pct"] / 100
    look = int(st["stage3_lookback"])
    start = "" if since is None else f"WHERE i.date >= DATE '{since}' - INTERVAL {int(look * 1.6) + 10} DAY"
    upd = "" if since is None else f"AND indicators.date >= DATE '{since}'"
    con.execute(f"""
        UPDATE indicators SET stage = s.stage FROM (
            WITH b AS (
                SELECT i.symbol, i.date, i.c, i.sma50, i.sma150, i.sma200, i.sma200_lag, i.sma50_lag10,
                       (i.c > i.sma150 AND i.c > i.sma200 AND i.sma150 > i.sma200 AND i.sma200 > i.sma200_lag
                        AND i.sma50 > i.sma150 AND i.sma50 > i.sma200 AND i.c > i.sma50
                        AND i.c >= i.low_52w * {lo} AND i.c >= i.high_52w * {hi}
                        AND coalesce(r.rs_rating, 0) >= {st['min_rs']}) AS s2
                FROM indicators i LEFT JOIN rs_daily r USING (symbol, date) {start}),
            w AS (SELECT *, max(CAST(s2 AS INT)) OVER (PARTITION BY symbol ORDER BY date
                         ROWS BETWEEN {look} PRECEDING AND 1 PRECEDING) AS was2 FROM b)
            SELECT symbol, date,
                   CASE WHEN s2 THEN 2
                        WHEN c < sma150 AND sma150 < sma200 AND sma200 < sma200_lag THEN 4
                        WHEN was2 = 1 AND (c < sma50 OR sma50 <= sma50_lag10) AND c > sma200 THEN 3
                        ELSE 1 END AS stage
            FROM w) s
        WHERE indicators.symbol = s.symbol AND indicators.date = s.date {upd}""")
