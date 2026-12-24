"""Screener registry (S1-S20) and the runner that writes screen_results."""
from __future__ import annotations

import json
import logging
import time

import duckdb
import pandas as pd

from ...core import config
from . import library as L
from . import mentor as MT
from . import patterns as PT
from .base import LONG, SHORT, Screen, load_panel

log = logging.getLogger("swingdesk.screeners")

SCREENS: list[Screen] = [
    Screen("S1", "Momentum Leader", "MOMENTUM", LONG, "trend", L.s1_momentum_leader, "Strong 3-month performers"),
    Screen("S2", "Recovery Breakout", "RECOVERY", LONG, "breakout", L.s2_recovery_breakout, "Waking up to a 1-month high"),
    Screen("S3", "Momentum Scanner", "SCANNER", LONG, "trend", L.s3_momentum_scanner, "Trend leaders with big-day history"),
    Screen("S4", "Stage 2 Template", "STAGE2", LONG, "trend", L.s4_stage2, "Eligible leaders"),
    Screen("S5", "VCP", "VCP", LONG, "breakout", PT.s5_vcp, "Tight, drying-up bases near pivot"),
    Screen("S6", "Pocket Pivot", "PPIVOT", LONG, "pullback", L.s6_pocket_pivot, "Early volume-based buy points"),
    Screen("S7", "Breakout Today", "BRKOUT", LONG, "breakout", L.s7_breakout, "Pivot break on strong volume"),
    Screen("S8", "Extension / Overheat", "EXTEND", LONG, "watch", L.s8_extension, "Exit, trim, avoid chasing"),
    Screen("S9", "Short Watchlist", "SHORT", SHORT, "short", L.s9_short_watch, "Next-morning intraday shorts"),
    Screen("S10", "Mean-Reversion Long", "MEANREV", LONG, "meanrev", L.s10_mean_reversion, "Oversold quality stocks"),
    Screen("S11", "IPO Base", "IPO BASE", LONG, "breakout", PT.s11_ipo_base, "Recent listings basing"),
    Screen("S12", "20 EMA Base", "20EMA BASE", LONG, "pullback", L.s12_ema20_base, "Riding the 20 EMA, tight"),
    Screen("S13", "Episodic Pivot", "EP", LONG, "breakout", L.s13_episodic_pivot, "Gap-up on heavy volume"),
    Screen("S14", "Breakout Retest", "RETEST", LONG, "pullback", L.s14_breakout_retest,
           "Confirmed pullback: breakout, retest of the zone, reversal candle"),
    Screen("S15", "Mentor Core Scan", "MENTOR", LONG, "watch", MT.s15_mentor_core, "Weekly scan: +3% on 3x volume"),
    Screen("S16", "Mentor Fast Movers", "FAST", LONG, "watch", MT.s16_fast_movers, "Fast movers with rising 10/20 SMA"),
    # S17-S19 are written by the V2 setup engine (engines/v2/setups.py); the V1 runner skips them
    Screen("S17", "Tight Setup", "TIGHT", LONG, "breakout", MT.produced_by_v2, "Focus-list stocks with a valid tight day"),
    Screen("S18", "Reclaim & Retest", "RECLAIM", LONG, "pullback", MT.produced_by_v2, "SMA20 reclaim or pivot retest"),
    Screen("S19", "Weak-Market Reversal", "REVERSAL", LONG, "breakout", MT.produced_by_v2, "1-month high + strong 3 months in a weak market"),
    Screen("S20", "Inside-Bar Continuation", "INSIDE", LONG, "breakout", L.s20_inside_bar,
           "Bullish inside candle in a liquid Stage 2 leader; wait for a break above its high"),
]
V2_ENGINE_SCREENS = ("S17", "S18", "S19")
BY_ID = {s.id: s for s in SCREENS}
FULL_PANEL = {"S5", "S11"}  # need full history rows, not just target dates


def run(con: duckdb.DuckDBPyConnection, dates: list, panel: pd.DataFrame | None = None,
        only: set | None = None) -> pd.DataFrame:
    """Run every screener (or only the ids in `only`) for `dates`, score the hits and return the screen_results frame."""
    from .. import scoring

    if not dates:
        return pd.DataFrame()
    dates = sorted(pd.to_datetime(dates))
    P = panel if panel is not None else load_panel(con, dates[0], dates[-1])
    if P.empty:
        return pd.DataFrame()
    D = P[P["date"].isin(dates)]
    try:  # V2 quality fields for the mentor scans (absent before the quality engine has run for these dates)
        sq = con.execute("SELECT symbol, date, fast_score, dots_90, trap_flags FROM stock_quality WHERE list_contains(?, date)",
                         [[d.date() for d in dates]]).df()
        if not sq.empty:
            D = D.merge(sq, on=["symbol", "date"], how="left")
    except Exception:  # noqa: BLE001
        pass
    earnings = con.execute("SELECT symbol, date FROM earnings_calendar").df()
    hits = []
    for sc in SCREENS:
        if sc.id in V2_ENGINE_SCREENS or (only is not None and sc.id not in only):
            continue
        t0 = time.time()
        try:
            if sc.id in FULL_PANEL:
                h = sc.run(P, dates)
            elif sc.id == "S13":
                h = L.s13_episodic_pivot(D, dates, earnings)
            else:
                h = sc.run(D, dates)
        except Exception:  # noqa: BLE001 - one broken screener must not stop the others
            log.exception("screener %s failed", sc.id)
            continue
        if h is None or h.empty:
            continue
        h = h.copy()
        h["screen_id"] = sc.id
        hits.append(h)
        log.debug("%s: %d hits in %.1fs", sc.id, len(h), time.time() - t0)
    if not hits:
        return pd.DataFrame()
    H = pd.concat(hits, ignore_index=True)
    H["date"] = pd.to_datetime(H["date"])
    ctx = D[["symbol", "date", "rs_rating", "stage", "ema10", "ema21", "sma50", "sma200", "sma200_lag",
             "quadrant", "interest_score", "regime"]]
    H = H.merge(ctx, on=["symbol", "date"], how="left")
    H["score"] = scoring.setup_score(H, H["screen_id"].map(lambda s: BY_ID[s].side))
    H["rank"] = H.groupby(["date", "screen_id"])["score"].rank(ascending=False, method="first").astype(int)
    H["details_json"] = [json.dumps(d | {"pq": round(float(pq), 3), "vq": round(float(vq), 3)}, default=str)
                         for d, pq, vq in zip(H["details"], H["pq"], H["vq"])]
    return H[["date", "screen_id", "symbol", "score", "rank", "setup", "pivot", "stop", "details_json"]]


def compute(con: duckdb.DuckDBPyConnection, full: bool = False) -> int:
    """Incremental: dates after the last stored screen date (first run: history_screen_days)."""
    all_dates = [r[0] for r in con.execute("SELECT DISTINCT date FROM indicators ORDER BY date").fetchall()]
    if not all_dates:
        return 0
    last = None if full else con.execute("SELECT max(date) FROM screen_results").fetchall()[0][0]
    hist = int(config.get("data.history_screen_days", 250))
    if last is None:
        todo = all_dates[-hist:]
    else:
        todo = [d for d in all_dates if d > last] or [all_dates[-1]]  # re-run latest if nothing new
    total = 0
    chunk = 60
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        res = run(con, part)
        con.execute("DELETE FROM screen_results WHERE date BETWEEN ? AND ? AND NOT list_contains(?, screen_id)",
                    [part[0], part[-1], list(V2_ENGINE_SCREENS)])
        if not res.empty:
            con.register("_sr", res)
            con.execute("INSERT INTO screen_results BY NAME SELECT * FROM _sr")
            con.unregister("_sr")
            total += len(res)
    # a screener added after the history was stored has no past rows: fill its history once, touching only its own rows
    have = {r[0] for r in con.execute("SELECT DISTINCT screen_id FROM screen_results").fetchall()}
    for sc in SCREENS:
        if sc.id not in V2_ENGINE_SCREENS and sc.id not in have and have:
            total += backfill(con, sc.id)
    return total


def backfill(con: duckdb.DuckDBPyConnection, screen_id: str) -> int:
    """(Re)compute one screener over every stored screen date. Only that screener's rows are replaced."""
    dates = [r[0] for r in con.execute("SELECT DISTINCT date FROM screen_results ORDER BY date").fetchall()]
    total = 0
    for i in range(0, len(dates), 60):
        part = dates[i:i + 60]
        res = run(con, part, only={screen_id})
        con.execute("DELETE FROM screen_results WHERE screen_id = ? AND date BETWEEN ? AND ?", [screen_id, part[0], part[-1]])
        if not res.empty:
            con.register("_sr", res)
            con.execute("INSERT INTO screen_results BY NAME SELECT * FROM _sr")
            con.unregister("_sr")
            total += len(res)
    return total

