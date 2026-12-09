"""Setup score (Part 5.9), regime gate and watchlist tier logic (Part 6.14)."""
from __future__ import annotations

from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from ..core import config, db

QUAD = {"Leading": 1.0, "Improving": 0.75, "Weakening": 0.4, "Lagging": 0.15}
REG_LONG = {"GREEN": 1.0, "YELLOW": 0.7, "ORANGE": 0.4, "RED": 0.1}
REG_SHORT = {"GREEN": 0.2, "YELLOW": 0.5, "ORANGE": 0.8, "RED": 1.0}


def setup_score(H: pd.DataFrame, side: pd.Series) -> pd.Series:
    """0-100: RS 30, trend 15, pattern 20, volume 15, sector 10, regime 10 (weights in config)."""
    w = config.get("scoring.weights")
    short = side.eq("short").to_numpy()
    rs = H["rs_rating"].fillna(50) / 99
    rs = np.where(short, 1 - rs, rs)
    order = ((H["ema10"] > H["ema21"]).astype(int) + (H["ema21"] > H["sma50"]).astype(int)
             + (H["sma50"] > H["sma200"]).astype(int)) / 3
    slope = (H["sma200"] > H["sma200_lag"]).astype(float)
    trend_long = 0.5 * (H["stage"] == 2) + 0.3 * order + 0.2 * slope
    trend_short = 0.5 * H["stage"].isin([3, 4]) + 0.3 * (1 - order) + 0.2 * (1 - slope)
    trend = np.where(short, trend_short, trend_long)
    quad = H["quadrant"].map(QUAD).fillna(0.5)
    quad = np.where(short, 1 - quad, quad)
    sector = 0.7 * quad + 0.3 * (H["interest_score"].fillna(50) / 100)
    reg = np.where(short, H["regime"].map(REG_SHORT).fillna(0.5), H["regime"].map(REG_LONG).fillna(0.5))
    s = (w["rs"] * rs + w["trend"] * trend + w["pattern"] * H["pq"].fillna(0.5) + w["volume"] * H["vq"].fillna(0.5)
         + w["sector"] * sector + w["regime"] * reg)
    return pd.Series(np.round(np.clip(s, 0, 100), 1), index=H.index)


def gate(df: pd.DataFrame, state: str, kinds: pd.Series, side: pd.Series) -> pd.Series:
    """True = visible under the regime gate. Shorts and watch lists are never hidden."""
    sc = config.get("scoring")
    longs = side.eq("long") & ~kinds.eq("watch")
    if state == "GREEN" or state is None:
        return pd.Series(True, index=df.index)
    if state == "YELLOW":
        return ~longs | ((df["rs_rating"].fillna(0) >= sc["yellow_min_rs"]) & (df["score"] >= sc["yellow_min_score"]))
    if state == "ORANGE":
        # Only the proven pullback / 20EMA setups. PPIVOT (S6) is registered with kind "pullback" but had negative
        # edge in the backtest, so it is excluded by name rather than by kind.
        setup = df["setup"].astype(str)
        ok = (kinds.isin(["pullback"]) | setup.str.contains("20EMA", regex=False)) & ~setup.str.contains("PPIVOT", regex=False)
        return ~longs | ok
    return ~longs  # RED


MAX_EXT_ATR = 2.5


def release_gate(
    *,
    liquid: bool,
    rs_rating: float | None,
    stage: float | int | None,
    quadrant: str | None,
    ext_atr: float | None,
    days_to_results: int | None,
    trap_flags: str | None = None,
    pullback_grade: str | None = None,
    min_rs: float = 85.0,
    max_ext_atr: float = MAX_EXT_ATR,
) -> tuple[str, str] | None:
    """Safety & accuracy release gate for long trade ideas.

    Returns (reason_bucket, detail) if the candidate should be blocked, or None if it passes.
    """
    if not liquid or (rs_rating is not None and pd.notna(rs_rating) and float(rs_rating) < min_rs):
        rs_s = f"RS {float(rs_rating):.0f}" if rs_rating is not None and pd.notna(rs_rating) else "illiquid"
        return "weak / illiquid", "illiquid" if not liquid else f"{rs_s} (< {min_rs:g})"
    if days_to_results is not None and days_to_results <= 5:
        return "results soon", f"results in {days_to_results}d"
    traps = str(trap_flags or "")
    if "ASM/GSM" in traps or "T2T" in traps or str(pullback_grade or "").upper() == "D":
        why = "ASM/GSM or T2T trap" if ("ASM/GSM" in traps or "T2T" in traps) else "pullback grade D"
        return "trap / low quality", why
    if stage is not None and pd.notna(stage) and int(stage) != 2:
        return "not Stage 2", f"Stage {int(stage)}"
    if isinstance(quadrant, str) and quadrant == "Lagging":
        return "lagging sector", "sector Lagging"
    if ext_atr is not None and pd.notna(ext_atr) and float(ext_atr) > max_ext_atr:
        return "over-extended", f"{float(ext_atr):.1f} ATR above 21 EMA"
    return None


def update_tiers(con: duckdb.DuckDBPyConnection) -> int:
    """Evening auto-tier: WATCHING / NEAR PIVOT / TRIGGERED / ACTIVE (manual locks are respected)."""
    wl = db.user_query("SELECT symbol, tier, tier_locked, pivot FROM watchlist")
    if wl.empty:
        return 0
    act = set(db.user_query("SELECT DISTINCT symbol FROM trades WHERE exit_date IS NULL OR exit_date = ''")["symbol"])
    last = con.execute("""SELECT i.symbol, i.c, i.rvol, i.vol_sma50, i.vol_sma10 FROM indicators i
                          WHERE i.date = (SELECT max(date) FROM indicators)""").df().set_index("symbol")
    near = float(config.get("screens.near_pivot_pct", 3)) / 100
    trig = float(config.get("screens.s7_min_rvol", 1.4))
    n = 0
    now = datetime.now().isoformat(timespec="seconds")
    ucon = db.user_conn()
    try:
        for r in wl.itertuples():
            if r.tier_locked:
                continue
            tier = "WATCHING"
            if r.symbol in act:
                tier = "ACTIVE"
            elif r.symbol in last.index and r.pivot and r.pivot > 0:
                q = last.loc[r.symbol]
                dist = (r.pivot - q["c"]) / r.pivot
                if q["c"] > r.pivot and q["rvol"] >= trig:
                    tier = "TRIGGERED"
                elif 0 <= dist <= near and (q["vol_sma10"] <= q["vol_sma50"] * 1.05):
                    tier = "NEAR PIVOT"
            if tier != r.tier:
                ucon.execute("UPDATE watchlist SET tier=?, updated_at=? WHERE symbol=?", (tier, now, r.symbol))
                n += 1
        ucon.commit()
    finally:
        ucon.close()
    return n
