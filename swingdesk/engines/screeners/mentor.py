"""V2 screeners S15 Mentor Core Scan and S16 Mentor Fast Mover List (Part 4.4), same pattern as S1-S13."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...core import config
from .base import clip01, common_ok, emit


def V(k, d=None):
    return config.get_v2(k, d)


def _hard_trap(D: pd.DataFrame) -> pd.Series:
    t = D.get("trap_flags", pd.Series("", index=D.index)).fillna("")
    return t.str.contains("ASM/GSM|T2T", regex=True) | D["is_surveillance"].fillna(False).astype(bool)


def s15_mentor_core(D: pd.DataFrame, dates) -> pd.DataFrame:
    """Weekly NSE scan: price >= 30, change >= 3%, 30-day avg volume >= 2 lakh, relative volume >= 3."""
    m = ((D["c"] >= V("mentor.min_price", 30)) & (D["ret_1"] * 100 >= V("mentor.scan_min_change_pct", 3))
         & (D["vol_sma30"] >= V("mentor.min_avg_vol_30d", 200000)) & (D["rvol"] >= V("mentor.scan_min_rvol", 3)))
    if config.get("screens.s15_mode", "improved") == "improved":
        m &= (D["turnover"] >= 5e7) & common_ok(D) & ~_hard_trap(D)
    return emit(D, m, "MENTOR SCAN", pivot=D["h"], stop=D["l"], pq=clip01(D["ret_1"] / 0.1), vq=clip01(D["rvol"] / 6),
                details={"chg_pct": D["ret_1"] * 100, "rvol": D["rvol"]})


def s16_fast_movers(D: pd.DataFrame, dates) -> pd.DataFrame:
    """3-month performance >= 30%, SMA10 and SMA20 rising, price above both (improved: fast score >= 60, 2+ purple dots)."""
    m = ((D["ret_63"] * 100 >= 30) & (D["sma10"] > D["sma10_lag5"]) & (D["sma20"] > D["sma20_lag5"])
         & (D["c"] > D["sma10"]) & (D["c"] > D["sma20"]) & (D["c"] >= V("mentor.min_price", 30)))
    if config.get("screens.s16_mode", "improved") == "improved" and "fast_score" in D:
        m &= (D["fast_score"].fillna(0) >= V("focus.min_fast_score", 60)) & (D["dots_90"].fillna(0) >= 2) & ~_hard_trap(D)
    fs = D["fast_score"] if "fast_score" in D else pd.Series(np.nan, index=D.index)
    return emit(D, m, "FAST MOVER", pivot=D["high_52w"], stop=D["sma20"], pq=clip01(fs.fillna(50) / 100),
                vq=clip01(D.get("dots_90", pd.Series(0, index=D.index)).fillna(0) / 5),
                details={"ret_63_pct": D["ret_63"] * 100, "fast_score": fs})


def produced_by_v2(D: pd.DataFrame, dates) -> pd.DataFrame:
    """Placeholder: S17-S19 rows come from engines/v2/setups.py."""
    return emit(D, pd.Series(False, index=D.index), "")
