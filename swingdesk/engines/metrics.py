"""Stock workspace metrics (Part 5.10) and journal helpers (MAE / MFE)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TREND = {2: "Stage 2 uptrend", 4: "Downtrend", 1: "Sideways (Stage 1)", 3: "Sideways (Stage 3)"}
MOMENTUM = {"Leading": "Strong", "Improving": "Strong", "Weakening": "Fading", "Lagging": "Weak"}


def technical_trend(stage) -> str:
    try:
        return TREND.get(int(stage), "Sideways")
    except (TypeError, ValueError):
        return "Unknown"


def industry_momentum(quadrant: str | None) -> str:
    return MOMENTUM.get(quadrant or "", "Unknown")


def swing_character(df: pd.DataFrame) -> tuple[str, float | None, dict]:
    """Smooth / Choppy / Gappy / Mixed from the last 120 days, plus ADR %."""
    d = df.tail(120)
    if len(d) < 60:
        return "Low data", None, {}
    c = d["c"].to_numpy(float)
    last60 = c[-61:]
    er = abs(last60[-1] - last60[0]) / max(np.abs(np.diff(last60)).sum(), 1e-9)
    side = np.sign(d["c"] - d["ema20"]).replace(0, np.nan).ffill().dropna().to_numpy()
    crosses = int((np.diff(side) != 0).sum()) if len(side) > 1 else 0
    gaps = float(((d["o"] / d["prev_c"] - 1).abs() > 0.02).mean())
    adr = float(((d["h"] / d["l"] - 1) * 100).tail(20).mean())
    if gaps > 0.15:
        label = "Gappy"
    elif er >= 0.30 and crosses <= 4:
        label = "Smooth"
    elif er < 0.15 or crosses >= 8:
        label = "Choppy"
    else:
        label = "Mixed"
    return label, round(adr, 2), {"efficiency": round(er, 2), "ema20_crosses": crosses, "gap_share": round(gaps * 100, 1)}


def mae_mfe(prices: pd.DataFrame, entry_date, exit_date, entry: float, side: str = "long") -> tuple[float | None, float | None]:
    """Maximum adverse / favourable excursion in % of entry between the two dates."""
    if prices.empty or not entry:
        return None, None
    p = prices[(prices["date"] >= pd.Timestamp(entry_date)) & (prices["date"] <= pd.Timestamp(exit_date or prices["date"].max()))]
    if p.empty:
        return None, None
    lo, hi = p["l"].min(), p["h"].max()
    if side == "long":
        return round((lo / entry - 1) * 100, 2), round((hi / entry - 1) * 100, 2)
    return round((1 - hi / entry) * 100, 2), round((1 - lo / entry) * 100, 2)
