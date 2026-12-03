"""Position sizing (Part 7.1) and portfolio heat (7.2)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd

from ..core import config


@dataclass
class Sizing:
    risk_amount: float
    per_share_risk: float
    qty_risk: int
    qty_cap: int
    qty_liquidity: int
    qty: int
    position_value: float
    position_pct: float
    risk_pct_of_entry: float
    target_2r: float
    target_3r: float
    est_costs: float
    limiting: str

    def as_dict(self) -> dict:
        return asdict(self)


def size_position(capital: float, entry: float, stop: float, regime_mult: float,
                  avg_volume_20d: float | None = None, base_risk_pct: float | None = None,
                  side: str = "long", intraday: bool = False) -> Sizing:
    r = config.get("risk")
    base = r["base_risk_pct"] if base_risk_pct is None else base_risk_pct
    risk_amount = capital * base / 100 * regime_mult
    per = abs(entry - stop)
    qty_risk = math.floor(risk_amount / per) if per > 0 else 0
    qty_cap = math.floor(capital * r["position_cap_pct"] / 100 / entry) if entry > 0 else 0
    qty_liq = math.floor((avg_volume_20d or 0) * r["liquidity_cap_pct_of_adv"] / 100) if avg_volume_20d else 10**12
    qty = max(0, min(qty_risk, qty_cap, qty_liq))
    limiting = "risk" if qty == qty_risk else ("position cap" if qty == qty_cap else "liquidity cap")
    if regime_mult == 0:
        limiting = "regime RED (0x)"
    sgn = 1 if side == "long" else -1
    value = qty * entry
    if intraday:
        est = value * r["costs"]["intraday_pct"] / 100
    else:
        from .costs import round_trip
        est = round_trip(value, value)["total"] if value > 0 else 0.0
    return Sizing(risk_amount=round(risk_amount, 2), per_share_risk=round(per, 2), qty_risk=qty_risk,
                  qty_cap=qty_cap, qty_liquidity=qty_liq if qty_liq < 10**12 else -1, qty=qty,
                  position_value=round(value, 2), position_pct=round(value / capital * 100, 2) if capital else 0,
                  risk_pct_of_entry=round(per / entry * 100, 2) if entry else 0,
                  target_2r=round(entry + sgn * 2 * per, 2), target_3r=round(entry + sgn * 3 * per, 2),
                  est_costs=round(est, 2), limiting=limiting)


def stop_options(entry: float, contraction_low: float | None, atr: float | None, ema21: float | None) -> pd.DataFrame:
    """The three stop choices with their risk %."""
    rows = []
    if contraction_low:
        rows.append(("Below last contraction low", contraction_low * 0.995))
    if atr:
        rows.append((f"Entry - {config.get('risk.atr_stop_mult', 1.5)} ATR", entry - float(config.get("risk.atr_stop_mult", 1.5)) * atr))
        rows.append(("Entry - 2 ATR", entry - 2 * atr))
    if ema21:
        rows.append(("Below EMA21", ema21 * 0.995))
    df = pd.DataFrame(rows, columns=["method", "stop"])
    df["risk_pct"] = (entry - df["stop"]) / entry * 100
    return df[df["stop"] < entry].round(2)


def portfolio_heat(holdings: pd.DataFrame, capital: float) -> dict:
    """holdings: symbol, entry, stop, qty, sector, cap_bucket, last. Heat = open risk to stops / capital."""
    if holdings.empty:
        return {"heat_pct": 0.0, "by_sector": pd.DataFrame(), "warnings": []}
    h = holdings.copy()
    h["risk"] = ((h["entry"] - h["stop"]).clip(lower=0) * h["qty"])
    h["value"] = h["qty"] * h["last"].fillna(h["entry"])
    heat = h["risk"].sum() / capital * 100
    r = config.get("risk")
    by = h.groupby("sector").agg(positions=("symbol", "count"), value=("value", "sum")).reset_index()
    by["pct_capital"] = by["value"] / capital * 100
    warns = []
    if heat > r["heat_limit_pct"]:
        warns.append(f"Portfolio heat {heat:.1f}% is above the {r['heat_limit_pct']}% limit")
    for row in by.itertuples():
        if row.positions > r["max_per_sector"] or row.pct_capital > r["max_sector_pct"]:
            warns.append(f"Sector concentration: {row.sector} has {row.positions} positions / {row.pct_capital:.0f}% of capital")
    dup = h.groupby(["sector", "cap_bucket"]).size()
    for (sec, cap), n in dup[dup > 1].items():
        warns.append(f"Correlation hint: {n} positions in {sec} / {cap}-cap")
    return {"heat_pct": round(heat, 2), "by_sector": by, "warnings": warns}
