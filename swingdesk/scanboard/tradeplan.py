"""Entry / stop / target / position size for a detected setup."""
import math

MAX_STOP_PCT = 8.0   # never risk more than 8% below entry on a swing trade


def build_plan(entry, stop, atr=None, target=None, capital=1_000_000, risk_pct=1.0, max_pos_pct=20.0,
               max_stop_pct=MAX_STOP_PCT):
    entry = float(entry)
    stop = float(stop) if stop else entry - 2 * (atr or entry * 0.03)
    if stop >= entry:
        stop = entry - 2 * (atr or entry * 0.03)
    floor_stop = entry * (1 - max_stop_pct / 100)
    capped = stop < floor_stop
    stop = max(stop, floor_stop)
    r = entry - stop
    t1, t2 = entry + 2 * r, entry + 3 * r
    t3 = target if target and target > t2 else entry + 5 * r
    risk_amt = capital * risk_pct / 100
    qty = math.floor(risk_amt / r) if r > 0 else 0
    qty = min(qty, math.floor(capital * max_pos_pct / 100 / entry))
    return {
        "Entry": round(entry, 2),
        "Stop": round(stop, 2),
        "Risk %": round(r / entry * 100, 2),
        "T1 (2R)": round(t1, 2),
        "T2 (3R)": round(t2, 2),
        "T3 (Measured)": round(t3, 2),
        "R:R (T2)": 3.0,
        "R:R (T3)": round((t3 - entry) / r, 2) if r else None,
        "Qty": int(qty),
        "Position ₹": round(qty * entry, 0),
        "Risk ₹": round(qty * r, 0),
        "Stop capped": capped,
    }


def management_rules(plan: dict) -> list[str]:
    return [
        f"Buy only above {plan['Entry']:.2f} on volume ≥ 1.4× 50-day average; skip if gaps > 3% above entry.",
        f"Initial stop {plan['Stop']:.2f} ({plan['Risk %']:.1f}% risk) — place it immediately (GTT/SL-M).",
        f"At +1R ({plan['Entry'] + (plan['Entry'] - plan['Stop']):.2f}) move stop to breakeven.",
        f"Book 1/3 at T1 {plan['T1 (2R)']:.2f}, 1/3 at T2 {plan['T2 (3R)']:.2f}; trail the rest under the 21 EMA.",
        "Exit on a close below the 50 SMA on heavy volume, or if the breakout fails back into the base within 3 days.",
        f"Size: {plan['Qty']} shares ≈ ₹{plan['Position ₹']:,.0f}, risking ₹{plan['Risk ₹']:,.0f}.",
    ]
