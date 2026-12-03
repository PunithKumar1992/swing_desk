"""Indian equity delivery charges, charge by charge (risk.costs.model in config.yaml).

Defaults as checked in Dec 2026; verify against your broker's charges page:
  STT 0.1% on buy and sell · stamp duty 0.015% on buy · NSE transaction 0.00307% per side (from 1 Mar 2026)
  SEBI fee ₹10 per crore per side · GST 18% on brokerage + exchange + SEBI + DP · DP charge per stock sold (broker-specific)
  brokerage: 0 for delivery at most discount brokers (set brokerage_pct / brokerage_max per order for yours)
The flat DP charge makes small positions relatively expensive, which a flat % cannot show.
"""
from __future__ import annotations

from ..core import config

DEFAULTS = {"stt_pct": 0.1, "stamp_buy_pct": 0.015, "exchange_pct": 0.00307, "sebi_pct": 0.0001, "gst_pct": 18.0,
            "brokerage_pct": 0.0, "brokerage_max": 0.0, "dp_per_sell": 15.93}


def model() -> dict:
    m = dict(DEFAULTS)
    m.update(config.get("risk.costs.model", {}) or {})
    return m


def round_trip(buy_value: float, sell_value: float | None = None, m: dict | None = None) -> dict:
    """Charges in rupees for buying `buy_value` and selling `sell_value` (defaults to the same) of one stock."""
    m = m or model()
    sell_value = buy_value if sell_value is None else sell_value
    turn = buy_value + sell_value

    def brok(v):
        b = v * m["brokerage_pct"] / 100
        return min(b, m["brokerage_max"]) if m["brokerage_max"] else b
    brokerage = brok(buy_value) + brok(sell_value)
    stt = turn * m["stt_pct"] / 100
    stamp = buy_value * m["stamp_buy_pct"] / 100
    exch = turn * m["exchange_pct"] / 100
    sebi = turn * m["sebi_pct"] / 100
    dp = m["dp_per_sell"] if sell_value > 0 else 0.0
    gst = (brokerage + exch + sebi + dp) * m["gst_pct"] / 100
    total = brokerage + stt + stamp + exch + sebi + dp + gst
    return {"brokerage": brokerage, "stt": stt, "stamp": stamp, "exchange": exch, "sebi": sebi, "dp": dp, "gst": gst,
            "total": total, "pct_of_buy": total / buy_value * 100 if buy_value else 0.0}


def per_share(entry: float, exit_px: float, qty: float) -> float:
    """Round-trip charges per share for a position of `qty` shares."""
    if qty <= 0 or entry <= 0:
        return 0.0
    return round_trip(entry * qty, exit_px * qty)["total"] / qty
