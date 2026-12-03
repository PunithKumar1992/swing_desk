"""Stock Analysis logic: candlestick history, support / resistance, execution checklist and verdict (no database)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swingdesk.scanboard import analysis as AN  # noqa: E402
from swingdesk.scanboard.indicators import add_indicators  # noqa: E402
from swingdesk.scanboard.tradeplan import build_plan  # noqa: E402


def _frame(n=300, drift=0.001, seed=1):
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + drift + rng.normal(0, 0.012, n))
    o = c * (1 + rng.normal(0, 0.004, n))
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.01, n))
    lo = np.minimum(o, c) * (1 - rng.uniform(0, 0.01, n))
    idx = pd.bdate_range("2025-01-01", periods=n)
    return add_indicators(pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": rng.uniform(1e5, 2e5, n)}, index=idx))


def test_bearish_engulfing_detected():
    d = _frame(60, drift=0.004)
    d.iloc[-2, d.columns.get_loc("Open")], d.iloc[-2, d.columns.get_loc("Close")] = 100.0, 102.0
    d.iloc[-1, d.columns.get_loc("Open")], d.iloc[-1, d.columns.get_loc("Close")] = 102.5, 99.0
    d.iloc[-6, d.columns.get_loc("Close")] = 90.0
    assert AN.bearish_engulfing(d)


def test_candle_history_has_follow_through_column():
    out = AN.candle_history(_frame(), bars=120)
    assert {"date", "pattern", "bias", "follow_through"} <= set(out.columns)
    assert set(out["follow_through"]) <= {"confirmed", "failed", "open", "pending"}


def test_sr_levels_split_around_close():
    d = _frame()
    sr = AN.sr_levels(d)
    c = d["Close"].iloc[-1]
    assert all(lv["price"] < c for lv in sr["support"]) and all(lv["price"] > c for lv in sr["resistance"])


def test_verdict_take_wait_avoid():
    ok = [AN._chk("a", True, 2, ""), AN._chk("b", True, 1, "")]
    assert AN.verdict(ok)["verdict"] == "TAKE"
    mixed = [AN._chk("a", True, 2, ""), AN._chk("b", False, 1, "", "fix b")]
    v = AN.verdict(mixed)
    assert v["verdict"] == "WAIT" and v["improve"] == ["fix b"]
    hard = [AN._chk("a", True, 5, ""), AN._chk("b", False, 1, "", "x", hard=True)]
    assert AN.verdict(hard)["verdict"] == "AVOID"


def test_execution_checks_flag_extended_entry():
    d = _frame(drift=0.003)
    c = float(d["Close"].iloc[-1])
    plan = build_plan(c / 1.06, c / 1.06 * 0.95, d["ATR"].iloc[-1])  # close is 6% above entry
    chk = {x["check"]: x for x in AN.execution_checks(d, None, plan, {})}
    ext = next(v for k, v in chk.items() if k.startswith("Not extended"))
    assert not ext["ok"] and "chasing" in ext["improve"]


def test_drawing_overlay_contains_candles_and_levels():
    d = _frame()
    cand = AN.candle_history(d, 120)
    ov = AN.drawing_overlay(d, [], cand, AN.sr_levels(d), {"Candlesticks", "Support / resistance"}, "All")
    assert len(ov["markers"]) == len(cand[cand["date"] >= d.index[-180]])
    assert all(m["time"] <= ov["markers"][-1]["time"] for m in ov["markers"])
