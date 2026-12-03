"""Paper-trade simulation rules (pure function, no database). Run: pytest -q"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swingdesk.engines import paper  # noqa: E402

PLAN = {"kind": "wait", "plan_entry": 100.0, "max_buy": 101.0, "stop": 95.0, "t1": 107.5, "t2": 115.0, "qty": 10,
        "valid_sessions": 5}


def bars(rows, ema=90.0):
    """rows: (o, h, l, c) per session."""
    df = pd.DataFrame(rows, columns=["o", "h", "l", "c"])
    df["date"] = pd.bdate_range("2026-01-05", periods=len(df))
    df["ema10"] = df["ema21"] = ema
    return df


def test_buy_stop_waits_then_hits_both_targets():
    r = paper.simulate(bars([(98, 99, 97, 98), (99, 101, 98.5, 100.5), (104, 109, 103, 108), (110, 116, 109, 115)]), PLAN)
    assert r["status"] == "CLOSED" and r["entry"] == 100 and r["entry_date"] == "2026-01-06"
    assert r["t1_hit"] == 1 and r["exit_reason"] == "Target 2" and r["exit"] == (5 * 107.5 + 5 * 115) / 10
    from swingdesk.engines.costs import per_share
    assert r["r_multiple"] == pytest.approx((111.25 - 100 - per_share(100, 111.25, 10)) / 5, abs=1e-3)
    assert r["r_multiple"] < 2.25 - 0.3  # a ₹1,000 position: the flat DP charge alone costs ~1.9%


def test_stop_checked_before_target_on_same_bar():
    r = paper.simulate(bars([(100, 120, 90, 100)]), PLAN)
    assert r["status"] == "CLOSED" and r["exit_reason"] == "stop loss" and r["r_multiple"] < -1


def test_breakeven_stop_after_target_1():
    r = paper.simulate(bars([(100, 108, 99, 107), (106, 106, 99.5, 100)], ema=50), PLAN)
    assert r["exit_reason"] == "breakeven stop after Target 1" and r["exit"] == (5 * 107.5 + 5 * 100) / 10 and r["r_multiple"] > 0


def test_gap_past_cap_does_not_fill_and_expires():
    rows = [(103, 104, 102, 103)] * 5
    r = paper.simulate(bars(rows), PLAN)
    assert r["status"] == "EXPIRED" and r["entry"] is None


def test_pending_cancelled_when_stop_trades_first():
    r = paper.simulate(bars([(97, 98, 94, 95)]), PLAN)
    assert r["status"] == "CANCELLED"


def test_ready_buys_at_open_and_stays_open():
    plan = dict(PLAN, kind="ready", valid_sessions=1)
    r = paper.simulate(bars([(100.5, 103, 100, 102), (102, 104, 101, 103)]), plan)
    assert r["status"] == "OPEN" and r["entry"] == 100.5 and r["r_multiple"] > 0 and r["last_close"] == 103


def test_ready_opened_too_high_expires():
    plan = dict(PLAN, kind="ready", valid_sessions=1)
    assert paper.simulate(bars([(102, 104, 101.5, 103)]), plan)["status"] == "EXPIRED"


def test_time_stop_without_target_1():
    rows = [(100, 101, 99, 100)] + [(100, 102, 98, 101)] * 20
    r = paper.simulate(bars(rows), PLAN)
    assert r["status"] == "CLOSED" and r["exit_reason"].startswith("time stop")


def test_trail_after_target_1():
    r = paper.simulate(bars([(100, 108, 99, 107), (107, 109, 104, 105)], ema=106), PLAN)
    assert r["exit_reason"] == "close below the 21-day average" and r["exit"] == (5 * 107.5 + 5 * 105) / 10


def test_stats_counts_only_closed_and_gate():
    T = pd.DataFrame({"status": ["CLOSED", "CLOSED", "OPEN", "EXPIRED"], "r_multiple": [2.0, -1.0, 0.5, None],
                      "pnl": [100.0, -50.0, 25.0, None], "regime_state": ["GREEN", "ORANGE", "YELLOW", "RED"]})
    s = paper.stats(T)
    assert s["closed"] == 2 and s["win_rate"] == 50 and s["expectancy_r"] == 0.5 and s["pnl"] == 50
    assert s["gate_ok_pct"] == 67  # 2 of the 3 filled trades were taken outside ORANGE / RED
