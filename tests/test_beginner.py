"""Costs model, guard rails, readiness scorecard, weekly lessons, daily equity. Run: pytest -q"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swingdesk.core import db  # noqa: E402
from swingdesk.engines import backtest, costs, guards, paper, review, scoring  # noqa: E402


@pytest.fixture
def udb(tmp_path, monkeypatch):
    monkeypatch.setenv("SWINGDESK_USER_DB", str(tmp_path / "u.sqlite"))
    db.user_conn().close()
    return tmp_path


def test_costs_breakdown_and_small_positions_cost_more():
    m = dict(costs.DEFAULTS)
    r = costs.round_trip(100_000, 100_000, m)
    assert r["stt"] == pytest.approx(200) and r["stamp"] == pytest.approx(15) and r["dp"] == pytest.approx(15.93)
    assert r["gst"] == pytest.approx((r["exchange"] + r["sebi"] + r["dp"]) * 0.18)
    assert 0.23 < r["pct_of_buy"] < 0.26
    assert costs.round_trip(10_000, m=m)["pct_of_buy"] > costs.round_trip(1_000_000, m=m)["pct_of_buy"]
    assert costs.per_share(100, 110, 0) == 0


GREEN = {"state": "GREEN", "risk_mult": 1.0, "max_new_entries": 3}


def test_guards_block_the_classic_mistakes(udb):
    assert not guards.check(100, 95, 100, "IT", GREEN)  # 500 risk on 10L capital at 1%: fine
    lv = dict((m.split(":")[0][:12], lv) for lv, m in guards.check(100, 0, 100, None, GREEN))
    assert "block" in lv.values()  # no stop
    assert any("RED" in m for lv, m in guards.check(100, 95, 100, None, {"state": "RED", "risk_mult": 0, "max_new_entries": 0}))
    big = guards.check(100, 95, 5000, None, GREEN)  # 25,000 risk vs 10,000 allowed
    assert any(lv == "block" and "Buy at most 2,000" in m for lv, m in big)
    for _ in range(3):
        db.user_exec("INSERT INTO trades (symbol, entry_date, entry, stop, qty) VALUES ('X', ?, 100, 99, 1)", [date.today().isoformat()])
    assert any("daily limit" in m for lv, m in guards.check(100, 95, 10, None, GREEN))


def test_readiness_needs_every_check(udb):
    n = 32
    T = pd.DataFrame({"status": ["CLOSED"] * n, "r_multiple": np.tile([2.0, -1.0], n // 2),
                      "entry_date": pd.date_range("2026-01-01", periods=n, freq="3D").strftime("%Y-%m-%d"),
                      "exit_date": pd.date_range("2026-01-03", periods=n, freq="3D").strftime("%Y-%m-%d"),
                      "regime_state": ["GREEN"] * n, "pnl": [1.0] * n})
    rd = paper.readiness(T)
    assert rd["ready"] and rd["passed"] == rd["total"]
    T.loc[0, "regime_state"] = "RED"
    T.loc[1, "regime_state"] = "ORANGE"
    assert not paper.readiness(T)["ready"]  # gate respected only 94%
    assert not paper.readiness(T.head(10).assign(regime_state="GREEN"))["ready"]  # too few trades


def test_weekly_lessons():
    assert "No closed trades" in review.lessons(pd.DataFrame(), 0, 0)[0]
    T = pd.DataFrame({"r_multiple": [-1.6, 0.4, 0.5], "market": ["RED", "GREEN", "GREEN"]})
    ls = review.lessons(T, 1, 0)
    assert "overrode" in ls[0] and any("ORANGE / RED" in x for x in ls) and any("bigger than planned" in x for x in ls)
    ok = review.lessons(pd.DataFrame({"r_multiple": [2.0, -1.0], "market": ["GREEN", "GREEN"]}), 0, 0)
    assert ok[0].startswith("A disciplined week")


def test_daily_equity_marks_open_trades():
    d = pd.bdate_range("2026-01-05", periods=4)
    g = pd.DataFrame({"date": d, "c": [100, 90, 95, 110]})
    T = pd.DataFrame({"symbol": ["A"], "entry_date": [d[0]], "exit_date": [d[3]], "entry": [100.0], "risk_ps": [5.0],
                      "r_multiple": [2.0]})
    eq = backtest.daily_equity(T, {"A": g}, 1.0)
    assert list(np.round(eq["equity"], 4)) == [1.0, 0.98, 0.99, 1.02]  # -2R dip on day 2 shows up before the +2R exit


def test_release_gate_blocks_risky_setups_and_allows_clean():
    ok = dict(liquid=True, rs_rating=90.0, stage=2, quadrant="Leading", ext_atr=1.2, days_to_results=15)
    assert scoring.release_gate(**ok) is None
    assert scoring.release_gate(**{**ok, "liquid": False})[0] == "weak / illiquid"
    assert scoring.release_gate(**{**ok, "rs_rating": 75.0})[0] == "weak / illiquid"
    assert scoring.release_gate(**{**ok, "days_to_results": 3})[0] == "results soon"
    assert scoring.release_gate(**{**ok, "trap_flags": "ASM/GSM"})[0] == "trap / low quality"
    assert scoring.release_gate(**{**ok, "pullback_grade": "D"})[0] == "trap / low quality"
    assert scoring.release_gate(**{**ok, "stage": 3})[0] == "not Stage 2"
    assert scoring.release_gate(**{**ok, "quadrant": "Lagging"})[0] == "lagging sector"
    assert scoring.release_gate(**{**ok, "ext_atr": 3.1})[0] == "over-extended"


def test_orange_gate_blocks_ppivot_allows_20ema_and_pullback():
    df = pd.DataFrame({
        "setup": ["PPIVOT NEAR-SUPPORT", "20EMA BASE", "RETEST", "VCP", "PPIVOT"],
        "rs_rating": [90] * 5,
        "score": [85] * 5,
    })
    # kinds as the screener registry gives them: S6 PPIVOT is kind "pullback", so the gate must exclude it by setup name
    kinds = pd.Series(["pullback", "pullback", "pullback", "breakout", "pullback"])
    sides = pd.Series(["long"] * 4 + ["short"])
    vis = scoring.gate(df, "ORANGE", kinds, sides)
    assert list(vis) == [False, True, True, False, True]  # shorts are never hidden
