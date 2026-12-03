"""V2 unit tests for the pure rules (no database needed). Run: pytest -q"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swingdesk.engines import backtest  # noqa: E402
from swingdesk.engines.v2 import discipline as DS, quant as QT, setups as SE  # noqa: E402
from swingdesk.engines.v2.quality import _hurst, _rolling_reg  # noqa: E402


def test_tightness_full_marks_and_failures():
    good = {"last_range_pct": 1.5, "range_ratio": 0.3, "vol_ratio_last": 0.6, "vol_below_prev": True, "hl_count": 3,
            "seq3": True, "inside_bar": False, "upper_base": True}
    s, checks = SE.tightness(good)
    assert s == 100 and all(v["pass"] for v in checks.values())
    half = dict(good, range_ratio=0.5)  # half points between 0.40 and 0.60
    assert SE.tightness(half)[0] == 90
    bad = dict(good, last_range_pct=6, vol_ratio_last=1.5, hl_count=0)
    assert SE.tightness(bad)[0] == 40


def test_streak_controller_halves_and_pauses():
    d = pd.date_range("2026-01-01", periods=10, freq="B")
    four = pd.DataFrame({"exit_date": d[:4], "r_multiple": [-1, -1, -0.8, -1]})
    s = DS.streak(four, date(2026, 1, 9))
    assert s["consec_losses"] == 4 and s["size_mult"] == 0.5 and not s["paused"]
    eight = pd.DataFrame({"exit_date": pd.date_range("2026-01-01", periods=8, freq="B"), "r_multiple": [-1] * 8})
    s = DS.streak(eight, date(2026, 1, 13))
    assert s["paused"] and s["size_mult"] == 0.0
    scratch = pd.DataFrame({"exit_date": d[:5], "r_multiple": [-1, -1, 0.05, -1, -1]})  # scratch neither extends nor breaks
    assert DS.streak(scratch, date(2026, 1, 9))["consec_losses"] == 4
    recover = pd.DataFrame({"exit_date": d[:6], "r_multiple": [-1, -1, -1, -1, 2, 1.5]})
    assert DS.streak(recover, date(2026, 1, 12))["size_mult"] == 1.0


def test_process_score_and_outcome_grid():
    items = [{"type": "Hard", "pass": True}] * 4 + [{"type": "Soft", "pass": True}, {"type": "Soft", "pass": False}]
    assert DS.process_score(items) == pytest.approx(100 * 9 / 10)
    assert DS.process_score(items, overrides=1) == pytest.approx(75)
    assert DS.outcome_class(80, 0.5) == "GOOD_GOOD" and DS.outcome_class(50, -1) == "BAD_BAD"


def test_fifo_matching_partial_fills():
    fills = pd.DataFrame({"symbol": ["ABC"] * 4, "date": ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06"],
                          "side": ["BUY", "BUY", "SELL", "SELL"], "qty": [10, 10, 15, 3], "price": [100, 110, 120, 125]})
    closed, open_ = DS.fifo_match(fills)
    assert closed["qty"].sum() == 18 and open_["qty"].sum() == 2
    assert open_.iloc[0]["entry"] == 110


def test_edge_row_shrinkage_and_multiplier():
    rng = np.random.default_rng(1)
    few = QT.edge_row(np.array([1.0, -1, 2, -1, 1.5]), rng)
    assert few["edge_mult"] == 1.0  # n below min_n: never changes sizing
    losing = QT.edge_row(np.r_[np.full(20, -1.0), np.full(15, 1.0)], rng)
    assert losing["shrunk_expectancy"] < 0 and losing["edge_mult"] == 0.0
    strong = QT.edge_row(np.r_[np.full(70, 2.0), np.full(50, -1.0)], rng)
    assert 1.0 < strong["edge_mult"] <= 1.25 and strong["ci_lo"] > 0


def test_monte_carlo_streak_rule_reduces_drawdown():
    r = np.r_[np.full(60, -1.0), np.full(40, 2.0)]
    a = QT.monte_carlo(r, 1.0, paths=800, trades=100, streak_rule=False)
    b = QT.monte_carlo(r, 1.0, paths=800, trades=100, streak_rule=True)
    assert b["dd_p50"] >= a["dd_p50"]  # drawdowns are negative numbers; the rule makes them smaller
    assert 0 <= a["ruin_prob"] <= 100


def _bars(rows):
    return pd.DataFrame(rows, columns=["date", "o", "h", "l", "c"]).assign(date=lambda x: pd.to_datetime(x["date"]))


def test_order_plan_fill_gap_and_stop_first():
    p = backtest.BTParams(entry="order_plan", trail="none", time_stop=0, r_target=0, haircut_r=0, cost_pct=0)
    base = [("2026-01-01", 100, 102, 99, 101)]
    # fills at the trigger (prior high + tick), stop at the prior low
    t = backtest._simulate(_bars(base + [("2026-01-02", 101, 106, 100.5, 105), ("2026-01-05", 105, 106, 98, 99)]), 0, None, None, p, 0, 1)
    assert t["entry"] == pytest.approx(102.05) and t["stop"] == 99 and t["exit_reason"] == "stop"
    # opens above the cap (trigger + 1%): no fill (chase guard)
    assert backtest._simulate(_bars(base + [("2026-01-02", 104, 106, 103.5, 105)]), 0, None, None, p, 0, 1) is None
    # never reaches the trigger: no fill
    assert backtest._simulate(_bars(base + [("2026-01-02", 100.5, 101.5, 100, 101)]), 0, None, None, p, 0, 1) is None


def test_ladder_breakeven_then_partial():
    p = backtest.BTParams(entry="next_open", exit_mode="ladder", haircut_r=0, cost_pct=0, extra={"exit_lo_pct": 20, "cap_gain_pct": 50})
    rows = [("2026-01-01", 100, 101, 99, 100)]
    px = 100.0
    for k in range(1, 40):
        px *= 1.01
        rows.append((str(pd.Timestamp("2026-01-01") + pd.Timedelta(days=k))[:10], px, px * 1.01, px * 0.995, px))
    rows.append(("2026-03-01", px, px, px * 0.7, px * 0.72))  # collapse: trailed stop / breakeven protects
    t = backtest._simulate(_bars(rows), 0, None, 95.0, p, 0, 1)
    assert t["r_multiple"] > 0  # breakeven + partial sale locked a gain


def test_trend_regression_and_hurst():
    y = np.log(np.exp(np.linspace(0, 0.5, 120)))
    s, r2 = _rolling_reg(y, 90)
    assert r2[-1] == pytest.approx(1.0) and s[-1] > 0
    rng = np.random.default_rng(0)
    h = _hurst(rng.normal(0, 0.01, 200))
    assert 0.2 < h < 0.8


def test_edge_stats_split_s18_by_setup(monkeypatch):
    """S18 holds RECLAIM20 and RETEST: each must be scored on its own trades (they used to share identical rows)."""
    import duckdb

    from swingdesk.core.migrate_v2 import MARKET_V2
    con = duckdb.connect()
    con.execute(f"CREATE TABLE edge_stats ({MARKET_V2['edge_stats']})")
    con.execute("CREATE TABLE market_gate (date DATE, final_state VARCHAR)")
    con.execute("INSERT INTO market_gate VALUES (DATE '2026-01-02', 'GREEN')")
    T = pd.DataFrame({"r_multiple": [2.0, 2.0, 2.0, -1.0, -1.0, -1.0], "gate_state": ["GREEN"] * 6,
                      "setup": ["RECLAIM20"] * 3 + ["RETEST"] * 3})
    monkeypatch.setattr(QT, "setup_trades", lambda c, sid: T if sid == "S18" else pd.DataFrame())
    QT.compute_edge(con)
    e = con.execute("SELECT setup, n, expectancy_r FROM edge_stats WHERE market_state = 'ALL'").df().set_index("setup")
    assert e.loc["RECLAIM20", "n"] == 3 and e.loc["RETEST", "n"] == 3
    assert e.loc["RECLAIM20", "expectancy_r"] > 0 > e.loc["RETEST", "expectancy_r"]


def test_sequence_tagger_finds_breakout_and_stores_rows():
    """SE5: a quiet base then a high-volume jump is a BREAKOUT; compute_sequences writes it to setup_sequence."""
    import duckdb

    from swingdesk.core.migrate_v2 import MARKET_V2
    n = 200
    dates = pd.bdate_range("2025-01-01", periods=n)
    rng = np.random.default_rng(5)
    c = 100 + rng.normal(0, 0.3, n)
    c[150:] = 112 + rng.normal(0, 0.3, n - 150)
    v = np.full(n, 1e5)
    v[150] = 4e5
    g = pd.DataFrame({"date": dates, "o": c, "h": c + 0.5, "l": c - 0.5, "c": c, "v": v})
    seq = SE.tag_sequence(g, "TEST")
    assert "BREAKOUT" in set(seq["setup_type"]) and seq.loc[seq["setup_type"] == "BREAKOUT", "end_date"].iloc[0] == dates[150]
    con = duckdb.connect()
    con.execute(f"CREATE TABLE setup_sequence ({MARKET_V2['setup_sequence']})")
    con.execute("CREATE TABLE indicators (symbol VARCHAR, date DATE, liquid BOOLEAN)")
    con.execute("INSERT INTO indicators VALUES ('TEST', ?, true)", [dates[-1].date()])
    con.register("_g", g.assign(symbol="TEST"))
    con.execute("CREATE TABLE prices_adj AS SELECT symbol, CAST(date AS DATE) date, o, h, l, c, v FROM _g")
    assert SE.compute_sequences(con) == len(seq)
    assert SE.compute_sequences(con) == len(seq)  # idempotent: replaces, never duplicates
    assert con.execute("SELECT count(*) FROM setup_sequence").fetchall()[0][0] == len(seq)


def _cal_trades(slope: float, n: int = 200, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    score = rng.uniform(40, 95, n).round(1)
    r = slope * (score - 67.5) / 27.5 + rng.normal(0, 0.3, n)
    return pd.DataFrame({"score": score, "r_multiple": r})


def test_score_calibration_verdicts():
    up = backtest.score_calibration(_cal_trades(1.0))
    assert up["verdict"] == "PREDICTIVE" and up["rho_trades"] > 0 and up["spread_r"] > 0
    tab = up["table"]
    assert list(tab["band"]) == [1, 2, 3, 4, 5] and tab["trades"].sum() == 200
    assert (tab["score_lo"].diff().dropna() >= 0).all() and (tab["ci_lo"] <= tab["expectancy_r"]).all()
    assert backtest.score_calibration(_cal_trades(-1.0))["verdict"] == "INVERTED"
    flat = _cal_trades(0.0).assign(r_multiple=np.tile([1.0, -1.0], 100))
    assert backtest.score_calibration(flat)["verdict"] == "NOT PREDICTIVE"


def test_score_calibration_insufficient():
    assert backtest.score_calibration(_cal_trades(1.0, n=30))["verdict"] == "INSUFFICIENT"
    same = pd.DataFrame({"score": [70.0] * 100, "r_multiple": np.linspace(-1, 2, 100)})
    assert backtest.score_calibration(same)["verdict"] == "INSUFFICIENT"
    assert backtest.score_calibration(pd.DataFrame())["verdict"] == "INSUFFICIENT"


def test_score_calibration_needs_significant_rho():
    # Bands happen to line up, but 60 noisy trades cannot show a real score effect.
    rng = np.random.default_rng(4)
    T = pd.DataFrame({"score": np.arange(60, dtype=float),
                      "r_multiple": np.repeat([-0.5, -0.4, -0.3, -0.2, -0.1], 12) + rng.normal(0, 1, 60)})
    cal = backtest.score_calibration(T)
    assert cal["rho_bands"] >= 0.7 and cal["spread_r"] > 0 and cal["rho_trades"] < cal["rho_crit"] and cal["verdict"] == "NOT PREDICTIVE"
