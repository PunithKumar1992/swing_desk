"""Unit tests for the core formulas (run: pytest -q)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swingdesk.engines import indicators, regime, risk, rs  # noqa: E402
from swingdesk.engines.screeners.patterns import zigzag  # noqa: E402
from swingdesk.fetchers.fno import classify_oi  # noqa: E402
from swingdesk.fetchers.universe import map_group  # noqa: E402


def _prices(n=300, seed=1, drift=0.001, sym="AAA"):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]]
    h, l = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
    d = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"symbol": sym, "date": d, "o": o, "h": h, "l": l, "c": c, "v": 1e6, "turnover": c * 1e6,
                         "trades": 5000.0, "deliv_pct": 50.0, "deliv_qty": 5e5, "prev_c": np.r_[np.nan, c[:-1]]})


def test_sma_and_wilder_atr():
    p = _prices()
    ind = indicators.frame_indicators(p)
    assert ind["sma50"].iloc[-1] == pytest.approx(p["c"].tail(50).mean())
    assert ind["sma200"].iloc[198] != ind["sma200"].iloc[198]  # NaN before 200 bars (no partial windows)
    tr = pd.concat([p["h"] - p["l"], (p["h"] - p["prev_c"]).abs(), (p["l"] - p["prev_c"]).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    assert ind["atr14"].iloc[-1] == pytest.approx(atr.iloc[-1])


def test_rvol_excludes_today_and_no_lookahead():
    p = _prices()
    p.loc[p.index[-1], "v"] = 5e6
    ind = indicators.frame_indicators(p)
    assert ind["rvol"].iloc[-1] == pytest.approx(5.0)
    # computing on a truncated history gives identical values for earlier dates (no look-ahead)
    ind_short = indicators.frame_indicators(p.iloc[:250])
    pd.testing.assert_series_equal(ind["sma50"].iloc[:250].reset_index(drop=True), ind_short["sma50"].reset_index(drop=True))


def test_rs_score_rescales_short_history():
    df = pd.DataFrame({"ret_63": [0.1, 0.1], "ret_126": [0.2, 0.2], "ret_189": [0.3, np.nan], "ret_252": [0.4, np.nan],
                       "n_hist": [300, 150]})
    s = rs.rs_score(df)
    assert s.iloc[0] == pytest.approx(2 * 0.1 + 0.2 + 0.3 + 0.4)
    assert s.iloc[1] == pytest.approx((2 * 0.1 + 0.2) / 3 * 5)


def test_rs_rating_range_and_order():
    scores = np.linspace(-1, 1, 101)
    r = rs._rate(scores, scores)
    assert r.min() >= 1 and r.max() <= 99 and np.all(np.diff(r) >= 0)


def test_state_thresholds():
    assert regime.state_for(80) == "GREEN" and regime.state_for(60) == "YELLOW"
    assert regime.state_for(40) == "ORANGE" and regime.state_for(10) == "RED"


def test_position_sizing_caps():
    s = risk.size_position(1_000_000, 100, 95, 1.0)
    assert s.risk_amount == 10_000 and s.qty_risk == 2000 and s.qty == 2000
    s = risk.size_position(1_000_000, 100, 95, 0.5)
    assert s.qty == 1000
    s = risk.size_position(1_000_000, 100, 99.5, 1.0)          # tiny stop -> position cap 20%
    assert s.qty == 2000 and s.limiting == "position cap"
    s = risk.size_position(1_000_000, 100, 95, 1.0, avg_volume_20d=50_000)  # 1% of ADV = 500
    assert s.qty == 500 and s.limiting == "liquidity cap"


def test_zigzag_contractions():
    h = np.array([10, 12, 14, 13, 11, 12, 13.5, 12.8, 12.2, 13.2, 13.0, 12.8, 13.1])
    piv = zigzag(h, h, 0.05)
    kinds = [p[2] for p in piv]
    assert kinds[0] == "L" and "H" in kinds and kinds.count("H") >= 2


def test_oi_matrix():
    s = classify_oi(pd.Series([1, -1, 1, -1, 1.0]), pd.Series([6, 6, -6, -6, 1.0]), 5)
    assert list(s[:4]) == ["LONG BUILD-UP", "SHORT BUILD-UP", "SHORT COVERING", "LONG UNWINDING"] and pd.isna(s.iloc[4])


def test_sector_mapping():
    assert map_group("Financial Services", "HDFC Bank Ltd") == "Banks"
    assert map_group("Capital Goods", "Bharat Dynamics Ltd") == "Defence"
    assert map_group(float("nan"), None) is None
    assert map_group("Specialty Chemicals", "X Ltd") == "Chemicals"


def test_bhavcopy_holiday_copy_is_skipped():
    from datetime import date

    from swingdesk.fetchers import bhavcopy
    body = (b"SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, "
            b"TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
            b"ABC, EQ, 01-Oct-2026, 100, 101, 105, 99, 104, 104, 102, 1000, 1.02, 50, 500, 50.00\n")
    assert len(bhavcopy.parse(body, date(2026, 10, 1))) == 1
    with pytest.raises(bhavcopy.HolidayCopy):
        bhavcopy.parse(body, date(2026, 10, 2))   # NSE re-serves 1 Oct data on the 2 Oct holiday


def test_corporate_action_subjects():
    from swingdesk.fetchers.corp_actions import parse_subject
    assert parse_subject("Bonus 1:1") == pytest.approx(0.5)
    assert parse_subject("Bonus 1:2") == pytest.approx(2 / 3)
    assert parse_subject("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 1/- Per Share") == pytest.approx(0.1)
    assert parse_subject("Bonus 3:1 / Face Value Split From Rs 2 To Rs 1") == pytest.approx(0.125)
    assert parse_subject("Consolidation of shares From Rs 1 To Rs 10") == pytest.approx(10)
    assert parse_subject("Dividend - Rs 5 Per Share") is None
