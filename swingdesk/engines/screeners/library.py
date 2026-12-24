"""Vectorised screeners S1-S4, S6-S10, S12, S13, S20 (Part 6). Each takes the feature panel rows for the
target dates and returns hits in the standard shape (see base.emit)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...core import config
from .base import S, clip01, common_ok, emit, not_extended, stage2


def _stop_rule(pivot: pd.Series, low: pd.Series, atr: pd.Series) -> pd.Series:
    """Tighter of (structure low, pivot - k*ATR) but never within 1 ATR of the pivot."""
    k = float(config.get("risk.atr_stop_mult", 1.5))
    stop = np.maximum(low, pivot - k * atr)
    return pd.Series(np.where(pivot - stop < atr, pivot - atr, stop), index=pivot.index)


def s1_momentum_leader(D: pd.DataFrame, dates) -> pd.DataFrame:
    exact = (D["c"] > config.get("liquidity.min_price")) & (D["vol_sma10"] > S("s1_min_vol10")) \
        & (D["ret_63"] * 100 > S("s1_min_ret63_pct"))
    if S("s1_mode") == "exact":
        m = exact
    else:
        # turnover floor (common_ok) replaces raw volume; the 200K rule stays via liquidity.use_volume_floor
        m = ((D["c"] > config.get("liquidity.min_price")) & (D["ret_63"] * 100 > S("s1_min_ret63_pct"))
             & common_ok(D) & (D["rs_rating"] >= S("s1_min_rs")) & (D["c"] > D["sma50"]) & not_extended(D))
    stage = np.where(D["stage"] == 2, "Stage 2", "Stage " + D["stage"].fillna(1).astype(int).astype(str))
    return emit(D, m, "MOMENTUM", pivot=D["high_52w"], stop=D["ema21"],
                pq=clip01(D["ret_63"] / 1.0), vq=clip01((D["deliv_ratio"].fillna(1) - 0.7) / 1.0),
                details={"ret_63_pct": D["ret_63"] * 100, "rs_chg_21": D["rs_chg_21"], "sig50": D["sig50"],
                         "stage": pd.Series(stage, index=D.index)})


def s2_recovery_breakout(D: pd.DataFrame, dates) -> pd.DataFrame:
    new_high = D["c"] >= D["hh21_prev"]
    if S("s2_mode") == "exact":
        m = (D["c"] > config.get("liquidity.min_price")) & (D["vol_sma30"] > 200_000) & new_high
        return emit(D, m, "RECOVERY", pivot=D["hh21_prev"], stop=D["ll20_prev"], pq=0.5, vq=clip01(D["rvol"] / 3))
    dd = 1 - D["pw_min"] / D["pw_max"]
    down = ((dd * 100 >= S("s2_prior_drawdown_pct")) & (D["c_lag21"] < D["pw_max"] * 0.9)) | (D["pw_below50"] >= S("s2_below50_share"))
    base = dd * 100 <= S("s2_base_range_pct")
    m = (new_high & (down | base) & (D["rvol"] >= S("s2_min_rvol")) & (D["cpos"] >= S("s2_close_pos"))
         & (D["c"] <= D["sma50"] * (1 + S("s2_max_above_sma50_pct") / 100)) & (D["sig21"].fillna(0) <= 2)
         & (D["rs_chg_21"] > 0) & (D["rs_rating"] >= S("s2_min_rs")) & common_ok(D))
    tag = pd.Series(np.where(down, "FROM DOWNPHASE", "FROM BASE"), index=D.index)
    vq = clip01(D["rvol"] / 4) * 0.6 + clip01((D["deliv_ratio"].fillna(1) - 0.8) / 1.5) * 0.4
    pq = clip01(D["cpos"]) * 0.5 + clip01(D["rs_chg_21"].fillna(0) / 30) * 0.5
    return emit(D, m, tag, pivot=D["hh21_prev"], stop=_stop_rule(D["c"], D["ll20_prev"], D["atr14"]), pq=pq, vq=vq,
                details={"prior_phase": tag, "drawdown_pct": dd * 100, "rvol": D["rvol"], "rs_chg_21": D["rs_chg_21"]})


def s3_conditions(D: pd.DataFrame, improved: bool) -> dict[str, pd.Series]:
    """The 11 Chartink-style tests, each kept separate (improved replaces the 1M-share volume tests)."""
    c = {
        "1 close>=30": D["c"] >= config.get("liquidity.min_price"),
        "2 close>=75% 52wH": D["c"] >= 0.75 * D["high_52w"],
        "3 close>=1.5x 52wL": D["c"] >= 1.5 * D["low_52w"],
        "4 sma200>=sma200[69]": D["sma200"] >= D["sma200_lag69"],
        "5 close>=sma50": D["c"] >= D["sma50"],
        "6 sma50>=sma200": D["sma50"] >= D["sma200"],
        "7 6M high in 126d": D["hh126_flag_n126"] >= 1,
        "8 two 5% days /50": D["big5_day_n50"] >= 2,
        "9 two 1M-vol days /50": D["vol1m_day_n50"] >= 2,
        "10 one 1M-vol day /21": D["vol1m_day_n21"] >= 1,
        "11 one 5% day /21": D["big5_day_n21"] >= 1,
    }
    if improved:
        c["9 two 1M-vol days /50"] = D["big_vol_day_n50"] >= 2
        c["10 one 1M-vol day /21"] = D["big_vol_day_n21"] >= 1
        if S("s3_same_session"):
            c["8 two 5% days /50"] = D["big5_on_vol_n50"] >= 2
            c["11 one 5% day /21"] = D["big5_on_vol_n21"] >= 1
    return {k: v.fillna(False) for k, v in c.items()}


def s3_momentum_scanner(D: pd.DataFrame, dates) -> pd.DataFrame:
    improved = S("s3_mode") == "improved"
    conds = s3_conditions(D, improved)
    m = pd.Series(True, index=D.index)
    for v in conds.values():
        m &= v
    if improved:
        m &= (D["rs_rating"] >= S("s3_min_rs")) & not_extended(D) & common_ok(D)
    tight = (D["hh10"] - D["ll10"]) / D["c"]
    return emit(D, m, "MOMENTUM", pivot=D["hh10"], stop=D["ll10"], pq=clip01(1 - tight / 0.2),
                vq=clip01(D["big5_day_n21"] / 3),
                details={"tight10_pct": tight * 100, "big_days_50": D["big5_day_n50"], "rs": D["rs_rating"]})


def s4_stage2(D: pd.DataFrame, dates) -> pd.DataFrame:
    m = stage2(D, S("s4_min_rs")) & common_ok(D)
    order = ((D["ema10"] > D["ema21"]).astype(int) + (D["ema21"] > D["sma50"]).astype(int) + (D["sma50"] > D["sma200"]).astype(int)) / 3
    return emit(D, m, "STAGE 2", pivot=D["high_52w"], stop=D["sma50"], pq=order,
                vq=clip01((D["deliv_ratio"].fillna(1) - 0.7) / 1.0),
                details={"from_high_pct": (D["c"] / D["high_52w"] - 1) * 100, "above_low_pct": (D["c"] / D["low_52w"] - 1) * 100})


def s6_pocket_pivot(D: pd.DataFrame, dates) -> pd.DataFrame:
    sp = S("s6_support_pct") / 100
    near = ((D["l"] / D["ema10"] - 1).abs() <= sp) | ((D["l"] / D["sma50"] - 1).abs() <= sp)
    trend_ok = stage2(D) | ((D["c"] > D["sma50"]) & (D["rs_rating"] >= S("s6_min_rs")))
    m = (D["up_day"] & (D["v"] > D["maxdownvol10"]) & (D["rvol"] >= 1.0) & (D["c"] > D["ema10"]) & near
         & (D["sig21"].fillna(0) < S("s6_max_sig21")) & trend_ok & common_ok(D))
    tag = pd.Series(np.where(D["c"] >= 0.85 * D["high_52w"], "IN BASE", "OFF LOWS"), index=D.index)
    vr = D["v"] / D["maxdownvol10"].replace(0, np.nan)
    prox = 1 - (D["l"] / D["ema10"] - 1).abs() / max(sp, 1e-9)
    return emit(D, m, "PPIVOT " + tag, pivot=D["h"], stop=_stop_rule(D["h"], D["ll5"], D["atr14"]),
                pq=clip01(prox), vq=clip01((vr - 1) / 2),
                details={"vol_vs_maxdown": vr, "tag": tag, "rvol": D["rvol"]})


def s7_breakout(D: pd.DataFrame, dates) -> pd.DataFrame:
    m = ((D["c"] > D["base_pivot"]) & (D["rvol"] >= S("s7_min_rvol")) & (D["cpos"] >= S("s7_close_pos"))
         & (D["rs_rating"] >= S("s7_min_rs")) & common_ok(D))
    gap = D["o"] > D["base_pivot"]
    depth = (D["base_pivot"] - D["base_low"]) / D["base_pivot"]
    return emit(D, m, pd.Series(np.where(gap, "BREAKOUT GAP", "BREAKOUT"), index=D.index),
                pivot=D["base_pivot"], stop=_stop_rule(D["base_pivot"], D["base_low"], D["atr14"]),
                pq=clip01(1 - depth / 0.35), vq=clip01((D["rvol"] - 1) / 3),
                details={"gap_up": gap, "base_depth_pct": depth * 100, "rvol": D["rvol"], "close_pos": D["cpos"]})


def s8_extension(D: pd.DataFrame, dates) -> pd.DataFrame:
    m = (D["up_heat"] >= config.get("extension.heat_warm")) & (D["turnover_sma20"] >= config.get("liquidity.min_turnover_20d_cr") * 1e7)
    flag = np.select([D["sig50"] >= 3, (D["sig10"] >= 2) & (D["sig21"] >= 2) & (D["sig50"] >= 2), D["sig50"] >= 2],
                     ["EXIT CANDIDATE", "RUBBER BAND", "TIGHTEN STOP"], "")
    return emit(D, m, D["heat_label"], pivot=None, stop=D["ema21"], pq=clip01(D["composite"] / 3), vq=0.5,
                details={"sig10": D["sig10"], "sig21": D["sig21"], "sig50": D["sig50"], "sig200": D["sig200"],
                         "heat": D["heat_label"], "up_heat": D["up_heat"], "flag": pd.Series(flag, index=D.index),
                         "days_since_ema21": D["days_since_ema21"], "sig21_rising": D["sig21_up"]})


def s9_short_watch(D: pd.DataFrame, dates) -> pd.DataFrame:
    liquid = (D["turnover_sma20"] >= S("s9_min_turnover_cr") * 1e7) & (D["atr_pct"] >= S("s9_min_atr_pct"))
    rng = (D["h"] - D["l"]).replace(0, np.nan)
    wick = (D["h"] - np.maximum(D["o"], D["c"])) / rng
    climax = (D["sig21"] >= 2) & (D["sig50"] >= 2) & (wick >= 0.5) & (D["cpos"] <= 0.4) & (D["rvol"] >= 1.5)
    failed = D["last_brk_pivot_prev"].notna() & (D["c"] < D["last_brk_pivot_prev"]) & (D["rvol"] >= 1.0)
    brk = (D["stage"].isin([3, 4]) & (D["rs_rating"] < S("s9_max_rs")) & (D["c"] < D["sma50"]) & (D["c"] < D["ll20_prev"])
           & D["quadrant"].isin(["Lagging", "Weakening"]))
    reason = pd.Series(np.select([climax, failed, brk], ["CLIMAX", "FAILED BREAKOUT", "BREAKDOWN"], ""), index=D.index)
    m = liquid & (climax | failed | brk)
    fno = pd.Series(np.where(D["is_fno"], "F&O", "CASH"), index=D.index)
    return emit(D, m, "SHORT " + reason, pivot=D["l"], stop=D["h"], pq=clip01(wick.fillna(0)) * 0.5 + 0.3,
                vq=clip01(D["rvol"] / 3),
                details={"reason": reason, "key_level_prev_high": D["h"], "atr": D["atr14"], "atr_pct": D["atr_pct"],
                         "fno": fno, "note": "confirm broker allows intraday short"})


def s10_mean_reversion(D: pd.DataFrame, dates) -> pd.DataFrame:
    mid = (D["high_52w"] + D["low_52w"]) / 2
    loc = ((D["c"] / mid - 1).abs() <= 0.10) | (D["c"] > D["sma200"])
    rev = (D["c"] > D["o"]) & (D["c"] > D["prev_c"]) & (D["rvol"] >= S("s10_min_rvol"))
    m = (D["sig50"] <= S("s10_max_sig50")) & loc & (D["rs_rating"] >= S("s10_min_rs")) & rev & common_ok(D)
    return emit(D, m, "MEAN REV (counter-trend)", pivot=D["h"], stop=D["l"], pq=clip01(-D["sig50"] / 4),
                vq=clip01(D["rvol"] / 3), details={"sig50": D["sig50"], "size": "half risk"})


def s20_inside_bar(D: pd.DataFrame, dates) -> pd.DataFrame:
    """Bullish inside-day continuation in a liquid Stage 2 leader.

    Entry is a buy-stop above the inside candle high; the initial structural stop is below its low.
    Previous-bar comparisons are grouped by symbol, so no cross-symbol or future data is used.
    """
    prev_low = D["l_prev"]
    parent_range = (D["h_prev"] - prev_low).replace(0, np.nan)
    inside_range = D["h"] - D["l"]
    range_ratio = inside_range / parent_range
    inside = (D["h"] < D["h_prev"]) & (D["l"] > prev_low)
    trend = (D["c"] > D["sma50"]) & (D["sma50"] > D["sma200"]) & (D["sma200"] > D["sma200_lag"])
    m = (inside & trend & (range_ratio <= S("s20_max_range_ratio"))
         & (D["rs_rating"] >= S("s20_min_rs")) & (D["c"] >= D["ema21"]) & common_ok(D))
    close_in_range = D["cpos"].fillna(0.5)
    return emit(D, m, "INSIDE BAR CONTINUATION", pivot=D["h"], stop=D["l"] - 0.25 * D["atr14"],
                pq=clip01(1 - range_ratio) * 0.7 + close_in_range * 0.3,
                vq=clip01(1.25 - D["rvol"].fillna(1)),
                details={"inside_range_pct": inside_range / D["c"] * 100,
                         "parent_range_pct": parent_range / D["c"] * 100,
                         "range_ratio": range_ratio, "rvol": D["rvol"],
                         "parent_high": D["h_prev"], "parent_low": prev_low})


def s12_ema20_base(D: pd.DataFrame, dates) -> pd.DataFrame:
    trend_ok = stage2(D) | ((D["c"] > D["sma50"]) & (D["rs_rating"] >= S("s12_min_rs")))
    rng10 = (D["hh10"] - D["ll10"]) / D["c"]
    m = (trend_ok & (D["ema20_above_n15"] / 15 >= S("s12_above_share"))
         & ((D["c"] / D["ema20"] - 1).abs() * 100 <= S("s12_near_ema_pct"))
         & (rng10 * 100 <= S("s12_max_range_pct")) & ((D["hh5"] - D["ll5"]) < D["range5_prev"])
         & (D["vol5"] <= 0.8 * D["vol_sma50"]) & common_ok(D))
    stop = pd.Series(np.where(D["sma50"] < D["c"], np.maximum(D["ll10"], D["sma50"]), D["ll10"]), index=D.index)
    return emit(D, m, "20EMA BASE", pivot=D["hh10"], stop=stop, pq=clip01(1 - rng10 / 0.12),
                vq=clip01(1 - D["vol5"] / D["vol_sma50"]),
                details={"range10_pct": rng10 * 100, "dryup": D["vol5"] / D["vol_sma50"]})


def s14_breakout_retest(D: pd.DataFrame, dates) -> pd.DataFrame:
    """Confirmed pullback: a volume breakout 3-15 bars ago, a pull back to the breakout zone that held,
    and a bullish reversal candle (hammer or engulfing) closing there. Nothing else qualifies.

    pivot = reversal-candle high (the buy-stop trigger); stop = candle low minus an ATR buffer.
    """
    piv, bs = D["retest_pivot"], D["bars_since_brk"]
    in_window = bs.between(S("s14_min_days"), S("s14_max_days"))
    ran_up = D["hh15_prev"] >= piv * (1 + S("s14_min_run_pct") / 100)  # it really left the zone before coming back
    touched = (D["l"] <= piv * (1 + S("s14_zone_above_pct") / 100)) & (D["l"] >= piv * (1 - S("s14_zone_below_pct") / 100))
    held = (D["c"] >= piv * (1 - S("s14_close_below_pct") / 100)) & (D["minc5"] >= piv * (1 - S("s14_fail_pct") / 100))
    rng = (D["h"] - D["l"]).replace(0, np.nan)
    wick = (np.minimum(D["o"], D["c"]) - D["l"]) / rng
    hammer = (wick >= 0.5) & (D["cpos"] >= 0.6) & (D["c"] >= D["o"])
    engulf = (D["c"] > D["o"]) & (D["o_prev"] > D["prev_c"]) & (D["c"] >= D["o_prev"]) & (D["o"] <= D["prev_c"])
    quiet = D["vol5"] <= S("s14_max_vol5_ratio") * D["vol_sma50"]
    trend = (D["c"] > D["sma50"]) & (D["rs_rating"] >= S("s14_min_rs"))
    m = piv.notna() & in_window & ran_up & touched & held & (hammer | engulf) & quiet & trend & common_ok(D)
    dist = (D["c"] / piv - 1) * 100
    kind = pd.Series(np.where(engulf, "ENGULFING", "HAMMER"), index=D.index)
    return emit(D, m, "BREAKOUT RETEST " + kind, pivot=D["h"],
                stop=D["l"] - S("s14_stop_atr_buf") * D["atr14"],
                pq=clip01(1 - dist.abs() / 5), vq=clip01(1 - D["vol5"] / D["vol_sma50"]),
                details={"breakout_pivot": piv, "days_since_breakout": bs, "dist_from_pivot_pct": dist,
                         "swing_high": D["hh15_prev"], "candle": kind, "dryup": D["vol5"] / D["vol_sma50"],
                         "rvol": D["rvol"]})


def s13_episodic_pivot(D: pd.DataFrame, dates, earnings: pd.DataFrame | None = None) -> pd.DataFrame:
    gap = D["o"] - D["prev_c"]
    m = ((D["gap_pct"] >= S("s13_min_gap_pct")) & ((D["c"] - D["prev_c"]) >= 0.5 * gap) & (D["rvol"] >= S("s13_min_rvol"))
         & (D["turnover"] >= S("s13_min_turnover_cr") * 1e7) & (D["ret_60"].fillna(0) * 100 <= S("s13_max_prior_run_pct"))
         & (D["c"] >= config.get("liquidity.min_price")))
    cat = pd.Series("NEWS?", index=D.index)
    if earnings is not None and not earnings.empty and m.any():
        e = earnings.rename(columns={"date": "edate"})
        hits = D.loc[m, ["symbol", "date"]].reset_index().merge(e, on="symbol", how="left")
        hits = hits[(hits["edate"] <= hits["date"]) & (hits["edate"] >= hits["date"] - pd.Timedelta(days=4))]
        cat.loc[hits["index"].unique()] = "RESULTS"
    return emit(D, m, "EP " + cat, pivot=D["h"], stop=D["l"], pq=clip01(D["gap_pct"] / 15), vq=clip01(D["rvol"] / 8),
                details={"gap_pct": D["gap_pct"], "rvol": D["rvol"], "catalyst": cat, "cap": D["cap_bucket"]})
