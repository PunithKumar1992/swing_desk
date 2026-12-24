"""Trade Ideas - a beginner-friendly page: today's best rule-based long setups, each with a plain-English reason
and a complete plan (entry, stop loss, two targets, share quantity, money at risk, history of the setup).

It only reads what the screeners already computed; it changes nothing in the rest of the app.
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swingdesk.core import config, db
from swingdesk.engines import backtest, risk, scoring
from ui import charts, components as ui, data, shell
from ui.theme import C, STATE_COLOR

# Setups shown with a buy point and stop. Counter-trend mean reversion is separately release-gated below.
SETUPS = {
    "S7": ("Breakout", "next_open"), "S5": ("Tight base (VCP)", "trigger"), "S6": ("Pocket pivot", "next_open"),
    "S12": ("Pullback to 20-day average", "trigger"), "S2": ("Recovery breakout", "next_open"),
    "S11": ("IPO base", "trigger"), "S13": ("Episodic pivot (gap-up)", "next_open"),
    "S10": ("Mean-reversion bounce", "trigger"), "S20": ("Inside-bar continuation", "trigger"),
}
TRIGGERED = {"S7", "S6", "S2", "S13"}  # the signal itself is the buy trigger
# Pullback tab: only a CONFIRMED retest (breakout -> pullback to the zone -> reversal candle). Entry is a buy-stop just above
# the reversal candle's high, stop just below its low (the same rules the backtest uses, entry mode "order_plan").
PULLBACK_SETUPS = {"S14": ("Breakout retest", "order_plan")}
PB_MAX_STOP_PCT = 8.0   # backtest: stops wider than 8% were the worst bucket for retests
# Plan parameters, chosen from a backtest of every stored signal (~9,000 trades, stable in both halves of the year):
# tight stops (<4%) were the worst bucket (-1.5R under 2%); a 2.5-3x ATR stop beat the old 1.5x stop by ~0.2R;
# RS >= 85 beat RS 60-80; Pocket pivot / Episodic pivot lost the most.
MIN_RS = 85
EXPERIMENTAL_SETUPS = {"S6", "S10", "S13", "S20"}  # new/counter-trend ideas stay separated pending setup-specific evidence
STOP_ATR = 2.5          # minimum stop distance in ATRs
MIN_STOP_PCT = 4.0      # never closer than this: ordinary daily noise would stop it out
MAX_STOP_PCT = 12.0
T1_R, T2_R = 1.5, 3.0   # sell half at T1 and move the stop to break-even; trail the rest
CHASE_PCT = 1.0         # do not pay more than this above the buy price
MIN_PROVEN_TRADES = 100  # beginner-facing TRADE verdicts need a substantial sample
VERDICT_COLOR = {"TRADE": C["green"], "PAPER": C["yellow"], "NO TRADE": C["red"]}
MARKET_TEXT = {
    "GREEN": ("Market is healthy", "Good time for new trades. Use your normal position size."),
    "YELLOW": ("Market is mixed", "Be selective: take only the strongest ideas and use half size (the app already halves the quantity)."),
    "ORANGE": ("Market is weak", "Be careful: the app uses one-quarter size. Prefer pullback setups and keep stops tight. Taking no trade is fine too."),
    "RED": ("Market is falling", "The rules say: do not open new buy trades now. Use these ideas only to learn and to build a watchlist for when the market turns."),
}


def _tick(x: float, up: bool) -> float:
    """Round to NSE's 0.05 tick (entries round up, stops round down)."""
    f = math.ceil if up else math.floor
    return round(f(x / 0.05) * 0.05, 2)


def _reason(sid: str, d: dict, r: pd.Series) -> str:
    rvol = d.get("rvol") or r.get("rvol")
    rv = f"{rvol:.1f}x normal" if isinstance(rvol, (int, float)) and not pd.isna(rvol) else "higher than normal"
    text = {
        "S7": f"Closed above its base on {rv} volume — big buyers stepped in and the stock broke out of a resting zone.",
        "S5": f"Price swings kept getting smaller ({d.get('contractions', 'several')} % pullbacks) while volume dried up. "
              "Sellers look exhausted; a move above the pivot often starts the next leg up.",
        "S6": "An up-day whose volume beat every down-day of the last 10 sessions, while sitting near support. "
              "This is an early, low-risk entry inside an existing uptrend.",
        "S12": "A strong stock pulled back calmly to its 20-day average with a tight range and quiet volume — "
               "a common spot where buyers return.",
        "S2": f"Made a new 1-month high {('after a ' + str(d.get('prior_phase', '')).lower().replace('from ', '') + ' phase') if d.get('prior_phase') else ''} "
              f"on {rv} volume — the stock is waking up.",
        "S11": f"A recent IPO resting {d.get('base_bars', 'some')} days under its post-listing high. Breakouts from a first base can run far.",
        "S13": f"Opened {d.get('gap_pct', 0):.1f}% higher on {rv} volume ({d.get('catalyst', 'news')}) — a strong surprise that "
               "big investors are reacting to.",
        "S10": f"A sharp pullback ({abs(d.get('sig50', 0)):.1f} ATR below its 50-day average) produced a bullish, above-normal-volume reversal. "
               "This is a counter-trend bounce idea; it still needs a break above the reversal candle and can fail.",
        "S20": f"Today's candle stayed inside the prior day's range and contracted to {d.get('range_ratio', 0):.0%} of that range. "
               "The stock remains in a strong trend; wait for price to clear the inside candle high.",
    }.get(sid, "Matches a rule-based setup.")
    return text


def _trend_line(r: pd.Series) -> str:
    rs = r.get("rs_rating")
    parts = []
    if pd.notna(rs):
        parts.append(f"Stronger than <b>{rs:.0f}%</b> of NSE stocks over the last year (RS {rs:.0f})")
    if r.get("stage") == 2:
        parts.append("in a confirmed uptrend (Stage 2)")
    q = r.get("quadrant")
    if isinstance(q, str):
        parts.append(f"sector <b>{ui.esc(r.get('sector'))}</b> is {q.lower()}")
    return " · ".join(parts)


@st.cache_data(ttl=6 * 3600, show_spinner="Checking how each setup performed in the past…")
def _setup_history(_stamp: float) -> dict:
    """Backtest each setup over the stored screener history (cached; re-runs after each data update)."""
    out = {}
    with db.market(read_only=True) as con:
        for sid, (_, entry) in SETUPS.items():
            try:
                res = backtest.run(con, backtest.BTParams(screen_id=sid, entry=entry, trail="ema21", time_stop=15, r_target=3,
                                                          max_open=10, regime_gate=True), calibrate=False)
                stt = res.get("stats") or {}
                ci_lo, ci_hi = stt.get("expectancy_ci90_cluster_lo"), stt.get("expectancy_ci90_cluster_hi")
                out[sid] = {"trades": stt.get("trades", 0), "win": stt.get("win_rate"), "exp": stt.get("expectancy_r"),
                            "pf": stt.get("profit_factor"), "ci_lo": ci_lo, "ci_hi": ci_hi, "range": res.get("range")}
            except Exception:  # noqa: BLE001 - history is a nice-to-have
                out[sid] = {"trades": 0}
        for sid, (_, entry) in PULLBACK_SETUPS.items():
            try:
                last = con.execute("SELECT max(date) FROM screen_results WHERE screen_id = ?", [sid]).fetchall()[0][0]
                if last is None:
                    out[sid] = {"trades": 0}
                    continue
                start = (pd.Timestamp(last) - pd.DateOffset(years=1)).date()
                kw = dict(screen_id=sid, entry=entry, trail="ema10", time_stop=25, r_target=0, max_open=10, regime_gate=True,
                          extra={"stop_atr_buf": float(config.get("screens.s14_stop_atr_buf", 0.5))})
                recent = backtest.run(con, backtest.BTParams(start=start, **kw), calibrate=False)
                full = backtest.run(con, backtest.BTParams(**kw), calibrate=False)
                a, b = recent.get("stats") or {}, full.get("stats") or {}
                ci_lo, ci_hi = a.get("expectancy_ci90_cluster_lo"), a.get("expectancy_ci90_cluster_hi")
                blo, bhi = b.get("expectancy_ci90_cluster_lo"), b.get("expectancy_ci90_cluster_hi")
                out[sid] = {"trades": a.get("trades", 0), "win": a.get("win_rate"), "exp": a.get("expectancy_r"),
                            "pf": a.get("profit_factor"), "ci_lo": ci_lo, "ci_hi": ci_hi,
                            "range": [str(start), str(pd.Timestamp(last).date())],
                            "long": {"trades": b.get("trades", 0), "win": b.get("win_rate"), "exp": b.get("expectancy_r"),
                                     "pf": b.get("profit_factor"), "ci_lo": blo, "ci_hi": bhi, "range": full.get("range")}}
            except Exception:  # noqa: BLE001
                out[sid] = {"trades": 0}
    return out


_SKIP_BUCKETS = ("results soon", "trap / low quality", "not Stage 2", "lagging sector", "over-extended",
                 "stop too far", "entry too far", "weak / illiquid", "already ran up")


def _new_skipped() -> dict[str, int]:
    return {k: 0 for k in _SKIP_BUCKETS}


def _record_block(skipped: dict[str, int], blocked: list[dict], r, setup_name: str, bucket: str, detail: str) -> None:
    skipped[bucket] = skipped.get(bucket, 0) + 1
    blocked.append({
        "symbol": r.symbol, "setup": setup_name, "close": float(r.c),
        "rs": float(r.rs_rating) if pd.notna(r.rs_rating) else None,
        "sector": r.sector if isinstance(r.sector, str) and r.sector else "–",
        "quadrant": r.quadrant if isinstance(r.quadrant, str) and r.quadrant else "–",
        "gate_reason": bucket, "detail": detail,
    })


def _check_release_gate(r, day) -> tuple[str, str] | None:
    days_to = (len(pd.bdate_range(pd.Timestamp(day), pd.Timestamp(r.nxt))) - 1) if pd.notna(r.nxt) else None
    atr = float(r.atr14) if pd.notna(r.atr14) and r.atr14 else None
    ext = (float(r.c) - float(r.ema21)) / atr if pd.notna(r.ema21) and atr else None
    meanrev = getattr(r, "screen_id", "") == "S10"
    return scoring.release_gate(
        liquid=bool(r.liquid), rs_rating=r.rs_rating,
        # A mean-reversion setup may sit below its 50-day average, but must hold above the 200-day average.
        stage=(2 if meanrev and float(r.c) >= float(r.sma200) else 4) if meanrev else getattr(r, "stage", None),
        quadrant=r.quadrant, ext_atr=ext, days_to_results=days_to,
        trap_flags=getattr(r, "trap_flags", None), pullback_grade=getattr(r, "pullback_grade", None),
        min_rs=max(float(config.get("screens.s10_min_rs", 40)), 55) if meanrev else MIN_RS,
    )


def _build_breakout_with_gate(day, capital: float, risk_pct: float, mult: float) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    df = data.q("""
        SELECT s.screen_id, s.symbol, s.score, s.setup, s."pivot" AS piv, s.stop, s.details_json,
               a.c, a.prev_c, i.atr14, i.ema21, i.sma200, i.rvol, i.sig50, i.stage, i.liquid, i.vol_sma20, i.turnover_sma20,
               r.rs_rating, u.name, u.sector, u.cap_bucket, u.is_fno, sd.quadrant,
               q.trap_flags, q.pullback_grade
        FROM screen_results s JOIN prices_adj a USING (symbol, date) JOIN indicators i USING (symbol, date)
        LEFT JOIN rs_daily r USING (symbol, date) LEFT JOIN universe u USING (symbol)
        LEFT JOIN sector_daily sd ON sd.sector = u.sector AND sd.date = s.date
        LEFT JOIN stock_quality q ON q.symbol = s.symbol AND q.date = s.date
        WHERE s.date = ? AND list_contains(?, s.screen_id)""", day, list(SETUPS))
    skipped = _new_skipped()
    if df.empty:
        return df, skipped, pd.DataFrame()
    earn = data.q("SELECT symbol, min(date) nxt FROM earnings_calendar WHERE date >= ? GROUP BY 1", day)
    df = df.merge(earn, on="symbol", how="left")
    rows, blocked = [], []
    for r in df.itertuples():
        det = data.details(r.details_json)
        setup_name = SETUPS[r.screen_id][0]
        gate_hit = _check_release_gate(r, day)
        if gate_hit is not None:
            _record_block(skipped, blocked, r, setup_name, *gate_hit)
            continue
        c, atr = float(r.c), float(r.atr14) if pd.notna(r.atr14) else float(r.c) * 0.03
        pivot = float(r.piv) if pd.notna(r.piv) else None
        # signal-day setups are triggered by today's close; base setups wait for the pivot to be crossed
        needs_breakout = r.screen_id in {"S10", "S20"}
        ready = r.screen_id in TRIGGERED or pivot is None or (not needs_breakout and c >= pivot * 0.995)
        if ready:
            if pivot and r.screen_id not in TRIGGERED and c > pivot * 1.05:
                _record_block(skipped, blocked, r, setup_name, "already ran up", f"{(c / pivot - 1) * 100:+.1f}% above pivot")
                continue
            entry = _tick(c, True)
        else:
            entry = _tick(pivot * 1.002, True)
            if (entry / c - 1) * 100 > 8:
                _record_block(skipped, blocked, r, setup_name, "entry too far", f"{(entry / c - 1) * 100:.1f}% to pivot")
                continue
        # structural stop from the screener, but never tighter than 2.5 ATR or 4% (the backtest shows tight stops just donate money)
        stop = float(r.stop) if pd.notna(r.stop) and r.stop < entry else entry
        stop = min(stop, entry - STOP_ATR * atr, entry * (1 - MIN_STOP_PCT / 100))
        stop = _tick(stop, False)
        risk_ps = entry - stop
        risk_pct_trade = risk_ps / entry * 100
        if risk_pct_trade > MAX_STOP_PCT or risk_ps <= 0:
            _record_block(skipped, blocked, r, setup_name, "stop too far", f"{risk_pct_trade:.1f}% risk (> {MAX_STOP_PCT:g}%)")
            continue
        s_now = risk.size_position(capital, entry, stop, mult, r.vol_sma20, risk_pct)
        s_full = risk.size_position(capital, entry, stop, 1.0, r.vol_sma20, risk_pct)
        rows.append({
            "symbol": r.symbol, "name": r.name, "sector": r.sector, "cap": r.cap_bucket, "fno": bool(r.is_fno),
            "screen_id": r.screen_id, "setup_name": setup_name, "score": float(r.score), "ready": ready,
            "close": c, "chg": (c / r.prev_c - 1) * 100 if pd.notna(r.prev_c) and r.prev_c else None,
            "entry": entry, "stop": stop, "t1": _tick(entry + T1_R * risk_ps, True), "t2": _tick(entry + T2_R * risk_ps, True),
            "max_buy": _tick(entry * (1 + CHASE_PCT / 100), False), "atr_pct": atr / c * 100,
            "rvol": float(r.rvol) if pd.notna(r.rvol) else None, "ext_atr": (c - float(r.ema21)) / atr if pd.notna(r.ema21) and atr else None,
            "risk_pct": risk_pct_trade, "to_entry_pct": (entry / c - 1) * 100, "qty": s_now.qty, "qty_full": s_full.qty,
            "limiting": s_now.limiting, "reason": _reason(r.screen_id, det, pd.Series(r._asdict())),
            "trend": _trend_line(pd.Series(r._asdict())), "rs": r.rs_rating, "quadrant": r.quadrant,
            "next_results": r.nxt,
        })
    out = pd.DataFrame(rows)
    blk = pd.DataFrame(blocked).drop_duplicates(["symbol", "gate_reason"]) if blocked else pd.DataFrame()
    if out.empty:
        return out, skipped, blk
    out = out.sort_values(["score", "ready"], ascending=False).drop_duplicates("symbol")  # one plan per stock
    return out.reset_index(drop=True), skipped, blk


def _build(day, capital: float, risk_pct: float, mult: float) -> tuple[pd.DataFrame, dict]:
    out, skipped, _ = _build_breakout_with_gate(day, capital, risk_pct, mult)
    return out, skipped


def _build_pullback_with_gate(day, capital: float, risk_pct: float, mult: float) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Confirmed breakout retests (screener S14) with a buy-stop plan. Same columns as _build, plus kind='pullback'."""
    df = data.q("""
        SELECT s.screen_id, s.symbol, s.score, s.setup, s."pivot" AS piv, s.stop, s.details_json,
               a.c, a.prev_c, i.atr14, i.ema21, i.rvol, i.stage, i.liquid, i.vol_sma20,
               r.rs_rating, u.name, u.sector, u.cap_bucket, u.is_fno, sd.quadrant,
               q.trap_flags, q.pullback_grade
        FROM screen_results s JOIN prices_adj a USING (symbol, date) JOIN indicators i USING (symbol, date)
        LEFT JOIN rs_daily r USING (symbol, date) LEFT JOIN universe u USING (symbol)
        LEFT JOIN sector_daily sd ON sd.sector = u.sector AND sd.date = s.date
        LEFT JOIN stock_quality q ON q.symbol = s.symbol AND q.date = s.date
        WHERE s.date = ? AND s.screen_id = 'S14'""", day)
    skipped = _new_skipped()
    if df.empty:
        return df, skipped, pd.DataFrame()
    earn = data.q("SELECT symbol, min(date) nxt FROM earnings_calendar WHERE date >= ? GROUP BY 1", day)
    df = df.merge(earn, on="symbol", how="left")
    rows, blocked = [], []
    for r in df.itertuples():
        det = data.details(r.details_json)
        gate_hit = _check_release_gate(r, day)
        if gate_hit is not None:
            _record_block(skipped, blocked, r, "Breakout retest", *gate_hit)
            continue
        c = float(r.c)
        entry = _tick(float(r.piv) + 0.05, True)          # buy-stop one tick above the reversal candle's high
        stop = _tick(float(r.stop), False)                # below the candle's low, with an ATR buffer
        risk_ps = entry - stop
        risk_pct_trade = risk_ps / entry * 100 if entry else 0
        if risk_ps <= 0 or risk_pct_trade > PB_MAX_STOP_PCT:
            _record_block(skipped, blocked, r, "Breakout retest", "stop too far", f"{risk_pct_trade:.1f}% risk (> {PB_MAX_STOP_PCT:g}%)")
            continue
        s_now = risk.size_position(capital, entry, stop, mult, r.vol_sma20, risk_pct)
        s_full = risk.size_position(capital, entry, stop, 1.0, r.vol_sma20, risk_pct)
        days, dist = det.get("days_since_breakout"), det.get("dist_from_pivot_pct")
        dry = det.get("dryup")
        candle = str(det.get("candle", "reversal")).lower()
        reason = (f"Broke out {days:.0f} sessions ago above ₹{det.get('breakout_pivot', 0):,.2f}, pulled back to touch that breakout zone "
                  f"on quiet volume{f' ({dry:.0%} of normal)' if dry else ''}, and bounced with {'an' if candle[:1] in 'aeiou' else 'a'} {candle} candle that closed "
                  f"{dist:+.1f}% from the breakout level — buyers defended the old breakout level." if days is not None and dist is not None else
                  "Confirmed retest of a recent breakout zone with a bullish reversal candle.")
        rows.append({
            "symbol": r.symbol, "name": r.name, "sector": r.sector, "cap": r.cap_bucket, "fno": bool(r.is_fno),
            "screen_id": "S14", "setup_name": "Breakout retest", "kind": "pullback", "score": float(r.score), "ready": True,
            "close": c, "chg": (c / r.prev_c - 1) * 100 if pd.notna(r.prev_c) and r.prev_c else None,
            "entry": entry, "stop": stop, "t1": _tick(entry + T1_R * risk_ps, True), "t2": _tick(entry + T2_R * risk_ps, True),
            "max_buy": _tick(entry * (1 + CHASE_PCT / 100), False), "atr_pct": float(r.atr14) / c * 100 if pd.notna(r.atr14) else 3.0,
            "rvol": float(r.rvol) if pd.notna(r.rvol) else None,
            "ext_atr": (c - float(r.ema21)) / float(r.atr14) if pd.notna(r.ema21) and pd.notna(r.atr14) and r.atr14 else None,
            "days_since_brk": days, "dist_pct": dist, "candle": candle, "swing_high": det.get("swing_high"),
            "risk_pct": risk_pct_trade, "to_entry_pct": (entry / c - 1) * 100, "qty": s_now.qty, "qty_full": s_full.qty,
            "limiting": s_now.limiting, "reason": reason, "trend": _trend_line(pd.Series(r._asdict())), "rs": r.rs_rating,
            "quadrant": r.quadrant, "next_results": r.nxt,
        })
    out = pd.DataFrame(rows)
    blk = pd.DataFrame(blocked).drop_duplicates(["symbol", "gate_reason"]) if blocked else pd.DataFrame()
    if out.empty:
        return out, skipped, blk
    return out.sort_values("score", ascending=False).drop_duplicates("symbol").reset_index(drop=True), skipped, blk


def _build_pullback(day, capital: float, risk_pct: float, mult: float) -> tuple[pd.DataFrame, dict]:
    out, skipped, _ = _build_pullback_with_gate(day, capital, risk_pct, mult)
    return out, skipped


def assess(ideas: pd.DataFrame, hist: dict, state: str, validation: dict | None = None) -> pd.DataFrame:
    """Add an honest, rule-based verdict to each idea. Shared by Trade Ideas and the AI debate.

    TRADE      historical edge and robust walk-forward validation, and market allows buying.
    PAPER      no proven edge for this setup: paper-trade it, or use at most a quarter of normal size.
    NO TRADE   market regime RED, or a 90% bootstrap upper bound below zero with at least 100 trades.
    A TRADE idea that has not triggered yet is shown as WAIT-TRIGGER by the card.
    """
    if ideas.empty:
        return ideas
    out = ideas.copy()
    verdict, note, size = [], [], []
    for r in out.itertuples():
        h = hist.get(r.screen_id) or {}
        n, exp = int(h.get("trades") or 0), h.get("exp")
        ci_lo, ci_hi = h.get("ci_lo"), h.get("ci_hi")
        wf = (validation or {}).get(r.screen_id) or {}
        wf_ok = wf.get("verdict") == "ROBUST"
        proven = (n >= MIN_PROVEN_TRADES and exp is not None and exp > 0 and ci_lo is not None and ci_lo > 0
                  and wf_ok)
        if state == "RED":
            v, t, s = "NO TRADE", "Market regime is RED: the rules do not allow new buys.", 0.0
        elif proven:
            v, t, s = "TRADE", f"Positive edge supported by {n} backtest trades (mean {exp:+.2f}R; 90% bootstrap interval {ci_lo:+.2f}R to {ci_hi:+.2f}R).", 1.0
        elif n >= MIN_PROVEN_TRADES and ci_hi is not None and ci_hi < 0:
            v, t, s = "NO TRADE", f"Negative edge supported by {n} backtest trades (mean {exp:+.2f}R; 90% bootstrap interval ends below zero).", 0.0
        else:
            if n < MIN_PROVEN_TRADES:
                why = f"Only {n} backtest trades; at least {MIN_PROVEN_TRADES} are required."
            elif not wf:
                why = "Walk-forward validation has not been run for this setup."
            elif not wf_ok:
                why = f"Walk-forward validation is {wf.get('verdict', 'INSUFFICIENT')} (OOS {wf.get('oos_trades', 0)} trades; {wf.get('oos_exp_r') if wf.get('oos_exp_r') is not None else 'n/a'}R expectancy)."
            elif ci_lo is None or ci_hi is None or ci_lo <= 0:
                why = f"The 90% bootstrap interval ({ci_lo if ci_lo is not None else 'n/a'} to {ci_hi if ci_hi is not None else 'n/a'}R) does not confirm positive expectancy."
            else:
                why = f"Expectancy is not positive ({exp if exp is not None else 0:+.2f}R)."
            v, t, s = "PAPER", why + " Paper trade until stronger evidence is available.", 0.25
        verdict.append(v); note.append(t); size.append(s)
    out["verdict"], out["verdict_note"], out["edge_size"] = verdict, note, size
    out["qty_plan"] = out["qty"]
    out["qty"] = (out["qty"] * out["edge_size"]).astype(int)
    return out


def rank_score(ideas: pd.DataFrame, hist: dict, validation: dict | None = None) -> pd.Series:
    """Ordering aid: screen score, clipped OOS edge where validated, and trigger state."""
    validation = validation or {}
    def edge(s: str) -> float:
        wf = validation.get(s) or {}
        value = (wf.get("oos_exp_r") if wf.get("verdict") == "ROBUST" else 0) if wf else (hist.get(s) or {}).get("exp")
        return float(value or 0)
    exp = ideas["screen_id"].map(edge).astype(float).clip(-0.5, 0.5)
    return ideas["score"] + exp * 20 + ideas["ready"].astype(int) * 3


def _walk_forward_validation() -> dict:
    """Run explicit rolling out-of-sample validation for the supported idea setups."""
    output = {}
    with db.market(read_only=True) as con:
        for sid, (_, entry) in {**SETUPS, **PULLBACK_SETUPS}.items():
            kw = {"screen_id": sid, "entry": entry, "trail": "ema21", "time_stop": 15, "r_target": 3,
                  "max_open": 10, "regime_gate": True}
            if sid == "S14":
                kw.update(trail="ema10", time_stop=25, r_target=0,
                          extra={"stop_atr_buf": float(config.get("screens.s14_stop_atr_buf", 0.5))})
                grid = [("Buy-stop · EMA10 · 25d", {}), ("Buy-stop · EMA21 · 30d", {"trail": "ema21", "time_stop": 30}),
                        ("Buy-stop · no trail · 25d", {"trail": "none", "time_stop": 25})]
            else:
                grid = None
            output[sid] = backtest.walk_forward_screen(con, sid, 6, 2, base=backtest.BTParams(**kw), grid=grid)
    return output


@st.cache_data(ttl=3600, show_spinner=False)
def screener_plan(symbol: str, _stamp: float) -> dict | None:
    """The Trade Ideas plan (entry, stop, targets) for one stock on the latest screener day.

    Stock Analysis uses this so both pages show the same levels. Returns None when the stock
    does not pass the Trade Ideas safety checks or has no screener setup today.
    """
    dates = data.screen_dates()
    if not dates:
        return None
    day = dates[0]
    rg = data.regime_row(day)
    mult = float(rg["risk_mult"]) if rg is not None else 1.0
    capital = float(config.get("risk.capital"))
    risk_pct = float(config.get("risk.base_risk_pct"))
    df, _ = _build(day, capital, risk_pct, mult)
    row = df[df["symbol"] == symbol]
    if row.empty:  # a confirmed retest has its own buy-stop plan
        df, _ = _build_pullback(day, capital, risk_pct, mult)
        row = df[df["symbol"] == symbol]
    return None if row.empty else row.iloc[0].to_dict()


def _mini_chart(sym: str, idea: dict) -> go.Figure:
    df = data.prices(sym, 140)
    fig = go.Figure(go.Candlestick(x=df["date"], open=df["o"], high=df["h"], low=df["l"], close=df["c"], name="price",
                                   increasing=dict(line=dict(color=C["green"], width=1), fillcolor=C["green"]),
                                   decreasing=dict(line=dict(color=C["red"], width=1), fillcolor=C["red"]), whiskerwidth=0))
    for col, color, name in (("ema21", C["amber"], "21-day avg"), ("sma50", C["grey"], "50-day avg")):
        fig.add_trace(go.Scatter(x=df["date"], y=df[col], mode="lines", line=dict(color=color, width=1.1), name=name))
    for lvl, color, lab, dash in ((idea["t2"], C["green"], "Target 2", "dot"), (idea["t1"], C["green"], "Target 1", "dash"),
                                  (idea["entry"], C["blue"], "Buy", "solid"), (idea["stop"], C["red"], "Stop", "dash")):
        fig.add_hline(y=lvl, line=dict(color=color, width=1.2, dash=dash),
                      annotation=dict(text=f"{lab} {lvl:,.2f}", font=dict(color=color, size=10.5), bgcolor="#0B0F17"),
                      annotation_position="right")
    charts.base_layout(fig, 300)
    fig.update_xaxes(rangebreaks=charts._rangebreaks(df["date"]))
    fig.update_layout(margin=dict(l=4, r=70, t=10, b=4))
    return fig


def _add_watch(i: dict) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    tier = "TRIGGERED" if i.get("ready") else ("NEAR PIVOT" if (i.get("to_entry_pct") or 99) <= 3 else "WATCHING")
    db.user_exec("""INSERT INTO watchlist (symbol, tier, added_on, pivot, stop, target, setup, notes, updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(symbol) DO UPDATE SET tier=excluded.tier, pivot=excluded.pivot, stop=excluded.stop,
                    target=excluded.target, setup=excluded.setup, updated_at=excluded.updated_at""",
                 [i["symbol"], tier, now[:10], i["entry"], i["stop"], i["t2"], f"{i['screen_id']} {i['setup_name']}",
                  f"Trade idea {now[:10]}: buy {i['entry']}, stop {i['stop']}, T1 {i['t1']}, T2 {i['t2']}", now])
    st.toast(f"{i['symbol']} saved to your watchlist ({tier}) with its levels", icon=":material/bookmark_added:")


def _add_paper(i: dict) -> None:
    from swingdesk.engines import paper
    day = data.screen_dates()[0]
    rg = data.regime_row(day)
    ok, msg = paper.add(i, day, rg["state"] if rg is not None else "GREEN")
    st.toast(msg, icon=":material/edit_note:" if ok else ":material/info:")


def _portfolio_fit(capital: float) -> dict:
    tr = data.uq("SELECT symbol, entry, stop, qty, sector FROM trades WHERE exit_date IS NULL OR exit_date = ''")
    if tr.empty:
        return {"sec_counts": {}, "heat_pct": 0.0, "max_sec": int(config.get("risk.max_per_sector", 3)),
                "heat_lim": float(config.get("risk.heat_limit_pct", 6.0)), "heat_rupees": 0.0,
                "capital": capital, "open_symbols": set()}
    tr["risk"] = (tr["entry"] - tr["stop"]).clip(lower=0) * tr["qty"]
    heat_rupees = float(tr["risk"].sum())
    heat_pct = heat_rupees / capital * 100 if capital > 0 else 0.0
    return {"sec_counts": tr.groupby("sector")["symbol"].count().to_dict(), "heat_pct": heat_pct,
            "max_sec": int(config.get("risk.max_per_sector", 3)), "heat_lim": float(config.get("risk.heat_limit_pct", 6.0)),
            "heat_rupees": heat_rupees, "capital": capital, "open_symbols": set(tr["symbol"].astype(str).str.upper())}


def _card(n: int, i: dict, hist: dict, mult: float, symbols: list[str], port: dict | None = None) -> None:
    risk_ps = i["entry"] - i["stop"]
    qty = i["qty"]
    pb = i.get("kind") == "pullback"
    kp = "pb" if pb else "bo"  # widget-key prefix: the same stock can appear in both tabs
    if pb:
        status = ("CONFIRMED", C["green"], f"Reversal candle confirmed at the breakout zone. Place a buy-stop at ₹{i['entry']:,.2f} for the next "
                  f"session: it fills only if price trades above the candle high. Cancel it if the stock opens above ₹{i['max_buy']:,.2f} "
                  "or the day ends without a fill.")
    elif i["ready"]:
        status = ("READY", C["green"], "Signal triggered today — can be bought next session near the buy price")
    else:
        status = ("WAIT", C["yellow"], f"Buy only if price rises to ₹{i['entry']:,.2f} ({i['to_entry_pct']:+.1f}% from today)")
    h0 = hist.get(i["screen_id"], {})
    n_hist = int(h0.get("trades", 0) or 0)
    ci_lo, ci_hi = h0.get("ci_lo"), h0.get("ci_hi")
    supported = n_hist >= MIN_PROVEN_TRADES and ci_lo is not None and ci_lo > 0
    conf = ("Edge supported", C["green"]) if supported else (
        ("Mixed evidence", C["yellow"]) if n_hist >= MIN_PROVEN_TRADES else ("Limited evidence", C["orange"]))
    with ui.panel(f"#{n}  {i['symbol']}", "", key=f"idea_{kp}_{i['symbol']}",
                  sub=f"{i['name'] or ''} · {i['sector']} · {i['cap']}-cap{' · F&O' if i['fno'] else ''}"):
        ui.html_block(
            f"<div style='display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px'>"
            f"<span class='num' style='font-size:20px;font-weight:700'>₹{i['close']:,.2f}</span>"
            f"<span class='num'>{ui.updown(i['chg'])}</span>"
            f"{ui.tag(status[0], status[1])}{ui.tag(i['verdict'], VERDICT_COLOR[i['verdict']])}{ui.tag(i['setup_name'], C['blue'])}{ui.tag('Confidence: ' + conf[0], conf[1])}"
            f"<span class='mut' style='font-size:12.5px'>score {i['score']:.0f}/100</span></div>")
        left, right = st.columns([1.15, 1])
        with left:
            ui.html_block(f"<div style='font-size:14px;line-height:1.55'><b>Why this stock?</b> {ui.esc(i['reason'])}</div>"
                          f"<div class='mut' style='font-size:12.5px;margin-top:4px'>{i['trend']}</div>"
                          f"<div style='margin-top:8px;font-size:13px;color:{status[1]}'>● {ui.esc(status[2])}</div>")
            ui.section("Trade plan")
            plan = [((f"Buy-stop trigger (one tick above the reversal candle high) — do not pay above ₹{i['max_buy']:,.2f}" if pb else
                      f"Buy (entry) — do not pay above ₹{i['max_buy']:,.2f}"), i["entry"], "", C["blue"]),
                    (("Stop loss — just below the reversal candle low" if pb else "Stop loss — sell if price falls here"), i["stop"], f"{-i['risk_pct']:.1f}%", C["red"]),
                    ("Target 1 — sell half, move stop to buy price", i["t1"], f"+{T1_R * i['risk_pct']:.1f}%", C["green"]),
                    (f"Target 2 — sell the rest (or exit earlier on a close below the {'10' if pb else '21'}-day average)", i["t2"], f"+{T2_R * i['risk_pct']:.1f}%", C["green"])]
            ui.html_block("<table class='sd'><tbody>" + "".join(
                f"<tr><td class='txt'><span style='display:inline-block;width:8px;height:8px;border-radius:50%;background:{col};"
                f"margin-right:8px'></span>{lab}</td><td class='n'><b>₹{v:,.2f}</b></td><td class='n' style='color:{col}'>{pct}</td></tr>"
                for lab, v, pct, col in plan) + "</tbody></table>")
            ui.section("Your position (from your capital and risk settings)")
            ui.html_block(f"<div class='{'sd-info' if i['verdict'] == 'TRADE' else 'sd-warn'}' style='margin-bottom:8px'>"
                          f"<b>{i['verdict']}</b> — {ui.esc(i['verdict_note'])}"
                          f"{'' if i['verdict'] == 'TRADE' else ' Shares below are already scaled to ' + format(i['edge_size'], 'g') + '× of the normal plan (' + format(i['qty_plan'], ',') + ' shares).'}</div>")
            if qty > 0:
                ui.tiles([
                    ui.tile("Shares to buy", f"{qty:,}", f"limited by {i['limiting']}", C["blue"]),
                    ui.tile("Money needed", f"₹{qty * i['entry']:,.0f}", "approx., before charges", C["grey"]),
                    ui.tile("If stop hits (max loss)", f"<span class='down'>−₹{qty * risk_ps:,.0f}</span>", f"₹{risk_ps:,.2f} per share", C["red"]),
                    ui.tile("If Target 1 → half, Target 2 → rest", f"<span class='up'>+₹{qty * (T1_R + T2_R) / 2 * risk_ps:,.0f}</span>",
                            f"+₹{qty * T1_R * risk_ps:,.0f} if all sold at T1", C["green"]),
                ], cols=2)
            else:
                ui.html_block(f"<div class='sd-warn'>Quantity is 0 because the market regime says no new buys right now. "
                              f"At normal risk this plan would be <b>{i['qty_full']:,} shares</b> "
                              f"(max loss ₹{i['qty_full'] * risk_ps:,.0f}).</div>")
            h = hist.get(i["screen_id"], {})
            if h.get("trades", 0) >= 10:
                good = (h.get("exp") or 0) > 0
                ci_text = (f", 90% bootstrap interval {h.get('ci_lo'):+.2f}R to {h.get('ci_hi'):+.2f}R"
                           if h.get("ci_lo") is not None and h.get("ci_hi") is not None else "")
                ui.html_block(f"<div class='{'sd-info' if good else 'sd-warn'}' style='margin-top:8px'>History of this setup on your data "
                              f"({h['range'][0]} → {h['range'][1]}): <b>{h['trades']}</b> trades, won <b>{h['win']:.0f}%</b>, average "
                              f"<b>{h['exp']:+.2f}R</b> per trade{ci_text}{' — positive average' if good else ' — no positive average'}. "
                              "Past results do not guarantee future ones.</div>")
                lg = h.get("long")
                if lg and lg.get("trades", 0) >= 10:
                    ui.html_block(f"<div class='mut' style='font-size:12px;margin-top:4px'>Longer view ({lg['range'][0]} → {lg['range'][1]}): "
                                  f"<b>{lg['trades']}</b> trades, <b>{lg['exp']:+.2f}R</b> average. Pullbacks tend to work in healthy markets "
                                  "and fail in weak ones, so the market state matters.</div>")
            else:
                ui.html_block("<div class='mut' style='font-size:12px;margin-top:8px'>Not enough past trades of this setup to show a track record yet.</div>")
            if pd.notna(i.get("next_results")):
                ui.html_block(f"<div class='mut' style='font-size:12px;margin-top:4px'>Next results: {pd.Timestamp(i['next_results']):%d %b %Y}</div>")
            if port:
                sc = port["sec_counts"].get(i.get("sector"), 0)
                sec_ok = sc < port["max_sec"]
                add_risk = max(float(i["entry"]) - float(i["stop"]), 0) * max(float(i["qty"]), 0)
                projected_heat = (port["heat_rupees"] + add_risk) / port["capital"] * 100 if port["capital"] > 0 else 0
                heat_ok = projected_heat <= port["heat_lim"]
                duplicate = str(i["symbol"]).upper() in port["open_symbols"]
                fit_ok = sec_ok and heat_ok and not duplicate
                fit_col = C["green"] if fit_ok else C["red"]
                fit_reason = "within limits" if fit_ok else ("already open" if duplicate else "sector or heat limit exceeded")
                ui.html_block(f"<div style='font-size:12px;margin-top:6px;color:{fit_col}'>Portfolio fit: {fit_reason} · "
                              f"{ui.esc(i.get('sector') or 'Unknown')} {sc}/{port['max_sec']} open · "
                              f"heat after this plan {projected_heat:.1f}% / {port['heat_lim']:.0f}% "
                              f"(current {port['heat_pct']:.1f}%, plan risk ₹{add_risk:,.0f})</div>")
            st.button("Paper trade this plan (practice, no money)", key=f"ipt_{kp}_{i['symbol']}", on_click=_add_paper, args=(i,),
                      width="stretch", icon=":material/edit_note:", type="primary" if i["verdict"] == "PAPER" else "secondary",
                      help="The app saves this plan and checks it against each new day's prices. "
                           "Results appear in Backtest & Journal → PAPER TRADES.")
            b = st.columns(3)
            b[0].button("Save to watchlist", key=f"iw_{kp}_{i['symbol']}", on_click=_add_watch, args=(i,), width="stretch",
                        icon=":material/bookmark_add:")
            if b[1].button("Open full chart", key=f"io_{kp}_{i['symbol']}", width="stretch", icon=":material/candlestick_chart:"):
                shell.go("stock", stock_symbol=i["symbol"], stock_list=symbols, stock_list_name="PULLBACK IDEAS" if pb else "TRADE IDEAS",
                         stock_scan=i["screen_id"])
                st.rerun()
            if b[2].button("Trade Plan", key=f"ip_{kp}_{i['symbol']}", width="stretch", icon=":material/assignment:"):
                _add_watch(i)
                shell.go("plan")
                st.rerun()
        with right:
            st.plotly_chart(_mini_chart(i["symbol"], i), width="stretch", config={"displayModeBar": False},
                            key=f"ic_{kp}_{i['symbol']}")


def render() -> None:
    ui.page_header("Start here", "Trade Ideas",
                   "Today's best rule-based buy setups, each with where to buy, the stop loss, targets and how many shares.")
    dates = data.screen_dates()
    if not dates:
        ui.empty("Run the update from Data & Settings first.", "No screener results yet")
        return
    # A pipeline run can compute screens from the previous session when today's
    # bhavcopy has not arrived. Do not present those screens as today's ideas.
    stale_update = data.q("""
        WITH latest AS (
            SELECT run_id FROM run_log
            WHERE run_id LIKE 'update-%'
            ORDER BY run_time DESC LIMIT 1
        )
        SELECT l.message FROM run_log l JOIN latest USING (run_id)
        WHERE l.step = 'target' AND l.status = 'WARN'
        LIMIT 1
    """)
    if not stale_update.empty:
        ui.html_block("<div class='sd-warn'><b>Trade ideas paused:</b> the latest scheduled update did not load the expected market session. "
                      "Refresh after the exchange data is available; the stored results may be from an earlier session.</div>")
        st.caption(str(stale_update.iloc[0]["message"]))
        return
    day = dates[0]
    rg = data.regime_row(day)
    state = rg["state"] if rg is not None else "GREEN"
    mult = float(rg["risk_mult"]) if rg is not None else 1.0
    head, body = MARKET_TEXT.get(state, MARKET_TEXT["GREEN"])
    col = STATE_COLOR.get(state, C["grey"])
    ui.html_block(f"<div class='sd-card' style='border-color:{col}66;background:linear-gradient(90deg,{col}14,transparent);padding:14px 16px'>"
                  f"<div style='display:flex;align-items:center;gap:12px;flex-wrap:wrap'>{ui.state_pill(state)}"
                  f"<span style='font:700 16px var(--sans)'>{head}</span>"
                  f"<span class='mut num' style='font-size:12.5px'>regime score {rg['score'] if rg is not None else 0:.0f}/100 · "
                  f"position size ×{mult:g} · data of {pd.Timestamp(day):%d %b %Y}</span></div>"
                  f"<div style='margin-top:6px;font-size:14px'>{body}</div></div>")

    with st.expander("New to swing trading? Read this first (2 minutes)", icon=":material/school:"):
        st.markdown("""
**How to use a trade idea**
1. **Buy** — for a *READY* idea, buy in the next session close to the buy price. Don't buy above the *do not pay above* price (1% over the buy price) — don't chase.
   For a *WAIT* idea, place a **buy-stop / SL-limit order** at the buy price, so you only get in if the stock proves its strength.
2. **Immediately place the stop loss** order at the stop price. This is the most important step: it limits the loss to the amount shown.
3. **Verdict:** *TRADE* requires at least 100 historical backtest trades, a positive symbol-cluster 90% interval, and robust rolling walk-forward results. Run walk-forward validation above. *PAPER* means evidence is mixed, limited, or not validated; practise first. *NO TRADE* means the market gate blocks buys or the evidence supports a negative edge.
4. **Target 1:** sell half. Then move the stop on the rest up to your buy price — the trade can no longer lose money.
5. **Target 2:** sell the rest. If price instead closes below the 21-day average (orange line), exit the rest.
6. If nothing happens for ~3 weeks, exit and use the money elsewhere.

**The rules that keep beginners alive**
- Risk only **1% of your capital per trade** (the app sizes the shares for you). Ten losses in a row would cost about 10%, not your account.
- Never move a stop loss *down*. Never average down a losing trade.
- Expect to lose on 4–6 trades out of 10. Profit comes from losses being small and winners reaching 2–3× the risk.
- Avoid buying just before quarterly results (the app already skips stocks with results within 5 trading days).
- Start small, or paper-trade first: record ideas in *Backtest & Journal* and review them weekly.

**Words used here** — *Entry*: price you buy at. *Stop loss*: price where you accept you were wrong and sell. *Target*: price where you take profit.
*R*: the money you risk per share (entry − stop); a 2R target means twice that. *RS rating*: how strong the stock is vs all NSE stocks (99 = strongest).
*Regime*: overall market health; when it is weak the app reduces your size automatically.
""")
        st.caption("This is a research tool based on fixed rules, not investment advice. Check the chart, the news and your own limits before trading.")

    with ui.panel("Your money settings", "", key="ideas_settings", sub="Used to calculate how many shares to buy. Change them any time."):
        c = st.columns([1.2, 1, 1, 1.2])
        capital = c[0].number_input("Trading capital (₹)", 10000.0, 1e10, float(st.session_state.get("ideas_cap", config.get("risk.capital"))),
                                    10000.0, key="ideas_cap", help="The total money you use for swing trading")
        risk_pct = c[1].number_input("Risk per trade (%)", 0.25, 3.0, float(st.session_state.get("ideas_risk", 0.5)), 0.25, key="ideas_risk",
                                     help="Maximum loss per trade if the stop is hit. 1% is the usual choice; beginners can use 0.5%.")
        max_n = c[2].selectbox("Show ideas", [5, 10, 15, 20], index=1, key="ideas_n")
        only_ready = c[3].toggle("Only READY (triggered today)", value=False, key="ideas_ready")
        ui.html_block(f"<div class='mut' style='font-size:12.5px'>Max loss per trade = ₹{capital * risk_pct / 100:,.0f} × market factor {mult:g} "
                      f"= <b style='color:var(--text)'>₹{capital * risk_pct / 100 * mult:,.0f}</b></div>")

    wf_stamp = data.stamp()
    saved_wf = st.session_state.get("ideas_walk_forward") or {}
    validation = saved_wf.get("results", {}) if saved_wf.get("stamp") == wf_stamp else {}
    if st.button("RUN WALK-FORWARD VALIDATION", key="ideas_run_wf", icon=":material/monitoring:",
                 help="Trains on six months and tests the next two months, rolling forward across stored history."):
        with st.spinner("Testing each setup on unseen forward windows…"):
            validation = _walk_forward_validation()
        st.session_state["ideas_walk_forward"] = {"stamp": wf_stamp, "results": validation}
    st.caption("TRADE verdicts require positive historical evidence plus a robust walk-forward result. Mean-reversion and inside-bar ideas stay in the experimental section while their setup-specific evidence is insufficient. Ranking is a sorting aid, not a profit probability.")

    pb_tab, bo_tab = st.tabs(["Pullback · confirmed retest", "Breakout · reversal · inside bar"])
    with pb_tab:
        _render_list("pullback", day, state, mult, col, capital, risk_pct, max_n, only_ready, validation)
    with bo_tab:
        _render_list("breakout", day, state, mult, col, capital, risk_pct, max_n, only_ready, validation)


def _render_list(kind: str, day, state: str, mult: float, col: str, capital: float, risk_pct: float,
                 max_n: int, only_ready: bool, validation: dict | None = None) -> None:
    pb = kind == "pullback"
    if pb:
        st.caption("Only stocks that broke out, pulled back to the breakout zone and printed a bullish reversal candle there. "
                   "Nothing else is listed.")
    ideas, skipped, blocked = (_build_pullback_with_gate if pb else _build_breakout_with_gate)(day, capital, risk_pct, mult)
    hist = _setup_history(data.stamp())
    if not ideas.empty:
        ideas = assess(ideas, hist, state, validation)
        ideas["rank_score"] = rank_score(ideas, hist, validation)
        ideas = ideas.sort_values("rank_score", ascending=False)
        if only_ready and not pb:
            ideas = ideas[ideas["ready"]]
    live_syms = set(ideas["symbol"]) if not ideas.empty else set()  # incl. experimental ones, before the split below
    if not pb and not ideas.empty:
        exp_mask = ideas["screen_id"].isin(EXPERIMENTAL_SETUPS)
        exp_ideas = ideas[exp_mask].head(max_n)
        ideas = ideas[~exp_mask]
    else:
        exp_ideas = pd.DataFrame()
    shown = ideas.head(max_n) if not ideas.empty else ideas
    port = _portfolio_fit(capital)
    tested = {k: v for k, v in hist.items() if v.get("trades", 0) >= 10 and k in (PULLBACK_SETUPS if pb else SETUPS)}
    losing = [k for k, v in tested.items() if (v.get("exp") or 0) <= 0]
    if pb:
        h14 = hist.get("S14") or {}
        lg = h14.get("long") or {}
        if h14.get("trades", 0) >= 10 or lg.get("trades", 0) >= 10:
            ui.html_block(f"<div class='{'sd-info' if (h14.get('exp') or 0) > 0 else 'sd-warn'}' style='font-size:13.5px;line-height:1.5'>"
                          f"<b>Honest check:</b> confirmed retests made <b>{(h14.get('exp') or 0):+.2f}R</b> per trade over the last 12 months "
                          f"({h14.get('trades', 0)} trades) and <b>{(lg.get('exp') or 0):+.2f}R</b> over the longer history "
                          f"({lg.get('trades', 0)} trades). Pullbacks work best when the market is healthy; until the recent result turns "
                          "positive this stays PAPER: paper-trade it or use a quarter of normal size.</div>")
    elif tested and len(losing) * 2 >= len(tested):
        greens = data.q("SELECT count(*) n, count(*) FILTER (WHERE state = 'GREEN') g FROM regime "
                        "WHERE date > (SELECT max(date) - INTERVAL 365 DAY FROM regime)").iloc[0]
        ui.html_block(f"<div class='sd-warn' style='font-size:13.5px;line-height:1.5'><b>Honest check:</b> over the last 12 months "
                      f"{len(losing)} of {len(tested)} of these buy setups <b>lost money on average</b> on your data "
                      f"(the market was GREEN on only {int(greens['g'])} of {int(greens['n'])} days). Rules like these usually work best "
                      "in a GREEN market. Until then, paper-trade these ideas or use very small size, and always use the stop loss.</div>")
    n_ready = int(ideas["ready"].sum()) if not ideas.empty else 0
    ui.tiles([
        ui.tile("Confirmed pullbacks today" if pb else "Trade ideas today", f"{len(ideas)}",
                f"reversal candle confirmed — place buy-stops" if pb else f"{n_ready} ready · {len(ideas) - n_ready} waiting for entry", C["amber"]),
        ui.tile("Market", f"<span style='color:{col}'>{state}</span>", f"size ×{mult:g}", col),
        ui.tile("Filtered out for safety", f"{sum(skipped.values())}", ", ".join(f"{v} {k}" for k, v in skipped.items() if v) or "none", C["grey"]),
        ui.tile("Max loss per trade", f"₹{capital * risk_pct / 100 * mult:,.0f}", f"{risk_pct:g}% of capital × {mult:g}", C["red"]),
    ], cols=4)
    # a stock blocked under one screen but shown as an idea under another is not "blocked": leave it out of the watch list
    show_b = blocked[~blocked["symbol"].isin(live_syms)] if not blocked.empty else blocked
    if not show_b.empty:
        with st.expander(f"Release Gate Watch — {len(show_b)} blocked setups to monitor", expanded=False):
            st.caption("These stocks triggered a raw scan but were held back by safety rules (over-extended, lagging sector, "
                       "not Stage 2, trap flag, results soon, or wide stop). Watch them for when they cool off or improve.")
            ui.table(show_b[["symbol", "setup", "close", "rs", "sector", "quadrant", "gate_reason", "detail"]],
                     fmts={"symbol": lambda v, r: f"<b style='font-family:var(--sans)'>{ui.esc(v)}</b>",
                           "close": lambda v, r: f"₹{v:,.2f}",
                           "rs": lambda v, r: "–" if pd.isna(v) else f"{v:.0f}",
                           "gate_reason": lambda v, r: ui.tag(v, C["orange"])},
                     numeric={"close", "rs"})
            sel_c1, sel_c2 = st.columns([2, 1])
            pick = sel_c1.selectbox("Inspect blocked stock", show_b["symbol"].unique().tolist(), key=f"blk_pick_{kind}")
            if sel_c2.button("Open chart", key=f"blk_go_{kind}", width="stretch", icon=":material/candlestick_chart:"):
                shell.go("stock", stock_symbol=pick, stock_list=show_b["symbol"].unique().tolist(), stock_list_name="RELEASE GATE WATCH")
                st.rerun()
    if shown.empty:
        ui.empty(("No stock has a confirmed breakout retest (breakout, pullback to the zone, reversal candle) today. Waiting is also a decision."
                  if pb else "No setup passes all the safety checks today. That is normal — waiting is also a decision."),
                 "No confirmed pullbacks today" if pb else "No trade ideas today")
        return
    with ui.panel("Summary", "", key=f"ideas_summary_{kind}", sub="Best first. Click 'Open full chart' on a card for the detailed workspace."):
        tbl = shown[["symbol", "setup_name", "ready", "verdict", "close", "entry", "stop", "t1", "t2", "risk_pct", "qty", "score", "rank_score"]].copy()
        tbl["ready"] = tbl["ready"].map({True: "CONFIRMED" if pb else "READY", False: "WAIT"})
        ui.table(tbl.rename(columns={"setup_name": "setup", "ready": "status", "close": "last price", "entry": "buy at",
                                     "stop": "stop loss", "t1": "target 1", "t2": "target 2", "risk_pct": "risk %", "qty": "shares"}),
                 fmts={"status": lambda v, r: ui.tag(v, C["green"] if v in ("READY", "CONFIRMED") else C["yellow"]),
                       "symbol": lambda v, r: f"<b style='font-family:var(--sans)'>{ui.esc(v)}</b>",
                       "risk %": lambda v, r: f"{v:.1f}%", "score": lambda v, r: f"{v:.0f}",
                       **{k: (lambda v, r: f"₹{v:,.2f}") for k in ("last price", "buy at", "stop loss", "target 1", "target 2")}},
                 numeric={"last price", "buy at", "stop loss", "target 1", "target 2", "risk %", "shares", "score", "rank_score"})
        st.caption("Rank score = screener score + clipped expectancy weighting (walk-forward expectancy when robust; zero edge bonus after a failed validation, historical expectancy before validation) + 3 points if triggered. It is not calibrated as a probability of profit.")
        st.download_button("Download plan (CSV)", shown.drop(columns=["reason", "trend"]).to_csv(index=False),
                           f"trade_ideas_{pd.Timestamp(day):%Y%m%d}.csv", "text/csv", icon=":material/download:", key=f"ideas_csv_{kind}")
    symbols = shown["symbol"].tolist()
    for n, i in enumerate(shown.to_dict("records"), 1):
        _card(n, i, hist, mult, symbols, port)
    if not exp_ideas.empty:
        with st.expander(f"Experimental / Paper-only setups ({len(exp_ideas)} — S6 Pocket Pivot & S13 Episodic Pivot)", expanded=False):
            st.caption("These setups had negative expectancy in historical backtests; keep them paper-only or quarter size.")
            exp_syms = exp_ideas["symbol"].tolist()
            for n, i in enumerate(exp_ideas.to_dict("records"), 1):
                _card(n, i, hist, mult, exp_syms, port)
    ui.html_block("<div class='mut' style='font-size:12px;margin:8px 0 20px 0'>Ideas come from fixed screening rules on end-of-day NSE data. "
                  "They are not recommendations and no setup wins every time. You are responsible for your trades.</div>")

