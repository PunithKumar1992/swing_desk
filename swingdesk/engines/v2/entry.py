"""V2 entry (Part 4.5): E1 tonight's order tickets, E2 next-evening strong-start verification, E3 chase guard.
(E4 order-plan backtest lives in engines/backtest.py, entry mode "order_plan".)

You run update.py once after the close. Each evening the app prints a buy-stop ticket per candidate
(trigger = today's high + 1 tick, limit = trigger + cap %, stop = today's low). The next evening the daily bar tells
whether it filled, gapped past the cap, and whether it was a true strong start.
"""
from __future__ import annotations

import json
import math
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from ...core import config, db
from .focus import ACTIVE, themes

GR = {"A": 3, "B": 2, "C": 1, "D": 0}


def E(k, d=None):
    return config.get_v2(f"entry.{k}", d)


def _tick_up(x: float) -> float:
    t = E("tick", 0.05)
    return round(math.ceil(x / t - 1e-9) * t, 2)


def _open_risk() -> tuple[float, dict]:
    """Current open risk (heat) in rupees and per sector, from open trades."""
    tr = db.user_query("SELECT symbol, entry, stop, qty, sector FROM trades WHERE exit_date IS NULL OR exit_date = ''")
    if tr.empty:
        return 0.0, {}
    tr["risk"] = (tr["entry"] - tr["stop"]).clip(lower=0) * tr["qty"]
    return float(tr["risk"].sum()), tr.groupby("sector")["symbol"].count().to_dict()


def build_cards(con: duckdb.DuckDBPyConnection, d=None) -> pd.DataFrame:
    d = d or con.execute("SELECT max(date) FROM setup_signals").fetchall()[0][0]
    if d is None:
        return pd.DataFrame()
    gate = con.execute("SELECT * FROM market_gate WHERE date = ?", [d]).df()
    if gate.empty:
        return pd.DataFrame()
    g = gate.iloc[0]
    fl = db.user_query(f"SELECT symbol, status, theme FROM focus_list WHERE status IN {ACTIVE}").set_index("symbol")
    sig = con.execute("""SELECT s.*, q.quality_score, q.fast_score, q.speed_tag, q.trap_flags, i.c, i.o_prev, i.vol_sma20,
                                u.sector, u.cap_bucket
                         FROM setup_signals s JOIN stock_quality q USING (symbol, date)
                         JOIN (SELECT symbol, date, c, vol_sma20, lag(c) OVER (PARTITION BY symbol ORDER BY date) o_prev FROM indicators) i
                              USING (symbol, date)
                         LEFT JOIN universe u USING (symbol)
                         WHERE s.date = ? AND s.valid""", [d]).df()
    if sig.empty:
        return pd.DataFrame()
    sig = sig[sig["symbol"].isin(fl.index)]
    min_g = GR.get(g["min_grade"], 2)
    sig = sig[sig["grade"].map(GR).fillna(0) >= min_g]
    if sig.empty:
        return pd.DataFrame()
    # one card per stock: prefer TIGHT, then RETEST, then RECLAIM20
    sig["pref"] = sig["setup_type"].map({"TIGHT": 0, "RETEST": 1, "RECLAIM20": 2})
    sig = sig.sort_values(["symbol", "pref"]).drop_duplicates("symbol")
    th = themes(con)
    sig["theme"] = sig["symbol"].map(lambda s: fl.loc[s, "theme"] if s in fl.index and fl.loc[s, "theme"] else th.get(s))
    sig["resetup"] = sig["symbol"].map(lambda s: fl.loc[s, "status"] == "resetup" if s in fl.index else False)
    # ranking: L3 unified score when available, else the Day-6 interim formula
    ts = con.execute("SELECT symbol, score FROM trade_scores WHERE date = ?", [d]).df().set_index("symbol")["score"]
    tcount = sig.groupby("theme")["symbol"].transform("count")
    theme_bonus = np.where(tcount >= config.get_v2("focus.theme_boost_min_count", 3), 100, 0)
    interim = 0.4 * sig["tightness_score"] + 0.3 * sig["quality_score"] + 0.2 * sig["fast_score"] + 0.1 * theme_bonus
    sig["unified_score"] = sig["symbol"].map(ts).fillna(interim).round(1)
    sig.loc[sig["resetup"], "unified_score"] += config.get_v2("unified.resetup_bonus", 8)
    sig = sig.sort_values("unified_score", ascending=False)
    limit = int(g["max_new_entries"]) + int(E("extra_watch_names", 3))
    sig = sig.head(limit)

    streak = con.execute("SELECT size_mult, paused FROM streak_state WHERE date <= ? ORDER BY date DESC LIMIT 1", [d]).fetchall()
    size_mult, paused = (float(streak[0][0]), bool(streak[0][1])) if streak else (1.0, False)
    edge = con.execute("SELECT setup, market_state, edge_mult FROM edge_stats").df()
    capital = float(config.get("risk.capital"))
    base = float(config.get("risk.base_risk_pct")) / 100
    pos_cap = float(config.get("risk.position_cap_pct")) / 100
    adv_cap = float(config.get("risk.liquidity_cap_pct_of_adv")) / 100
    heat_lim = float(config.get("risk.heat_limit_pct")) / 100 * capital
    heat_now, sec_count = _open_risk()
    earn = con.execute("SELECT symbol, min(date) nxt FROM earnings_calendar WHERE date >= ? GROUP BY 1", [d]).df().set_index("symbol")["nxt"]
    pref, smax = config.get_v2("manage.stop_pref_pct", 3.0), config.get_v2("manage.stop_max_pct", 5.0)
    cap_pct = E("order_cap_pct", 1.0) / 100
    mode = E("mode", "order_plan")
    rows = []
    for rank, r in enumerate(sig.itertuples(), 1):
        if mode == "confirmation":
            trigger = None
            cap = _tick_up(r.c * (1 + cap_pct))
        else:
            trigger = float(r.trigger)
            cap = _tick_up(trigger * (1 + cap_pct))
        stop = float(r.proxy_stop)
        entry_ref = trigger or r.c
        stop_pct = (entry_ref - stop) / entry_ref * 100
        em = edge[(edge["setup"] == r.setup_type) & (edge["market_state"] == g["final_state"])]["edge_mult"]
        edge_mult = float(em.iloc[0]) if len(em) and pd.notna(em.iloc[0]) else 1.0
        risk_amt = capital * base * float(g["risk_mult"]) * size_mult * edge_mult
        per = cap - stop
        qty = math.floor(risk_amt / per) if per > 0 else 0
        qty = min(qty, math.floor(capital * pos_cap / cap) if cap > 0 else 0)
        if pd.notna(r.vol_sma20) and r.vol_sma20 > 0:
            qty = min(qty, math.floor(r.vol_sma20 * adv_cap))
        reasons = []
        if heat_now + qty * per > heat_lim:
            room = max(0.0, heat_lim - heat_now)
            qty = min(qty, math.floor(room / per) if per > 0 else 0)
            reasons.append("trimmed to stay within the portfolio heat limit")
        max_sec = int(config.get("risk.max_per_sector", 3))
        if sec_count.get(r.sector, 0) >= max_sec:
            reasons.append(f"blocked: sector {r.sector} already has {sec_count[r.sector]}/{max_sec} positions")
            qty = 0
        if r.symbol in earn.index and pd.notna(earn.loc[r.symbol]):
            nxt = pd.Timestamp(earn.loc[r.symbol])
            sess = len(pd.bdate_range(pd.Timestamp(d), nxt)) - 1
            if sess <= 5:
                reasons.append(f"earnings in {sess} session(s) ({nxt:%d %b}): avoid new entry or reduce size")
        wide = "SKIP_OR_OVERRIDE" if stop_pct > smax else ("WIDE" if stop_pct > pref else "")
        if wide == "WIDE":
            reasons.append(f"wide stop {stop_pct:.1f}% (> {pref}%): quantity already reduced")
        if wide == "SKIP_OR_OVERRIDE":
            reasons.append(f"stop {stop_pct:.1f}% above the {smax}% maximum: skip, or override with a written reason")
        if paused:
            reasons.append("streak controller PAUSED: no new entries")
            qty = 0
        if float(g["risk_mult"]) == 0:
            reasons.append(f"market risk ×0 (V1 regime {g['v1_state']}): plan only, no new position size")
        max_pay = min(cap, stop / (1 - smax / 100))
        if r.resetup:
            reasons.append("RESETUP after an earlier stop-out")
        if edge_mult == 1.0:
            reasons.append("evidence: insufficient history for this setup in this market state (size unchanged)")
        if r.trap_flags:
            reasons.append(f"flags: {r.trap_flags}")
        if mode == "confirmation":
            text = (f"BUY {qty} {r.symbol} at next open, limit {cap:,.2f} (day order). After fill: stop-loss at {stop:,.2f} (GTT or SL order).")
        else:
            text = (f"BUY {qty} {r.symbol} stop-limit: trigger {trigger:,.2f}, limit {cap:,.2f}, day order (after-market or pre-open). "
                    f"After fill: stop-loss at {stop:,.2f} (GTT or SL order).")
        rows.append({"date": pd.Timestamp(d), "symbol": r.symbol, "rank": rank, "unified_score": float(r.unified_score), "grade": r.grade,
                     "mode": mode, "setup_type": r.setup_type, "trigger": trigger, "cap_price": cap, "proxy_stop": stop,
                     "stop_pct": round(stop_pct, 2), "max_pay": round(max_pay, 2), "qty": int(max(qty, 0)), "risk_amt": round(qty * per, 0),
                     "state": "PLANNED", "wide_stop_flag": wide, "resetup": bool(r.resetup), "theme": r.theme, "order_text": text,
                     "reasons_json": json.dumps(reasons), "updated_at": datetime.now()})
    out = pd.DataFrame(rows)
    con.execute("DELETE FROM entry_cards WHERE date = ?", [d])
    if not out.empty:
        db.replace_rows(con, "entry_cards", out, ["date", "symbol"])
        exp = config.path("exports")
        exp.mkdir(parents=True, exist_ok=True)
        out[["symbol", "qty", "trigger", "cap_price", "proxy_stop", "setup_type", "grade", "wide_stop_flag"]].rename(
            columns={"cap_price": "limit", "proxy_stop": "stop"}).assign(note="BUY stop-limit, day order; SL after fill").to_csv(
            exp / f"orders_{pd.Timestamp(d):%Y%m%d}.csv", index=False)
    return out


def verify(con: duckdb.DuckDBPyConnection, d=None) -> int:
    """E2: check yesterday's tickets against today's bar; also fill r_5d for cards five sessions back."""
    d = d or con.execute("SELECT max(date) FROM indicators").fetchall()[0][0]
    prev = con.execute("SELECT max(date) FROM entry_cards WHERE date < ?", [d]).fetchall()[0][0]
    n = 0
    if prev is not None:
        cards = con.execute("SELECT * FROM entry_cards WHERE date = ?", [prev]).df()
        if not cards.empty:
            bars = con.execute("""SELECT a.symbol, a.o, a.h, a.l, a.c, a.v, i.vol_sma20, p.c pc, p.h ph, p.l pl
                                  FROM prices_adj a JOIN indicators i USING (symbol, date)
                                  JOIN prices_adj p ON p.symbol = a.symbol AND p.date = ?
                                  WHERE a.date = ? AND list_contains(?, a.symbol)""", [prev, d, cards["symbol"].tolist()]).df()
            b = cards.merge(bars, on="symbol", how="inner")
            rows = []
            tol = E("open_low_tol_pct", 0.05) / 100
            for r in b.itertuples():
                if r.mode == "confirmation":
                    filled = r.o <= r.cap_price
                    fill = r.o if filled else None
                    gap = not filled
                else:
                    gap = r.o > r.cap_price
                    filled = (not gap) and r.h >= r.trigger
                    fill = max(r.o, r.trigger) if filled else None
                strong = (r.o > r.pc) and (r.l >= r.pl) and (r.h > r.ph)
                oel = abs(r.o - r.l) / r.l <= tol if r.l > 0 else False
                rvol = r.v / r.vol_sma20 if r.vol_sma20 else None
                stop_hit = bool(filled and r.l <= r.proxy_stop)
                risk = (fill - r.proxy_stop) if filled else None
                r1 = (-1.0 if stop_hit else (r.c - fill) / risk) if filled and risk and risk > 0 else None
                why = []
                if gap:
                    why.append("opened above the price cap: skipped (chase guard)")
                elif not filled:
                    why.append("never reached the trigger")
                if filled:
                    why.append("STRONG start" if strong else "not a strong start")
                rows.append({"date": pd.Timestamp(d), "card_date": pd.Timestamp(prev), "symbol": r.symbol, "mode": r.mode, "trigger": r.trigger,
                             "cap_price": r.cap_price, "proxy_stop": r.proxy_stop, "prior_close": r.pc, "prior_high": r.ph, "prior_low": r.pl,
                             "open": r.o, "high": r.h, "low": r.l, "close": r.c, "volume": r.v, "rvol": rvol, "filled": bool(filled),
                             "fill_price": fill, "gap_skip": bool(gap), "strong_start_flag": bool(strong), "open_eq_low": bool(oel),
                             "vol_flag": bool(rvol is not None and rvol >= E("confirm_rvol", 1.2)), "stop_hit": stop_hit,
                             "close_vs_trigger_pct": ((r.c / fill - 1) * 100) if filled else None, "r_1d": r1, "r_5d": None,
                             "reasons_json": json.dumps(why), "updated_at": datetime.now()})
            if rows:
                n = db.replace_rows(con, "entry_outcomes", pd.DataFrame(rows), ["card_date", "symbol"])
                con.execute("UPDATE entry_cards SET state = CASE WHEN o.filled THEN 'FILLED' WHEN o.gap_skip THEN 'GAPPED' ELSE 'NOT_TRIGGERED' END "
                            "FROM entry_outcomes o WHERE entry_cards.date = o.card_date AND entry_cards.symbol = o.symbol AND o.card_date = ?", [prev])
    # r_5d: five sessions after the card, stop first (pessimistic)
    con.execute("""
        UPDATE entry_outcomes SET r_5d = x.r5 FROM (
            SELECT o.card_date, o.symbol,
                   CASE WHEN min(a.l) <= o.proxy_stop THEN -1.0
                        ELSE (arg_max(a.c, a.date) - o.fill_price) / nullif(o.fill_price - o.proxy_stop, 0) END AS r5
            FROM entry_outcomes o JOIN prices_adj a ON a.symbol = o.symbol AND a.date >= o.date
            WHERE o.filled AND o.r_5d IS NULL
            GROUP BY o.card_date, o.symbol, o.proxy_stop, o.fill_price HAVING count(*) >= 5) x
        WHERE entry_outcomes.card_date = x.card_date AND entry_outcomes.symbol = x.symbol""")
    return n


def evidence(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """E4 evidence: filled tickets split by strong start, open = low and volume check (n, win rate, expectancy)."""
    o = con.execute("SELECT * FROM entry_outcomes WHERE filled").df()
    if o.empty:
        return o
    o["r"] = o["r_5d"].fillna(o["r_1d"])
    rows = []
    for name, mask in (("all fills", o["filled"]), ("STRONG start", o["strong_start_flag"]), ("not strong", ~o["strong_start_flag"]),
                       ("A+ (open = low)", o["open_eq_low"]), ("volume check passed", o["vol_flag"]),
                       ("STRONG + volume", o["strong_start_flag"] & o["vol_flag"])):
        r = o.loc[mask, "r"].dropna()
        rows.append({"group": name, "n": len(r), "win_rate": round((r > 0).mean() * 100, 1) if len(r) else None,
                     "expectancy_r": round(r.mean(), 3) if len(r) else None})
    return pd.DataFrame(rows)
