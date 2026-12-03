"""V2 trade management (Part 4.6): T1 plan builder, T2 exit ladder with nightly actions, T3 pyramid lots and permission,
T4 re-entry (see setups._resetup_hook). Open positions come from the journal (trades table)."""
from __future__ import annotations

import json
from datetime import datetime

import duckdb
import pandas as pd

from ...core import config, db


def V(k, d=None):
    return config.get_v2(f"manage.{k}", d)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def open_trades() -> pd.DataFrame:
    return db.user_query("SELECT * FROM trades WHERE (exit_date IS NULL OR exit_date = '') AND side = 'long'")


def build_plan(con: duckdb.DuckDBPyConnection, trade_id: int, stop_mode: str | None = None) -> dict:
    """T1: plan for a trade - stop (lod default), breakeven, trail MAs, exit zone from the swing profile x target_mult."""
    t = db.user_query("SELECT * FROM trades WHERE id = ?", [trade_id])
    if t.empty:
        raise ValueError(f"trade {trade_id} not found")
    t = t.iloc[0]
    mode = stop_mode or V("stop_mode", "lod")
    entry = float(t["entry"])
    stop = float(t["stop"]) if pd.notna(t["stop"]) and t["stop"] else None
    if mode == "lod" or stop is None:
        lod = con.execute("SELECT l FROM prices_adj WHERE symbol = ? AND date < CAST(? AS DATE) ORDER BY date DESC LIMIT 1",
                          [t["symbol"], t["entry_date"]]).fetchall()
        stop = float(lod[0][0]) if lod else (stop or entry * (1 - V("stop_pref_pct", 3.0) / 100))
    prof = con.execute('SELECT exit_lo_pct, exit_hi_pct FROM swing_profile WHERE symbol = ?', [t["symbol"]]).fetchall()
    lo, hi = (prof[0] if prof else V("exit_zone_default", [40, 50]))
    tm = con.execute("SELECT target_mult FROM market_gate WHERE date <= CAST(? AS DATE) ORDER BY date DESC LIMIT 1",
                     [t["entry_date"]]).fetchall()
    tm = float(tm[0][0]) if tm else 1.0
    lo, hi = float(lo) * tm, float(hi) * tm
    cap = (V("cap_gain_large_pct", 25) if (t.get("cap_bucket") == "large") else V("cap_gain_pct", 50)) * tm
    ladder = {"stop_initial": stop, "breakeven_at": entry * (1 + V("be_trigger_pct", 7.5) / 100),
              "sell_partial_at": entry * (1 + lo / 100), "exit_zone_high": entry * (1 + hi / 100), "cap_at": entry * (1 + cap / 100),
              "target_mult": tm}
    ucon = db.user_conn()
    try:
        ucon.execute("""INSERT INTO trade_plans (trade_id, stop_mode, stop_initial, be_trigger_pct, trail_ma, trail_ma_stretched, exit_lo_pct,
                        exit_hi_pct, partial_sell_pct, time_stop_days, ladder_json, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(trade_id) DO UPDATE SET stop_mode=excluded.stop_mode, stop_initial=excluded.stop_initial,
                        exit_lo_pct=excluded.exit_lo_pct, exit_hi_pct=excluded.exit_hi_pct, ladder_json=excluded.ladder_json,
                        updated_at=excluded.updated_at""",
                     (int(trade_id), mode, stop, V("be_trigger_pct", 7.5), V("trail_ma", 20), V("trail_ma_stretched", 10), lo, hi,
                      V("partial_sell_pct", 60), V("time_stop_days", 0), json.dumps(ladder), _now()))
        if not ucon.execute("SELECT 1 FROM position_lots WHERE trade_id = ?", (int(trade_id),)).fetchone():
            ucon.execute("INSERT INTO position_lots (trade_id, symbol, lot_no, entry_date, entry, qty, stop, status, updated_at) "
                         "VALUES (?,?,?,?,?,?,?,?,?)", (int(trade_id), t["symbol"], 1, t["entry_date"], entry, t["qty"], stop, "open", _now()))
        if not t["stop"] or pd.isna(t["stop"]):
            ucon.execute("UPDATE trades SET stop = ? WHERE id = ?", (stop, int(trade_id)))
        ucon.commit()
    finally:
        ucon.close()
    return ladder


def ladder_action(con: duckdb.DuckDBPyConnection, t: pd.Series, plan: dict, d) -> dict:
    """T2: one action per open position for date d, from the daily bars since entry."""
    px = con.execute("""SELECT date, o, h, l, c FROM prices_adj WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 260""",
                     [t["symbol"], d]).df().sort_values("date").reset_index(drop=True)
    if px.empty:
        return {"action": "HOLD", "reason": "no price data"}
    c = px["c"].to_numpy(float)
    s10 = pd.Series(c).rolling(int(V("trail_ma_stretched", 10))).mean().iloc[-1]
    s20 = pd.Series(c).rolling(int(V("trail_ma", 20))).mean().iloc[-1]
    since = px[px["date"] >= pd.Timestamp(t["entry_date"])]
    entry, stop = float(t["entry"]), float(t["stop"] or plan.get("stop_initial") or 0)
    last = px.iloc[-1]
    gain = last["c"] / entry - 1
    hi_since = since["h"].max() if not since.empty else last["h"]
    buf = V("trail_buffer_pct", 0.5) / 100
    lo_p, cap_p = plan.get("sell_partial_at"), plan.get("cap_at")
    partial_done = bool(t.get("partial_sold") or 0)
    stretched = (last["c"] / s20 - 1) * 100 >= V("stretch_ext_pct", 20) or gain * 100 >= V("stretch_gain_pct", 30)
    if last["l"] <= stop:
        return {"action": "EXIT_AT_CLOSE", "new_stop": stop, "rung": 0, "reason": f"low {last['l']:,.2f} touched the stop {stop:,.2f}"}
    if cap_p and last["h"] >= cap_p:
        return {"action": "EXIT_AT_CLOSE", "new_stop": None, "rung": 5, "reason": f"cap {cap_p:,.2f} reached: exit the rest or trail SMA10 tightly"}
    if lo_p and last["h"] >= lo_p and not partial_done:
        return {"action": "SELL_PARTIAL", "new_stop": max(stop, s10 * (1 - buf)), "rung": 4,
                "reason": f"exit zone {lo_p:,.2f} reached: sell {V('partial_sell_pct', 60)}%, trail the rest on SMA10"}
    if len(since) == 1 and last["l"] > stop and (entry - last["l"]) / entry * 100 <= V("stop_max_pct", 5.0):
        return {"action": "TIGHTEN_TO_LOD", "new_stop": float(last["l"]), "rung": 0, "reason": "entry day closed: stop to the entry-day low"}
    be_at = entry * (1 + V("be_trigger_pct", 7.5) / 100)
    if hi_since >= be_at and stop < entry:
        return {"action": "MOVE_TO_BE", "new_stop": entry, "rung": 1, "reason": f"high {hi_since:,.2f} ≥ +{V('be_trigger_pct', 7.5)}%: stop to cost"}
    if stop >= entry:  # after breakeven: trail on closes
        ma, name = (s10, "MA10") if stretched else (s20, "MA20")
        if pd.notna(ma) and last["c"] < ma * (1 - buf):
            return {"action": "EXIT_AT_CLOSE", "new_stop": None, "rung": 3 if stretched else 2,
                    "reason": f"close {last['c']:,.2f} below SMA{10 if stretched else 20} {ma:,.2f}"}
        trail = ma * (1 - buf) if pd.notna(ma) else stop
        if trail > stop:
            return {"action": f"TRAIL_{name}", "new_stop": round(float(trail), 2), "rung": 3 if stretched else 2,
                    "reason": f"trail {'SMA10 (stretched)' if stretched else 'SMA20'} on closing basis"}
    ts = int(V("time_stop_days", 0) or 0)
    if ts and len(since) >= ts and gain < 0.05:
        return {"action": "EXIT_AT_CLOSE", "new_stop": None, "rung": 0, "reason": f"time stop: under +5% after {ts} sessions"}
    return {"action": "HOLD", "new_stop": stop, "rung": 1 if stop >= entry else 0, "reason": "no rung change"}


def compute(con: duckdb.DuckDBPyConnection) -> int:
    """Nightly: plans for new trades, ladder actions, lot merges."""
    d = con.execute("SELECT max(date) FROM prices_adj").fetchall()[0][0]
    tr = open_trades()
    rows = []
    for _, t in tr.iterrows():
        pl = db.user_query("SELECT ladder_json FROM trade_plans WHERE trade_id = ?", [int(t["id"])])
        plan = json.loads(pl["ladder_json"].iloc[0]) if not pl.empty else build_plan(con, int(t["id"]))
        a = ladder_action(con, t, plan, d)
        gain = None
        last = con.execute("SELECT c FROM prices_adj WHERE symbol = ? AND date = ?", [t["symbol"], d]).fetchall()
        if last:
            gain = (last[0][0] / float(t["entry"]) - 1) * 100
        rows.append({"date": pd.Timestamp(d), "trade_id": int(t["id"]), "symbol": t["symbol"], "action": a["action"],
                     "new_stop": a.get("new_stop"), "rung": a.get("rung"), "gain_pct": gain, "reason": a["reason"], "updated_at": datetime.now()})
        _merge_lots(t, a)
    con.execute("DELETE FROM ladder_actions WHERE date = ?", [d])
    if rows:
        db.replace_rows(con, "ladder_actions", pd.DataFrame(rows), ["date", "trade_id"])
    return len(rows)


def _merge_lots(t: pd.Series, a: dict) -> None:
    """T3 merge rule: when the trailing level is above a lot's own stop, that lot joins the shared trail."""
    if not a["action"].startswith("TRAIL") or a.get("new_stop") is None:
        return
    ucon = db.user_conn()
    try:
        ucon.execute("UPDATE position_lots SET stop=?, status='merged', merged_into=?, updated_at=? WHERE trade_id=? AND status='open' AND stop < ?",
                     (a["new_stop"], int(t["id"]), _now(), int(t["id"]), a["new_stop"]))
        ucon.commit()
    finally:
        ucon.close()


def pyramid_check(con: duckdb.DuckDBPyConnection, trade_id: int) -> list[tuple[str, bool, str]]:
    """T3 permission: in profit with stop at or above breakeven, a new valid setup, the 'would I buy fresh?' test, risk cap."""
    t = db.user_query("SELECT * FROM trades WHERE id = ?", [trade_id]).iloc[0]
    d = con.execute("SELECT max(date) FROM setup_signals").fetchall()[0][0]
    last = con.execute("SELECT c FROM prices_adj WHERE symbol = ? ORDER BY date DESC LIMIT 1", [t["symbol"]]).fetchall()
    c = float(last[0][0]) if last else float(t["entry"])
    sig = con.execute("SELECT setup_type, valid, grade, late_flag FROM setup_signals WHERE symbol = ? AND date = ?", [t["symbol"], d]).df()
    gate = con.execute("SELECT final_state FROM market_gate ORDER BY date DESC LIMIT 1").fetchall()
    state = gate[0][0] if gate else "AMBER"
    valid = sig[sig["valid"]] if not sig.empty else sig
    grade = valid["grade"].iloc[0] if not valid.empty else (sig["grade"].iloc[0] if not sig.empty else None)
    lots = db.user_query("SELECT entry, stop, qty FROM position_lots WHERE trade_id = ?", [trade_id])
    open_risk = float(((lots["entry"] - lots["stop"]).clip(lower=0) * lots["qty"]).sum()) if not lots.empty else 0.0
    one_trade = float(config.get("risk.capital")) * float(config.get("risk.base_risk_pct")) / 100
    return [
        ("Position in profit", c > float(t["entry"]), f"last {c:,.2f} vs entry {float(t['entry']):,.2f}"),
        ("Stop at or above breakeven", float(t["stop"] or 0) >= float(t["entry"]), f"stop {float(t['stop'] or 0):,.2f}"),
        ("New valid setup on this stock", not valid.empty, ", ".join(valid["setup_type"]) if not valid.empty else "none today"),
        ("Grade B or better", grade in ("A", "B"), f"grade {grade or '–'}"),
        ("Not LATE", valid.empty or valid["late_flag"].isna().all(), ""),
        ("Market not RED (unless grade A)", state != "RED" or grade == "A", f"state {state}"),
        ("Open risk within cap after add-on", open_risk <= V("pyramid_risk_cap_mult", 1.0) * one_trade,
         f"open risk ₹{open_risk:,.0f} vs cap ₹{V('pyramid_risk_cap_mult', 1.0) * one_trade:,.0f}"),
    ]


def add_lot(trade_id: int, entry: float, qty: float, stop: float, entry_date: str) -> None:
    ucon = db.user_conn()
    try:
        n = ucon.execute("SELECT coalesce(max(lot_no), 0) FROM position_lots WHERE trade_id = ?", (trade_id,)).fetchone()[0]
        t = ucon.execute("SELECT symbol, entry, qty FROM trades WHERE id = ?", (trade_id,)).fetchone()
        ucon.execute("INSERT INTO position_lots (trade_id, symbol, lot_no, entry_date, entry, qty, stop, status, updated_at) "
                     "VALUES (?,?,?,?,?,?,?,?,?)", (trade_id, t[0], n + 1, entry_date, entry, qty, stop, "open", _now()))
        new_qty = float(t[2]) + qty
        avg = (float(t[1]) * float(t[2]) + entry * qty) / new_qty
        ucon.execute("UPDATE trades SET qty=?, entry=?, lot_count=?, updated_at=? WHERE id=?", (new_qty, round(avg, 2), n + 1, _now(), trade_id))
        ucon.commit()
    finally:
        ucon.close()

