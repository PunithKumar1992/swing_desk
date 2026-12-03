"""V2 Y5 what-changed digest: today's run compared with the previous one, in plain sentences (Pulse, report, Telegram)."""
from __future__ import annotations

import json
from datetime import datetime

import duckdb
import pandas as pd

from ...core import db


def _q(con, sql, params=None) -> pd.DataFrame:
    try:
        return con.execute(sql, params or []).df()
    except duckdb.Error:
        return pd.DataFrame()


def build(con: duckdb.DuckDBPyConnection, d=None) -> dict:
    d = d or con.execute("SELECT max(date) FROM market_gate").fetchall()[0][0]
    if d is None:
        return {}
    lines, p = [], {"date": str(d)}
    g = _q(con, "SELECT date, final_state, reasons_json, max_new_entries FROM market_gate WHERE date <= ? ORDER BY date DESC LIMIT 2", [d])
    if not g.empty:
        now = g.iloc[0]
        p["state"] = now["final_state"]
        if len(g) > 1 and g.iloc[1]["final_state"] != now["final_state"]:
            why = json.loads(now["reasons_json"] or "{}").get("reasons", [])
            lines.append(f"Market state changed {g.iloc[1]['final_state']} → {now['final_state']}" + (f" ({why[0]})" if why else ""))
        else:
            lines.append(f"Market state {now['final_state']} (unchanged); up to {int(now['max_new_entries'])} new entries")
    ev = db.user_query("SELECT symbol, event, detail FROM focus_events WHERE date = ? AND symbol <> '*'", [str(pd.Timestamp(d).date())])
    for kind, label in (("ADDED", "Added to focus list"), ("REMOVED", "Removed from focus list"), ("STOPPED_OUT", "Stopped out (kept for re-entry)"),
                        ("RESETUP", "Re-set up after a stop-out")):
        s = ev[ev["event"] == kind]["symbol"].tolist() if not ev.empty else []
        if s:
            lines.append(f"{label}: {', '.join(s[:12])}{'…' if len(s) > 12 else ''}")
            p[kind.lower()] = s
    cards = _q(con, "SELECT symbol, grade, resetup FROM entry_cards WHERE date = ? ORDER BY rank", [d])
    if not cards.empty:
        lines.append(f"Tonight's order tickets: {', '.join(cards['symbol'].head(8))}")
        p["cards"] = cards["symbol"].tolist()
    oc = _q(con, "SELECT symbol, filled, gap_skip, strong_start_flag, open_eq_low FROM entry_outcomes WHERE date = ?", [d])
    if not oc.empty:
        f = oc[oc["filled"]]
        strong = f[f["strong_start_flag"]]
        lines.append(f"Yesterday's plan: {len(f)} filled ({len(strong)} STRONG, {int(f['open_eq_low'].sum())} A+), "
                     f"{int((~oc['filled'] & ~oc['gap_skip']).sum())} not triggered, {int(oc['gap_skip'].sum())} gapped past cap")
    la = _q(con, "SELECT symbol, action, new_stop FROM ladder_actions WHERE date = ? AND action <> 'HOLD'", [d])
    for r in la.itertuples():
        lines.append(f"Position {r.symbol}: {r.action.replace('_', ' ').lower()}" + (f" → stop {r.new_stop:,.2f}" if pd.notna(r.new_stop) else ""))
    stq = _q(con, "SELECT size_mult, paused, consec_losses FROM streak_state WHERE date <= ? ORDER BY date DESC LIMIT 2", [d])
    if len(stq) == 2 and (stq.iloc[0]["size_mult"] != stq.iloc[1]["size_mult"] or stq.iloc[0]["paused"] != stq.iloc[1]["paused"]):
        s0 = stq.iloc[0]
        lines.append("Streak rule: " + ("PAUSED — no new entries" if s0["paused"] else f"size ×{s0['size_mult']:g}") +
                     f" after {int(s0['consec_losses'])} losses in a row")
    evs = _q(con, "SELECT date, event FROM event_calendar WHERE impact = 'High' AND date BETWEEN ? AND ? + INTERVAL 4 DAY", [d, d])
    if not evs.empty:
        lines.append("Upcoming high-impact events: " + ", ".join(f"{pd.Timestamp(r.date):%d %b} {r.event}" for r in evs.itertuples()))
    p["lines"] = lines
    return p


def compute(con: duckdb.DuckDBPyConnection) -> int:
    p = build(con)
    if not p:
        return 0
    df = pd.DataFrame([{"date": pd.Timestamp(p["date"]), "payload_json": json.dumps(p, default=str), "updated_at": datetime.now()}])
    db.replace_rows(con, "digest", df, ["date"])
    return len(p.get("lines", []))
