"""Morning Briefing / Daily Execution Cockpit: one screen for the daily routine - posture & heat, position actions, tickets, events."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from swingdesk.core import config, db
from swingdesk.engines.v2 import manage as MG
from swingdesk.fetchers import global_cues
from ui import components as ui, data, shell
from ui.theme import C
from ui.v2 import gate_pill, grade_tag, latest_gate

ACTION_COLOR = {"HOLD": C["grey"], "TIGHTEN_TO_LOD": C["blue"], "MOVE_TO_BE": C["green"], "TRAIL_MA20": C["amber"],
                "TRAIL_MA10": C["amber"], "SELL_PARTIAL": C["green"], "EXIT_AT_CLOSE": C["red"]}


def render() -> None:
    ui.page_header("Start here", "Daily Cockpit · Morning Briefing",
                   "Your 15-minute daily routine on one screen: posture & heat, open position actions, and today's best tickets.")
    g = latest_gate()
    if g is None:
        ui.empty("Run the update first.", "No data yet")
        return
    d = pd.Timestamp(g["date"])
    with db.market(read_only=True) as con:
        cues = global_cues.summary(con)

    # 1. Posture, Streak & Portfolio Heat
    used = int(data.uq("SELECT count(*) n FROM trades WHERE entry_date = ?", str(d.date()))["n"].iloc[0])
    open_tr = MG.open_trades()
    capital = float(config.get("risk.capital"))
    heat_lim = float(config.get("risk.heat_limit_pct", 6.0))
    open_risk = float(((open_tr["entry"] - open_tr["stop"]).clip(lower=0) * open_tr["qty"]).sum()) if not open_tr.empty else 0.0
    heat_pct = (open_risk / capital * 100) if capital > 0 else 0.0
    streak = data.q("SELECT * FROM streak_state ORDER BY date DESC LIMIT 1")
    streak_txt = ""
    if not streak.empty:
        sr = streak.iloc[0]
        if sr["paused"]:
            streak_txt = f" · {ui.tag('STREAK PAUSED', C['red'])}"
        elif sr["size_mult"] < 1:
            streak_txt = f" · {ui.tag('SIZE HALVED', C['orange'])}"

    ui.html_block(f"<div class='sd-card' style='padding:14px 16px'><div style='display:flex;gap:12px;align-items:center;flex-wrap:wrap'>"
                  f"{gate_pill(g['final_state'])}<b>size ×{g['risk_mult']:g} · targets ×{g['target_mult']:g} · "
                  f"entries left {max(0, int(g['max_new_entries']) - used)}/{int(g['max_new_entries'])} · min grade {g['min_grade']} · "
                  f"heat {heat_pct:.1f}%/{heat_lim:.0f}% ({len(open_tr)} open)</b>{streak_txt}</div>"
                  f"<div style='margin-top:8px;font-size:13.5px'>"
                  + " · ".join(ui.esc(x) for x in g.get("reasons", [])) + f"</div><div class='mut' style='margin-top:6px;font-size:13px'>"
                  f"Global cues: {ui.esc(cues)}</div></div>")
    nav_c = st.columns([1.2, 1.2, 1.2, 3])
    if nav_c[0].button("Entry Tickets", icon=":material/confirmation_number:", width="stretch", key="br_go_en"):
        shell.go("entry"); st.rerun()
    if nav_c[1].button("Trade Ideas", icon=":material/lightbulb:", width="stretch", key="br_go_id"):
        shell.go("ideas"); st.rerun()
    if nav_c[2].button("Trade Plan", icon=":material/assignment:", width="stretch", key="br_go_pl"):
        shell.go("plan"); st.rerun()
    nav_c[3].caption("For fresh US-close values in the morning run:  python update.py --cues-only")

    ev = data.q("SELECT date, event, impact, note FROM event_calendar WHERE date BETWEEN ? AND ? + INTERVAL 5 DAY AND impact IN ('High','Medium') "
                "ORDER BY date", d, d)
    a, b = st.columns([1.25, 1])
    with a, ui.panel("Today's / tonight's order tickets", "", key="br_cards"):
        cards = data.q("SELECT * FROM entry_cards WHERE date = (SELECT max(date) FROM entry_cards) ORDER BY rank")
        if cards.empty:
            ui.empty("No tickets.")
        else:
            ui.table(cards[["rank", "symbol", "grade", "setup_type", "trigger", "cap_price", "proxy_stop", "stop_pct", "qty", "unified_score"]],
                     fmts={"grade": lambda v, r: grade_tag(v), "symbol": lambda v, r: f"<b style='font-family:var(--sans)'>{ui.esc(v)}</b>"},
                     numeric={"trigger", "cap_price", "proxy_stop", "stop_pct", "qty", "unified_score"})
        oc = data.q("SELECT * FROM entry_outcomes WHERE date = (SELECT max(date) FROM entry_outcomes)")
        if not oc.empty:
            f = oc[oc["filled"]]
            ui.html_block(f"<div class='sd-info' style='margin-top:8px'>Yesterday's plan: {len(f)} filled ({int(f['strong_start_flag'].sum())} STRONG), "
                          f"{int((~oc['filled'] & ~oc['gap_skip']).sum())} not triggered, {int(oc['gap_skip'].sum())} gapped past cap</div>")
    with b:
        with ui.panel("Open positions · actions due today", "", key="br_pos"):
            if open_tr.empty:
                ui.empty("No open positions.")
            else:
                la = data.q("SELECT * FROM ladder_actions WHERE date = (SELECT max(date) FROM ladder_actions)")
                for t in open_tr.itertuples():
                    act_df = la[la["trade_id"] == t.id] if not la.empty else pd.DataFrame()
                    act = act_df.iloc[0] if not act_df.empty else None
                    c1, c2 = st.columns([2.2, 1])
                    if act is not None:
                        c1.markdown(
                            f"**{ui.esc(t.symbol)}** {ui.tag(act['action'].replace('_', ' '), ACTION_COLOR.get(act['action'], C['amber']))} "
                            f"<span class='num'>{ui.fmt(act['gain_pct'], 1, pct=True, sign=True)}</span><br>"
                            f"<span class='mut' style='font-size:12px'>{ui.esc(act['reason'])}</span>", unsafe_allow_html=True)
                        if pd.notna(act["new_stop"]) and act["new_stop"] > float(t.stop or 0):
                            if c2.button("Apply stop", key=f"br_ap_{t.id}", width="stretch"):
                                db.user_exec("UPDATE trades SET stop=? WHERE id=?", [float(act["new_stop"]), int(t.id)])
                                st.rerun()
                        elif act["action"] == "SELL_PARTIAL" and not bool(getattr(t, "partial_sold", 0)):
                            if c2.button("Partial sold", key=f"br_ps_{t.id}", width="stretch"):
                                db.user_exec("UPDATE trades SET partial_sold=1 WHERE id=?", [int(t.id)])
                                st.rerun()
                    else:
                        c1.markdown(f"**{ui.esc(t.symbol)}** · {t.qty:g} @ ₹{t.entry:,.2f} (stop ₹{float(t.stop or 0):,.2f})")
        with ui.panel("Events", "", key="br_ev"):
            ui.table(ev, fmts={"impact": lambda v, r: ui.tag(v, C["red"] if v == "High" else C["amber"])}) if not ev.empty else ui.empty("No events.")
        dg = data.q("SELECT payload_json FROM digest ORDER BY date DESC LIMIT 1")
        if not dg.empty:
            with ui.panel("What changed", "", key="br_dg"):
                ui.html_block("<div style='font-size:13px;line-height:1.7'>" + "<br>".join(
                    f"• {ui.esc(x)}" for x in json.loads(dg["payload_json"].iloc[0]).get("lines", [])) + "</div>")
