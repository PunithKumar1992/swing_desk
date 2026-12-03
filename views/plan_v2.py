"""Plan page, V2 additions: streak banner, checklist gate + record a trade from a ticket, ladder actions, pyramid lots."""
from __future__ import annotations

import json
from datetime import date

import pandas as pd
import streamlit as st

from swingdesk.core import db
from swingdesk.engines.v2 import discipline as DS, manage as MG
from ui import components as ui, data
from ui.theme import C

ACTION_COLOR = {"HOLD": C["grey"], "TIGHTEN_TO_LOD": C["blue"], "MOVE_TO_BE": C["green"], "TRAIL_MA20": C["amber"],
                "TRAIL_MA10": C["amber"], "SELL_PARTIAL": C["green"], "EXIT_AT_CLOSE": C["red"]}


def streak_banner() -> None:
    s = data.q("SELECT * FROM streak_state ORDER BY date DESC LIMIT 1")
    if s.empty:
        return
    r = s.iloc[0]
    if r["paused"]:
        ui.html_block(f"<div class='sd-warn' style='font-size:14px'><b>Streak controller: PAUSED</b> after {int(r['consec_losses'])} losses in a row. "
                      f"No new entries until {pd.Timestamp(r['pause_until']):%d %b %Y}. Review the journal instead.</div>")
    elif r["size_mult"] < 1:
        ui.html_block(f"<div class='sd-warn'><b>Size halved</b>: {int(r['consec_losses'])} losses in a row. Two winners restore normal size.</div>")
    if r["note"]:
        ui.html_block(f"<div class='sd-info'>{ui.esc(r['note'])}</div>")


def record_from_ticket() -> None:
    d = data.q("SELECT max(date) d FROM entry_cards")["d"].iloc[0]
    cards = data.q("SELECT * FROM entry_cards WHERE date = ? ORDER BY rank", d) if pd.notna(d) else pd.DataFrame()
    with ui.panel("Record a trade (checklist gate)", "", key="v2_record",
                  sub="Pick the ticket that filled. Hard fails block the trade unless you write an override reason."):
        if cards.empty:
            ui.empty("No tickets tonight. Trades can still be added in Backtest & Journal.")
            return
        c = st.columns([1.2, 1, 1, 1, 1])
        sym = c[0].selectbox("Ticket", cards["symbol"].tolist(), key="rec_sym")
        card = cards[cards["symbol"] == sym].iloc[0]
        entry = c[1].number_input("Fill price", 0.0, 1e7, float(card["trigger"] or card["cap_price"]), key=f"rec_e_{sym}")
        stop = c[2].number_input("Stop", 0.0, 1e7, float(card["proxy_stop"]), key=f"rec_s_{sym}")
        qty = c[3].number_input("Quantity", 0, 10**8, int(card["qty"]), key=f"rec_q_{sym}")
        ed = c[4].date_input("Fill date", date.today(), key="rec_d")
        thesis = st.text_input("One-line thesis (why this trade?)", key=f"rec_th_{sym}")
        with db.market(read_only=True) as con:
            items = DS.checklist(con, sym, thesis)
        hard_fail = [i for i in items if i["type"] == "Hard" and not i["pass"]]
        ui.table(pd.DataFrame(items), fmts={"pass": lambda v, r: ui.tag("PASS", C["green"]) if v else ui.tag("FAIL", C["red"] if r["type"] == "Hard" else C["orange"]),
                                            "type": lambda v, r: f"<span style='color:{C['red'] if v == 'Hard' else C['amber']}'>{v}</span>"})
        override = ""
        if hard_fail:
            override = st.text_input(f"{len(hard_fail)} hard fail(s). Override reason (at least {DS.D('override_min_chars', 10)} characters)",
                                     key=f"rec_ov_{sym}")
        allowed = not hard_fail or len(override.strip()) >= int(DS.D("override_min_chars", 10))
        ps = DS.process_score(items, overrides=1 if hard_fail else 0)
        st.caption(f"Process score if recorded now: {ps:.0f}/100")
        if st.button("Add to plan", type="primary", disabled=not allowed or qty <= 0, key="rec_go"):
            cid = DS.save_checklist(sym, items, override.strip(), thesis)
            with db.market(read_only=True) as con:
                tid = DS.record_trade(con, sym, entry, stop, qty, ed.isoformat(), card["setup_type"], cid, items, override.strip(), thesis)
            st.toast(f"Trade #{tid} recorded with its ladder plan", icon=":material/check:")
            st.rerun()


def positions() -> None:
    tr = MG.open_trades()
    with ui.panel("Open positions · tonight's ladder actions", "", key="v2_positions",
                  sub="Rungs: stop at entry-day low → breakeven at +7.5% → trail SMA20 on closes → SMA10 when stretched → sell 60% in the exit zone"):
        if tr.empty:
            ui.empty("No open positions.")
            return
        la = data.q("SELECT * FROM ladder_actions WHERE date = (SELECT max(date) FROM ladder_actions)")
        plans = data.uq("SELECT trade_id, ladder_json FROM trade_plans")
        for t in tr.itertuples():
            a = la[la["trade_id"] == t.id]
            act = a.iloc[0] if not a.empty else None
            pl = plans[plans["trade_id"] == t.id]
            lad = json.loads(pl["ladder_json"].iloc[0]) if not pl.empty else {}
            c = st.columns([1.3, 2.2, 1.1, 1.1])
            c[0].markdown(f"<b style='font-size:15px'>{ui.esc(t.symbol)}</b><br><span class='mut'>#{t.id} · {t.qty:g} @ ₹{t.entry:,.2f}</span>",
                          unsafe_allow_html=True)
            if act is not None:
                c[1].markdown(f"{ui.tag(act['action'].replace('_', ' '), ACTION_COLOR.get(act['action']))} "
                              f"<span class='mut'>{ui.esc(act['reason'])}</span><br>"
                              f"<span class='num' style='font-size:12.5px'>stop ₹{float(t.stop or 0):,.2f}"
                              f"{' → ₹' + format(act['new_stop'], ',.2f') if pd.notna(act['new_stop']) and act['new_stop'] != t.stop else ''}"
                              f" · gain {ui.fmt(act['gain_pct'], 1, pct=True, sign=True)}</span>", unsafe_allow_html=True)
            else:
                c[1].markdown("<span class='mut'>no action yet (computed by tonight's update)</span>", unsafe_allow_html=True)
            if act is not None and pd.notna(act["new_stop"]) and act["new_stop"] > float(t.stop or 0):
                if c[2].button("Apply new stop", key=f"ap_{t.id}", width="stretch"):
                    db.user_exec("UPDATE trades SET stop=? WHERE id=?", [float(act["new_stop"]), int(t.id)])
                    st.rerun()
            if act is not None and act["action"] == "SELL_PARTIAL":
                if c[3].button("Mark partial sold", key=f"ps_{t.id}", width="stretch"):
                    db.user_exec("UPDATE trades SET partial_sold=1 WHERE id=?", [int(t.id)])
                    st.rerun()
            with c[3].popover("Close", width="stretch"):
                xp = st.number_input("Exit price", 0.0, 1e7, float(t.entry), 0.05, key=f"cl_x_{t.id}")
                xd = st.date_input("Exit date", date.today(), key=f"cl_d_{t.id}")
                rsn = st.selectbox("Reason", ["stop", "breakeven stop", "trail SMA20", "trail SMA10",
                                              "target / sell into strength", "time stop", "discretionary"], key=f"cl_r_{t.id}")
                mst = st.multiselect("Mistakes", DS.MISTAKES, key=f"cl_m_{t.id}")
                if st.button("Confirm close", type="primary", disabled=xp <= 0, key=f"cl_go_{t.id}"):
                    DS.close_trade(int(t.id), float(xp), xd.isoformat(), 0.0, rsn, mst, 0, None)
                    st.toast(f"Closed #{t.id} {t.symbol}", icon=":material/check:")
                    st.rerun()
            if lad:
                ui.html_block("<div class='mut num' style='font-size:12px;margin:-4px 0 8px 0'>" + " · ".join(
                    f"{k.replace('_', ' ')} ₹{v:,.2f}" for k, v in lad.items() if isinstance(v, (int, float)) and k != "target_mult") + "</div>")
        with st.expander("Pyramid (add to a winner)"):
            tid = st.selectbox("Position", tr["id"].tolist(), format_func=lambda i: f"#{i} {tr.loc[tr['id'] == i, 'symbol'].iloc[0]}", key="py_id")
            with db.market(read_only=True) as con:
                checks = MG.pyramid_check(con, int(tid))
            ui.table(pd.DataFrame(checks, columns=["condition", "ok", "detail"]),
                     fmts={"ok": lambda v, r: ui.tag("PASS", C["green"]) if v else ui.tag("FAIL", C["red"])})
            ok = all(c_[1] for c_ in checks)
            c = st.columns(4)
            e = c[0].number_input("Add-on price", 0.0, 1e7, 0.0, key="py_e")
            q = c[1].number_input("Qty", 0, 10**8, 0, key="py_q")
            s = c[2].number_input("Its own stop", 0.0, 1e7, 0.0, key="py_s")
            if c[3].button("Add lot", disabled=not ok or not (e and q and s), key="py_go"):
                MG.add_lot(int(tid), e, q, s, date.today().isoformat())
                st.rerun()
            lots = data.uq("SELECT lot_no, entry_date, entry, qty, stop, status FROM position_lots WHERE trade_id = ?", int(tid))
            ui.table(lots)


def render_top() -> None:
    streak_banner()
    a, b = st.columns([1, 1.1])
    with a:
        record_from_ticket()
    with b:
        positions()
