"""Entry (V2 E1-E4): tonight's order tickets ranked by unified score, and how yesterday's plan played out."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from swingdesk.core import config, db
from swingdesk.engines.v2 import entry as E
from ui import components as ui, data, shell
from ui.theme import C
from ui.v2 import gate_pill, grade_tag, latest_gate, n_text


def render() -> None:
    ui.page_header("Trade", "Entry Tickets", "Tonight's buy-stop orders for the best tight setups, and how yesterday's orders did.")
    g = latest_gate()
    d = data.q("SELECT max(date) d FROM entry_cards")["d"].iloc[0]
    if g is None:
        ui.empty("Run the update first.", "No market gate yet")
        return
    used = data.uq("SELECT count(*) n FROM trades WHERE entry_date = ?", str(pd.Timestamp(g["date"]).date()))["n"].iloc[0]
    ui.html_block(f"<div class='sd-card' style='padding:12px 16px;display:flex;gap:14px;align-items:center;flex-wrap:wrap'>"
                  f"{gate_pill(g['final_state'])}<span>Entries budget: <b>{int(g['max_new_entries'])}</b> per day "
                  f"(<b>{int(used)}</b> recorded today) · size ×{g['risk_mult']:g} · min grade <b>{g['min_grade']}</b></span>"
                  f"<span class='mut' style='font-size:12.5px'>Place these as stop-limit day orders after the close or pre-open. "
                  f"Nothing to watch during the day.</span></div>")
    t1, t2, t3, t4 = st.tabs(["Tonight's tickets", "Pre-open / 5-min check", "Yesterday's plan", "Evidence"])
    with t1:
        cards = data.q("SELECT * FROM entry_cards WHERE date = ? ORDER BY rank", d) if pd.notna(d) else pd.DataFrame()
        if cards.empty:
            ui.empty("No focus-list stock has a valid tight setup tonight. Waiting is a position too.", "No tickets tonight")
        else:
            st.download_button("Export orders (CSV)", cards[["symbol", "qty", "trigger", "cap_price", "proxy_stop", "setup_type", "grade"]]
                               .rename(columns={"cap_price": "limit", "proxy_stop": "stop"}).to_csv(index=False),
                               f"orders_{pd.Timestamp(d):%Y%m%d}.csv", "text/csv", icon=":material/download:", key="en_csv")
            for r in cards.itertuples():
                greyed = r.wide_stop_flag == "SKIP_OR_OVERRIDE"
                reasons = json.loads(r.reasons_json or "[]")
                sec_blk = any("blocked: sector" in x for x in reasons)
                earn_soon = any("earnings in " in x for x in reasons)
                with ui.panel(f"#{r.rank}  {r.symbol}", "", key=f"card_{r.symbol}",
                              sub=f"{r.setup_type} · {r.theme or ''} · unified score {r.unified_score:.0f}"):
                    ui.html_block(
                        f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px{';opacity:.55' if greyed or sec_blk else ''}'>{grade_tag(r.grade)}"
                        f"{ui.tag('RESETUP', C['green']) if r.resetup else ''}"
                        f"{ui.tag('WIDE STOP', C['orange']) if r.wide_stop_flag == 'WIDE' else ''}"
                        f"{ui.tag('SKIP OR OVERRIDE', C['red']) if greyed else ''}"
                        f"{ui.tag('SECTOR CAP', C['red']) if sec_blk else ''}"
                        f"{ui.tag('EARNINGS SOON', C['orange']) if earn_soon else ''}</div>")
                    a, b = st.columns([1.1, 1])
                    with a:
                        ui.tiles([ui.tile("Trigger (buy-stop)", f"₹{r.trigger:,.2f}" if pd.notna(r.trigger) else "next open", "today's high + 1 tick", C["blue"]),
                                  ui.tile("Limit (price cap)", f"₹{r.cap_price:,.2f}", f"max pay ₹{r.max_pay:,.2f}", C["amber"]),
                                  ui.tile("Stop", f"₹{r.proxy_stop:,.2f}", f"{r.stop_pct:.2f}% below trigger", C["red"]),
                                  ui.tile("Quantity", f"{r.qty:,}", f"risk ₹{r.risk_amt:,.0f}", C["green"])], cols=2)
                    with b:
                        st.code(r.order_text, language=None, wrap_lines=True)
                        if reasons:
                            ui.html_block("<div style='font-size:12.5px;line-height:1.6'>" + "<br>".join(f"• {ui.esc(x)}" for x in reasons) + "</div>")
                        if st.button("Open chart", key=f"en_open_{r.symbol}", icon=":material/candlestick_chart:"):
                            shell.go("stock", stock_symbol=r.symbol, stock_list=cards["symbol"].tolist(), stock_list_name="ENTRY TICKETS")
                            st.rerun()
    with t2:
        cards2 = data.q("SELECT * FROM entry_cards WHERE date = ? ORDER BY rank", d) if pd.notna(d) else pd.DataFrame()
        if cards2.empty:
            ui.empty("No tickets available to check.", "No tickets")
        else:
            st.caption("Use at 9:07–9:20 AM: enter today's pre-open / opening price and first-5-min volume to verify gap & volume pace before committing capital.")
            sym_pick = st.selectbox("Ticket", cards2["symbol"].tolist(), key="po_sym")
            row = cards2[cards2["symbol"] == sym_pick].iloc[0]
            px = data.q("SELECT c, vol_sma20 FROM indicators WHERE symbol = ? ORDER BY date DESC LIMIT 1", sym_pick)
            prev_c = float(px["c"].iloc[0]) if not px.empty and pd.notna(px["c"].iloc[0]) else float(row["trigger"] or row["cap_price"])
            vol20 = float(px["vol_sma20"].iloc[0]) if not px.empty and pd.notna(px["vol_sma20"].iloc[0]) else 0.0
            c1, c2, c3 = st.columns(3)
            open_px = c1.number_input("Today's open / LTP (₹)", 0.01, 1e7, float(row["trigger"] or prev_c), 0.05, key=f"po_op_{sym_pick}")
            f5_vol = c2.number_input("First-5-min volume (shares)", 0, 10**9, 0, 1000, key=f"po_vol_{sym_pick}")
            max_gap = float(config.get_v2("entry.max_gap_pct", 6.0))
            min_f5 = float(config.get_v2("entry.first5_min_pct", 10.0))
            strong_f5 = float(config.get_v2("entry.first5_strong_pct", 12.0))
            gap_pct = (open_px / prev_c - 1) * 100 if prev_c else 0.0
            cap_px = float(row["cap_price"])
            stop_px = float(row["proxy_stop"])
            f5_pct = (f5_vol / vol20 * 100) if vol20 > 0 else 0.0
            new_stop_pct = (open_px - stop_px) / open_px * 100 if open_px > 0 else 0.0
            risk_amt = float(row["risk_amt"]) if pd.notna(row["risk_amt"]) and row["risk_amt"] > 0 else float(config.get("risk.capital")) * float(config.get("risk.base_risk_pct")) / 100
            adj_qty = int(risk_amt // (open_px - stop_px)) if open_px > stop_px else 0
            if open_px > cap_px or gap_pct > max_gap:
                verdict_tag = ui.tag("GAPPED PAST CAP — SKIP", C["red"])
            elif open_px <= stop_px:
                verdict_tag = ui.tag("BELOW STOP — INVALID", C["red"])
            else:
                verdict_tag = ui.tag("GAP OK — VALID", C["green"])
            vol_tag = (ui.tag(f"STRONG 5M ({f5_pct:.1f}% ADV)", C["green"]) if f5_pct >= strong_f5
                       else ui.tag(f"PASS 5M ({f5_pct:.1f}% ADV)", C["blue"]) if f5_pct >= min_f5
                       else ui.tag(f"LIGHT 5M ({f5_pct:.1f}% ADV)", C["amber"]) if f5_vol > 0 else ui.tag("ENTER 5M VOL", C["grey"]))
            c3.markdown(f"<div style='padding-top:24px'>{verdict_tag} {vol_tag}</div>", unsafe_allow_html=True)
            ui.tiles([
                ui.tile("Gap vs prev close", f"{gap_pct:+.2f}%", f"max {max_gap:.1f}% · prev ₹{prev_c:,.2f}", C["green"] if gap_pct <= max_gap else C["red"]),
                ui.tile("Open vs cap", f"₹{open_px:,.2f}", f"cap ₹{cap_px:,.2f}", C["green"] if open_px <= cap_px else C["red"]),
                ui.tile("Stop distance at open", f"{new_stop_pct:.2f}%", f"stop ₹{stop_px:,.2f}", C["amber"] if new_stop_pct > 5 else C["green"]),
                ui.tile("Adjusted qty", f"{adj_qty:,}", f"plan qty {int(row['qty']):,}", C["blue"]),
            ], cols=4)
    with t3:
        oc = data.q("SELECT * FROM entry_outcomes WHERE date = (SELECT max(date) FROM entry_outcomes) ORDER BY filled DESC")
        if oc.empty:
            ui.empty("Tomorrow evening this tab shows how tonight's orders would have played out.", "No verified orders yet")
        else:
            f = oc[oc["filled"]]
            ui.html_block(f"<div class='sd-info'>Plan of {pd.Timestamp(oc['card_date'].iloc[0]):%d %b}: <b>{len(f)}</b> filled "
                          f"({int(f['strong_start_flag'].sum())} STRONG, {int(f['open_eq_low'].sum())} A+), "
                          f"<b>{int((~oc['filled'] & ~oc['gap_skip']).sum())}</b> not triggered, <b>{int(oc['gap_skip'].sum())}</b> gapped past cap</div>")

            def status(v, r):
                if r["gap_skip"]:
                    return ui.tag("GAPPED PAST CAP", C["orange"])
                if not r["filled"]:
                    return ui.tag("NOT TRIGGERED", C["grey"])
                tags = ui.tag("FILLED", C["green"])
                if r["strong_start_flag"] and r["vol_flag"]:
                    tags += ui.tag("STRONG", C["green"])
                if r["open_eq_low"]:
                    tags += ui.tag("A+", C["amber"])
                return tags
            oc["status"] = [status(None, r) for _, r in oc.iterrows()]
            ui.table(oc[["symbol", "status", "trigger", "cap_price", "open", "high", "low", "close", "fill_price", "rvol", "stop_hit", "r_1d", "r_5d"]],
                     fmts={"status": lambda v, r: v, "r_1d": lambda v, r: ui.updown(v, 2, False), "r_5d": lambda v, r: ui.updown(v, 2, False),
                           "rvol": lambda v, r: ui.fmt(v, 2), "stop_hit": lambda v, r: ui.tag("STOP HIT", C["red"]) if v else ""},
                     numeric={"trigger", "cap_price", "open", "high", "low", "close", "fill_price", "rvol", "r_1d", "r_5d"})
    with t4:
        with db.market(read_only=True) as con:
            ev = E.evidence(con)
        if ev.empty:
            ui.empty("Evidence builds up night by night as orders are verified.")
        else:
            ev["result"] = [n_text(n, f"win {w:.0f}% · {x:+.2f}R" if pd.notna(w) else "–") for n, w, x in zip(ev["n"], ev["win_rate"], ev["expectancy_r"])]
            ui.table(ev[["group", "result"]], fmts={"result": lambda v, r: v})
            st.caption("Does the mentor's strong-start test add edge? Compare 'STRONG start' with 'not strong' once each has 30+ fills.")
