"""Focus list (V2 F1-F4): the saved list of fast movers you work from, refreshed weekly."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from swingdesk.core import db
from swingdesk.engines.v2 import focus as F
from ui import components as ui, data, shell
from ui.theme import C
from ui.v2 import grade_tag


def _table(fl: pd.DataFrame, asof) -> pd.DataFrame:
    if fl.empty:
        return fl
    q = data.q("""SELECT q.symbol, q.pullback_grade grade, q.fast_score, q.quality_score, q.speed_tag, q.trap_flags, q.dots_90,
                         q.pullback_depth_pct, i.c, i.ema20, s.tightness_score, s.valid, s.setup_type, s.late_flag
                  FROM stock_quality q JOIN indicators i USING (symbol, date)
                  LEFT JOIN (SELECT * FROM setup_signals WHERE date = ?) s USING (symbol)
                  WHERE q.date = ?""", asof, asof)
    df = fl.merge(q, on="symbol", how="left")
    df["days"] = (pd.Timestamp(asof) - pd.to_datetime(df["first_seen"])).dt.days
    df["from_high"] = (df["c"] / df["list_high"] - 1) * 100
    return df


def render() -> None:
    ui.page_header("Trade", "Focus List", "Your saved list of fast movers. Scan weekly, then work only inside this list (mentor rule).")
    asof = data.q("SELECT max(date) d FROM stock_quality")["d"].iloc[0]
    if pd.isna(asof):
        ui.empty("Run the update first: the quality engine fills this list.", "No quality data yet")
        return
    fl = data.uq("SELECT * FROM focus_list")
    last = data.uq("SELECT date, detail FROM focus_events WHERE event = 'REFRESH' ORDER BY id DESC LIMIT 1")
    act = fl[fl["status"].isin(["active", "stopped_out", "resetup"])] if not fl.empty else fl
    c = st.columns([1, 1, 1, 1, 2.2])
    with c[0]:
        if st.button("Weekly refresh", type="primary", icon=":material/refresh:", width="stretch",
                     help="Run the mentor scans (S15, S16, plus S19 in weak markets), add new names, apply removal rules"):
            with st.spinner("Scanning…"), db.market(read_only=True) as con:
                st.session_state["focus_diff"] = F.refresh(con, asof)
            st.rerun()
    with c[1]:
        with st.popover("Rebuild list", icon=":material/restart_alt:", width="stretch"):
            st.caption("Archives the whole list and rebuilds it from the current scans. Use after a market crash.")
            if st.button("Yes, rebuild", key="fl_rebuild"):
                with db.market(read_only=True) as con:
                    st.session_state["focus_diff"] = F.refresh(con, asof, rebuild=True)
                st.rerun()
    with c[2]:
        with st.popover("Add by hand", icon=":material/add:", width="stretch"):
            sym = st.selectbox("Symbol", data.symbols()["symbol"].tolist(), key="fl_add_sym")
            why = st.text_input("Reason", key="fl_add_why")
            if st.button("Add", key="fl_add_btn", disabled=len(why.strip()) < 3):
                F.add_manual(sym, why.strip(), asof)
                st.rerun()
    with c[3]:
        with st.popover("Remove", icon=":material/remove:", width="stretch"):
            opts = act["symbol"].tolist() if not act.empty else []
            sym = st.selectbox("Symbol", opts, key="fl_rm_sym")
            why = st.text_input("Reason", key="fl_rm_why")
            if st.button("Remove", key="fl_rm_btn", disabled=not opts or len(why.strip()) < 3):
                F.remove_manual(sym, why.strip(), asof)
                st.rerun()
    with c[4]:
        if not last.empty:
            ui.html_block(f"<div class='mut' style='font-size:12.5px;padding-top:8px'>Last weekly refresh: <b style='color:var(--text)'>"
                          f"{ui.esc(last['date'].iloc[0])}</b> · data of {pd.Timestamp(asof):%d %b %Y}</div>")
    diff = st.session_state.pop("focus_diff", None) or (json.loads(last["detail"].iloc[0]) if not last.empty else None)
    if diff:
        ui.html_block("<div class='sd-info'>" + " · ".join(
            f"<b>{k}</b>: {', '.join(v[:15]) if v else '–'}" for k, v in diff.items() if isinstance(v, list)) + "</div>")

    df = _table(act, asof)
    n_valid = int(df["valid"].fillna(False).sum()) if not df.empty else 0
    ui.tiles([
        ui.tile("On the list", f"{len(act)}", "active + stopped-out + re-setup", C["amber"]),
        ui.tile("Valid setups today", f"{n_valid}", "tight day found (Day-5 engine)", C["green"]),
        ui.tile("Grade A / B", f"{int((df['grade'] == 'A').sum()) if not df.empty else 0} / {int((df['grade'] == 'B').sum()) if not df.empty else 0}",
                "pullback quality", C["blue"]),
        ui.tile("Removed (archive)", f"{len(fl) - len(act) if not fl.empty else 0}", "kept 90 days", C["grey"]),
    ], cols=4)
    tabs = st.tabs(["Active list", "Stopped-out & re-setup", "Archive", "Events"])
    with tabs[0]:
        a = df[df["status"] == "active"] if not df.empty else df
        if a.empty:
            ui.empty("Press Weekly refresh to build the list from the mentor scans.", "The list is empty")
        else:
            show = a.sort_values(["valid", "quality_score"], ascending=False)[
                ["symbol", "theme", "days", "grade", "fast_score", "quality_score", "tightness_score", "setup_type", "speed_tag",
                 "trap_flags", "from_high", "source_scan"]]
            ui.table(show.rename(columns={"days": "days on list", "fast_score": "fast", "quality_score": "quality",
                                          "tightness_score": "tightness", "setup_type": "setup today", "speed_tag": "speed",
                                          "trap_flags": "flags", "from_high": "vs list high", "source_scan": "source"}),
                     fmts={"grade": lambda v, r: grade_tag(v), "speed": lambda v, r: ui.tag(v, {"Fast": C["green"], "Slow": C["grey"]}.get(v, C["amber"])),
                           "flags": lambda v, r: ui.tag(v, C["red"]) if v else "", "vs list high": lambda v, r: ui.updown(v, 1),
                           "setup today": lambda v, r: ui.tag(v, C["green"]) if isinstance(v, str) and v else "<span class='mut'>–</span>",
                           "symbol": lambda v, r: f"<b style='font-family:var(--sans)'>{ui.esc(v)}</b>",
                           **{k: (lambda v, r: ui.fmt(v, 0)) for k in ("fast", "quality", "tightness")}},
                     numeric={"days on list", "fast", "quality", "tightness", "vs list high"}, height=520)
            b1, b2 = st.columns([1, 4])
            if b1.button("Review in Stock page", icon=":material/candlestick_chart:", key="fl_review"):
                syms = show["symbol"].tolist()
                shell.go("stock", stock_symbol=syms[0], stock_list=syms, stock_list_name="FOCUS LIST")
                st.rerun()
            b2.download_button("Export CSV", show.to_csv(index=False), "focus_list.csv", "text/csv", key="fl_csv")
    with tabs[1]:
        s = df[df["status"].isin(["stopped_out", "resetup"])] if not df.empty else df
        if s.empty:
            ui.empty("Stocks stopped out of a trade stay here for a possible re-entry (mentor rule).")
        else:
            ui.table(s[["symbol", "status", "resetup_level", "stop_outs", "grade", "tightness_score", "c"]],
                     fmts={"status": lambda v, r: ui.tag(v.upper().replace("_", " "), C["green"] if v == "resetup" else C["orange"]),
                           "grade": lambda v, r: grade_tag(v)})
    with tabs[2]:
        r = fl[fl["status"] == "removed"] if not fl.empty else fl
        if not r.empty:
            r = r[pd.to_datetime(r["removed_on"]) >= pd.Timestamp(asof) - pd.Timedelta(days=int(F.F("archive_days", 90)))]
        ui.table(r[["symbol", "first_seen", "removed_on", "remove_reason", "theme"]] if not r.empty else r)
    with tabs[3]:
        ev = data.uq("SELECT date, symbol, event, detail FROM focus_events WHERE symbol <> '*' ORDER BY id DESC LIMIT 200")
        ui.table(ev, fmts={"event": lambda v, r: ui.tag(v, {"ADDED": C["green"], "REMOVED": C["red"]}.get(v, C["amber"]))}, height=420)
