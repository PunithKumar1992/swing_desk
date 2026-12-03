"""3) Radar - which stocks and sectors suddenly woke up today?"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import components as ui, data, shell
from ui.theme import C

TYPES = ["AWAKE HC", "AWAKE", "QUIET BUILD", "BIG BUY", "BIG SELL"]


def render() -> None:
    ui.page_header('Market', 'Interest Radar', 'Which stocks and sectors suddenly woke up today after weeks of quiet?')
    dates = data.q("SELECT DISTINCT date FROM interest_signals ORDER BY date DESC LIMIT 130")["date"].tolist()
    if not dates:
        ui.empty("No radar signals yet. Run the update from the Data page (8).")
        return
    with ui.panel("Filters", "RDAR FLT"):
        f = st.columns([1.1, 1.6, 1, 1.2, 1.2, 0.8, 1.6])
        day = f[0].selectbox("Date", dates, format_func=lambda x: pd.Timestamp(x).strftime("%d-%b-%Y"), key="rd_date")
        types = f[1].multiselect("Signal", TYPES, default=["AWAKE HC", "AWAKE", "BIG BUY"], key="rd_types")
        min_rvol = f[2].number_input("Min rvol", 0.0, 20.0, 0.0, 0.5, key="rd_rvol")
        caps = f[3].multiselect("Cap", ["large", "mid", "small", "micro"], key="rd_caps")
        secs = data.q("SELECT DISTINCT sector FROM universe ORDER BY 1")["sector"].tolist()
        sec = f[4].multiselect("Sector", secs, key="rd_secs")
        fno_only = f[5].toggle("F&O only", key="rd_fno")
        quiet = f[6].toggle("Small-build mode (QUIET BUILD only)", key="rd_quiet")
    df = data.q("""SELECT s.*, u.name, coalesce(u.sector, 'Unmapped') sector, u.cap_bucket cap, u.is_fno, a.c, a.turnover
                   FROM interest_signals s LEFT JOIN universe u USING (symbol) LEFT JOIN prices_adj a USING (symbol, date)
                   WHERE s.date = ? ORDER BY s.score DESC""", day)
    if quiet:
        df = df[df["signal_type"] == "QUIET BUILD"]
    elif types:
        df = df[df["signal_type"].isin(types)]
    if min_rvol:
        df = df[df["rvol"] >= min_rvol]
    if caps:
        df = df[df["cap"].isin(caps)]
    if sec:
        df = df[df["sector"].isin(sec)]
    if fno_only:
        df = df[df["is_fno"].fillna(False)]

    awake = df[df["signal_type"].str.startswith("AWAKE")]
    clusters = awake.groupby("sector").agg(n=("symbol", "count"), syms=("symbol", lambda s: " ".join(s.head(6))),
                                           avg=("score", "mean")).sort_values("n", ascending=False)
    clusters = clusters[clusters.index != "Unmapped"]
    cards = st.columns(3)
    top = clusters.head(2)
    for i in range(2):
        with cards[i], ui.panel(f"Sector cluster {i + 1}", "RDAR CLS"):
            if i < len(top):
                name, r = top.index[i], top.iloc[i]
                lit = r["n"] >= 3
                ui.html_block(f"<div class='sd-card {'lit' if lit else ''}'><div class='t'>{ui.esc(name)}</div>"
                              f"<div><span class='key' style='font-size:22px;font-weight:700'>{int(r['n'])}</span> "
                              f"<span class='mut'>stocks woke up · avg score {r['avg']:.0f}</span></div>"
                              f"<div style='margin-top:4px'>{ui.esc(r['syms'])}</div>"
                              f"<div class='{'up' if lit else 'mut'}' style='font-size:11px;margin-top:3px'>"
                              f"{'CLUSTER — more reliable than any single stock' if lit else 'below cluster threshold (3)'}</div></div>")
            else:
                ui.empty("no second cluster today")
    with cards[2], ui.panel("Single stock alert", "RDAR TOP"):
        if df.empty:
            ui.empty("nothing matches the filters")
        else:
            r = df.iloc[0]
            ui.html_block(f"<div class='sd-card lit'><div class='t'>{ui.esc(r['symbol'])} <span class='mut' style='font-weight:400'>"
                          f"{ui.esc(r['name'] or '')}</span></div>"
                          f"<div>{ui.tag(r['signal_type'], C['amber'])} {ui.money_tag(r['money_type'])} {ui.tag(r['oi_signal'], C['yellow'])}</div>"
                          f"<div style='margin-top:4px'>score <span class='key'>{r['score']:.0f}</span> · rvol <b>{r['rvol']:.1f}x</b> · "
                          f"quiet <b>{int(r['dormant_days'])}</b> days · {ui.updown(r['ret_1'] * 100)}</div>"
                          f"<div class='mut' style='font-size:11px'>{ui.esc(r['sector'])} · {ui.esc(r['cap'])}</div></div>")

    with ui.panel(f"Interest radar · {len(df)} signals", "RDAR LST"):
        show = df[["symbol", "sector", "cap", "signal_type", "dormant_days", "rvol", "turnover_x", "deliv_pct", "deliv_x", "ticket_x",
                   "money_type", "oi_signal", "deal_flag", "ret_1", "turnover", "score"]].copy()
        show["ret_1"] = show["ret_1"] * 100
        show["turnover"] = show["turnover"] / 1e7
        ev = st.dataframe(show, hide_index=True, width="stretch", height=520, on_select="rerun",
                          selection_mode="single-row", key="rd_tbl",
                          column_config={
                              "signal_type": "signal", "dormant_days": st.column_config.NumberColumn("quiet d", format="%d"),
                              "rvol": st.column_config.NumberColumn(format="%.2fx"), "turnover_x": st.column_config.NumberColumn("turn x", format="%.2fx"),
                              "deliv_pct": st.column_config.NumberColumn("dlv %", format="%.0f"), "deliv_x": st.column_config.NumberColumn("dlv x", format="%.2fx"),
                              "ticket_x": st.column_config.NumberColumn("ticket x", format="%.2fx"), "money_type": "money",
                              "oi_signal": "futures OI", "deal_flag": "deal", "ret_1": st.column_config.NumberColumn("1D %", format="%+.2f"),
                              "turnover": st.column_config.NumberColumn("turn Cr", format="%.1f"),
                              "score": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100)})
        b1, b2, b3, _ = st.columns([1.2, 1.4, 1, 4])
        b3.download_button("EXPORT CSV", show.to_csv(index=False), f"radar_{pd.Timestamp(day):%Y%m%d}.csv", "text/csv", key="rd_exp")
        if b2.button("REVIEW ALL IN STOCK PAGE", key="rd_all", disabled=df.empty):
            shell.go("stock", stock_symbol=df["symbol"].iloc[0], stock_list=df["symbol"].tolist(), stock_list_name="RADAR")
            st.rerun()
        if ev and ev.selection and ev.selection.rows:
            s = show.iloc[ev.selection.rows[0]]["symbol"]
            if b1.button(f"OPEN {s}", type="primary", key="rd_open"):
                shell.go("stock", stock_symbol=s, stock_list=df["symbol"].tolist(), stock_list_name="RADAR")
                st.rerun()
        ui.html_block("<div class='mut' style='font-size:11px'>Money type uses free proxies only (rvol, average ticket size, "
                      "delivery %, close location). These are good hints, not proof of who bought.</div>")
