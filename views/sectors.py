"""2) Sectors - where is money flowing, which sector is strong or weak?"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import charts, components as ui, data, shell
from ui.theme import C


def render() -> None:
    ui.page_header('Market', 'Sector Rotation', 'Where is money flowing, and which sectors are strong or weak right now?')
    d = data.q("SELECT max(date) d FROM sector_daily")["d"].iloc[0]
    if pd.isna(d):
        ui.empty("No sector data yet. Run the update from the Data page (8).")
        return
    dates = data.q("SELECT DISTINCT date FROM sector_daily ORDER BY date DESC LIMIT 260")["date"].tolist()
    top = st.columns([1.2, 1.2, 4])
    day = top[0].selectbox("Date", dates, index=0, format_func=lambda x: pd.Timestamp(x).strftime("%d-%b-%Y"), key="sec_date")
    trail_n = top[1].slider("Trail (weekly points)", 2, 10, 5, key="sec_trail")
    sd = data.q("SELECT * FROM sector_daily WHERE date = ? ORDER BY interest_score DESC", day)
    hist = data.q("SELECT sector, date, rs_ratio, rs_momentum FROM sector_daily WHERE date <= ? AND date >= ? - INTERVAL 120 DAY",
                  day, day)
    # one point per week, newest last
    wk = sorted(hist["date"].unique())[::-1][::5][:trail_n]
    trails = hist[hist["date"].isin(wk)]
    sel = st.session_state.get("sec_selected")
    if sel not in set(sd["sector"]):
        sel = None

    c1, c2 = st.columns([1, 1.25])
    with c1, ui.panel("Rotation map (RRG)", "SECT RRG"):
        ev = st.plotly_chart(charts.rrg(sd.dropna(subset=["rs_ratio", "rs_momentum"]), trails, height=520, highlight=sel),
                             width="stretch", config=charts.CONFIG, on_select="rerun", selection_mode="points", key="rrg_sel")
        try:
            pts = ev.selection.points if ev and ev.selection else []
            if pts and pts[0].get("text"):
                st.session_state["sec_selected"] = pts[0]["text"]
                sel = pts[0]["text"]
        except AttributeError:
            pass
        ui.html_block("<div class='mut' style='font-size:11px'>Improving → Leading = money entering · Weakening → Lagging = money leaving. "
                      "Click a sector point (or a table row) to drill down.</div>")
    with c2, ui.panel("Sector table · sorted by Sector Interest Score", "SECT TBL"):
        view = sd[["sector", "quadrant", "ret_1d", "ret_5d", "ret_21d", "ret_63d", "adv", "dec", "pct_above50", "turnover_ratio",
                   "deliv_chg", "wake_count", "interest_score", "sudden_flag", "members"]].copy()
        disp = view.rename(columns={"ret_1d": "1D", "ret_5d": "1W", "ret_21d": "1M", "ret_63d": "3M", "pct_above50": ">50DMA",
                                    "turnover_ratio": "turn x", "deliv_chg": "dlv chg", "wake_count": "wake", "interest_score": "interest",
                                    "sudden_flag": "flag", "members": "n"})
        disp.insert(6, "A/D", "")
        ev2 = st.dataframe(
            disp.drop(columns=["adv", "dec"]).assign(flag=disp["flag"].map(lambda x: "SUDDEN" if x else "")),
            hide_index=True, width="stretch", height=520, on_select="rerun", selection_mode="single-row", key="sec_tbl",
            column_config={
                "1D": st.column_config.NumberColumn(format="%+.2f%%"), "1W": st.column_config.NumberColumn(format="%+.2f%%"),
                "1M": st.column_config.NumberColumn(format="%+.1f%%"), "3M": st.column_config.NumberColumn(format="%+.1f%%"),
                ">50DMA": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
                "A/D": None, "turn x": st.column_config.NumberColumn(format="%.2fx"), "dlv chg": st.column_config.NumberColumn(format="%+.1f"),
                "interest": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
            })
        if ev2 and ev2.selection and ev2.selection.rows:
            sel = disp.iloc[ev2.selection.rows[0]]["sector"]
            st.session_state["sec_selected"] = sel
        ui.section("Advance / decline per sector")
        ad = pd.DataFrame({"sector": sd["sector"], "advances vs declines": list(zip(sd["adv"], sd["dec"]))})
        ui.table(ad,
                 fmts={"advances vs declines": lambda v, r: ui.ad_bar(*v)}, height=240)

    if not sel:
        ui.empty("Select a sector on the map or in the table to see its stocks.")
        return
    row = sd[sd["sector"] == sel].iloc[0]
    with ui.panel(f"Drill-down · {sel}", "SECT DRL"):
        ui.tiles([
            ui.tile("Quadrant", ui.quad_tag(row["quadrant"]), f"RS-Ratio {row['rs_ratio']:.2f} · Mom {row['rs_momentum']:.2f}"),
            ui.tile("1D / 1M", f"{ui.updown(row['ret_1d'])} / {ui.updown(row['ret_21d'], 1)}", f"index {row['idx_value']:.1f}"),
            ui.tile("Adv / Dec", ui.ad_bar(row["adv"], row["dec"]), f"{row['adv_pct']:.0f}% advancing"),
            ui.tile("Turnover x", f"{row['turnover_ratio']:.2f}x", f"delivery {row['deliv_chg']:+.1f} pts", C["yellow"]),
            ui.tile("Wake-ups", f"{int(row['wake_count'])}", f"big buy {ui.crore(row['big_buy_turnover'])}", C["green"]),
            ui.tile("Interest score", f"{row['interest_score']:.0f}", "SUDDEN INTEREST" if row["sudden_flag"] else "", C["orange"] if row["sudden_flag"] else C["amber"]),
        ], cols=6)
        stocks = data.q("""
            SELECT i.symbol, u.name, u.cap_bucket cap, r.rs_rating rs, r.rs_chg_21 rs_chg, i.ret_1 * 100 AS d1, i.ret_21 * 100 AS m1,
                   i.rvol, a.deliv_pct dlv, s.money_type, s.signal_type, i.stage, i.liquid,
                   (SELECT string_agg(screen_id, ' ') FROM screen_results x WHERE x.symbol = i.symbol AND x.date = i.date) hits
            FROM indicators i JOIN universe u USING (symbol) JOIN prices_adj a USING (symbol, date)
            LEFT JOIN rs_daily r USING (symbol, date) LEFT JOIN interest_signals s USING (symbol, date)
            WHERE u.sector = ? AND i.date = ? ORDER BY r.rs_rating DESC NULLS LAST""", sel, day)
        only_liq = st.toggle("Liquid only", value=True, key="sec_liq")
        if only_liq:
            stocks = stocks[stocks["liquid"]]
        ev3 = st.dataframe(stocks.drop(columns=["liquid"]), hide_index=True, width="stretch", height=420,
                           on_select="rerun", selection_mode="single-row", key="sec_stocks",
                           column_config={"rs": st.column_config.ProgressColumn("RS", format="%.0f", min_value=1, max_value=99),
                                          "rs_chg": st.column_config.NumberColumn("RS 1M", format="%+.0f"),
                                          "d1": st.column_config.NumberColumn("1D %", format="%+.2f"),
                                          "m1": st.column_config.NumberColumn("1M %", format="%+.1f"),
                                          "rvol": st.column_config.NumberColumn(format="%.2f"),
                                          "dlv": st.column_config.NumberColumn("Dlv %", format="%.0f")})
        b1, b2, _ = st.columns([1, 1, 5])
        b2.download_button("EXPORT CSV", stocks.to_csv(index=False), f"sector_{sel}.csv", "text/csv", key="sec_exp")
        if ev3 and ev3.selection and ev3.selection.rows:
            s = stocks.iloc[ev3.selection.rows[0]]["symbol"]
            if b1.button(f"OPEN {s}", type="primary", key="sec_open"):
                shell.go("stock", stock_symbol=s, stock_list=stocks["symbol"].tolist(), stock_list_name=f"SECTOR {sel}")
                st.rerun()
