"""4) Screens - which stocks match my setups, ranked best first?"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from swingdesk.core import config, db
from swingdesk.engines import scoring
from swingdesk.engines.screeners import BY_ID, SCREENS
from ui import charts, components as ui, data, shell

TABS = ["ALL"] + [s.id for s in SCREENS]
MODE_SCREENS = {"S1": "s1_mode", "S2": "s2_mode", "S3": "s3_mode"}
DETAIL_KEYS = ["contractions", "prior_phase", "tag", "reason", "catalyst", "flag", "heat", "tier", "base_bars", "depth_pct",
               "base_depth_pct", "distance_pct", "risk_pct", "rvol", "gap_pct", "ret_63_pct", "tight10_pct", "sig50", "dryup"]


def _label(sid: str) -> str:
    return "ALL" if sid == "ALL" else BY_ID[sid].tab


def _summary(js: str) -> str:
    d = data.details(js)
    out = []
    for k in DETAIL_KEYS:
        if k in d and d[k] not in (None, "", False):
            v = d[k]
            out.append(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}")
        if len(out) >= 4:
            break
    return " · ".join(out)


@st.cache_data(ttl=900, show_spinner="Re-running screener with the chosen mode…")
def _live(sid: str, mode: str, day, _stamp: float) -> pd.DataFrame:
    from swingdesk.engines import screeners as scr

    with config.override({f"screens.{MODE_SCREENS[sid]}": mode}), db.market(read_only=True) as con:
        res = scr.run(con, [pd.Timestamp(day)])
    return res[res["screen_id"] == sid] if not res.empty else res


def _step(delta: int) -> None:
    cur = st.session_state.get("scr_tab", "ALL")
    i = TABS.index(cur) if cur in TABS else 0
    st.session_state["scr_tab"] = TABS[(i + delta) % len(TABS)]


def render() -> None:
    ui.page_header('Trade', 'Screeners', 'Which stocks match my setups today, ranked best first?')
    dates = data.screen_dates()
    if not dates:
        ui.empty("No screener results yet. Run the update from the Data page (8).")
        return
    if st.session_state.get("scr_tab") not in TABS:
        st.session_state["scr_tab"] = "ALL"
    t1, t2, t3 = st.columns([0.35, 12, 0.35], vertical_alignment="center")
    t1.button("◀", key="scr_prev", on_click=_step, args=(-1,), width="stretch", help="Previous screener ([)")
    t3.button("▶", key="scr_next", on_click=_step, args=(1,), width="stretch", help="Next screener (])")
    with t2:
        tab = st.segmented_control("Screener", TABS, format_func=_label, key="scr_tab", label_visibility="collapsed") or "ALL"

    with ui.panel("Filters · mode · regime gate", "SCRN FLT"):
        f = st.columns([1.1, 1.2, 1, 1, 1.3, 1.5, 1.2, 1.2])
        day = f[0].selectbox("Date", dates, format_func=lambda x: pd.Timestamp(x).strftime("%d-%b-%Y"), key="scr_date")
        mode = "STORED"
        if tab in MODE_SCREENS:
            cur = config.get(f"screens.{MODE_SCREENS[tab]}")
            mode = f[1].segmented_control("Mode", ["STORED", "IMPROVED", "EXACT"], default="STORED", key=f"scr_mode_{tab}",
                                          help=f"Stored results use the config mode ({cur.upper()}). Pick the other to re-run on the fly.") or "STORED"
        else:
            f[1].caption("Mode: improved rules")
        min_rs = f[2].number_input("Min RS", 0, 99, 0, 5, key="scr_rs")
        min_turn = f[3].number_input("Min turn. Cr", 0.0, 500.0, 0.0, 1.0, key="scr_turn")
        caps = f[4].multiselect("Cap", ["large", "mid", "small", "micro"], key="scr_caps")
        secs = f[5].multiselect("Sector", data.q("SELECT DISTINCT sector FROM universe ORDER BY 1")["sector"].tolist(), key="scr_secs")
        rg = data.regime_row(day)
        state = rg["state"] if rg is not None else "GREEN"
        gate_on = f[6].toggle("Regime gate", value=True, key="scr_gate", help="Green: all · Yellow: RS 85+ & score 75+ · Orange: no breakouts · Red: no longs")
        show_anyway = f[7].toggle("Show anyway", value=False, key="scr_override", disabled=not gate_on)

    if mode != "STORED" and tab in MODE_SCREENS:
        raw = _live(tab, mode.lower(), day, data.stamp())
    else:
        raw = data.q("SELECT * FROM screen_results WHERE date = ?" + ("" if tab == "ALL" else " AND screen_id = ?"),
                     *([day] if tab == "ALL" else [day, tab]))
    if raw.empty:
        ui.empty(f"No hits for {_label(tab)} on {pd.Timestamp(day):%d-%b-%Y}.")
        _history(tab)
        return
    ctx = data.q("""SELECT i.symbol, i.c, i.turnover_sma20, i.stage, i.sig50, i.heat_label, r.rs_rating, r.rs_chg_21,
                           u.sector, u.cap_bucket, u.is_fno, s.quadrant
                    FROM indicators i LEFT JOIN rs_daily r USING (symbol, date) LEFT JOIN universe u USING (symbol)
                    LEFT JOIN sector_daily s ON s.sector = u.sector AND s.date = i.date WHERE i.date = ?""", day)
    df = raw.merge(ctx, on="symbol", how="left")
    for col in ("pivot", "stop", "score"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["to_pivot"] = (df["pivot"] / df["c"] - 1) * 100
    df["risk"] = (df["c"] - df["stop"]) / df["c"] * 100
    df["detail"] = df["details_json"].map(_summary)
    df["tier"] = df["details_json"].map(lambda j: data.details(j).get("tier", ""))
    kinds = df["screen_id"].map(lambda s: BY_ID[s].kind)
    sides = df["screen_id"].map(lambda s: BY_ID[s].side)
    hidden = 0
    if gate_on and not show_anyway:
        vis = scoring.gate(df, state, kinds, sides)
        hidden = int((~vis).sum())
        df = df[vis]
    if min_rs:
        df = df[df["rs_rating"].fillna(0) >= min_rs]
    if min_turn:
        df = df[df["turnover_sma20"].fillna(0) >= min_turn * 1e7]
    if caps:
        df = df[df["cap_bucket"].isin(caps)]
    if secs:
        df = df[df["sector"].isin(secs)]
    df = df.sort_values(["score"], ascending=False)
    if tab == "ALL":
        df = df.drop_duplicates(["symbol", "screen_id"])

    title = f"{_label(tab)} · {len(df)} hits · regime {state}" + (f" · {hidden} hidden by gate" if hidden else "")
    with ui.panel(title, "SCRN TBL"):
        if hidden and state in ("RED", "ORANGE"):
            ui.html_block(f"<div class='sd-warn'>Regime {state}: long setups are filtered. "
                          f"{'Check the Short Watchlist (S9).' if state == 'RED' else 'Only pocket pivots and pullbacks are shown.'} "
                          "Toggle 'Show anyway' to see everything.</div>")
        if tab != "ALL":
            ui.html_block(f"<div class='mut' style='font-size:11px;margin-bottom:4px'>{ui.esc(BY_ID[tab].name)} — {ui.esc(BY_ID[tab].purpose)}</div>")
        show = df[["symbol", "screen_id", "sector", "cap_bucket", "rs_rating", "rs_chg_21", "setup", "detail", "tier", "c", "pivot",
                   "to_pivot", "stop", "risk", "stage", "quadrant", "score"]].rename(columns={
            "screen_id": "scr", "cap_bucket": "cap", "rs_rating": "RS", "rs_chg_21": "RS 1M", "c": "close", "to_pivot": "to pivot %",
            "risk": "risk %", "quadrant": "sector quad"})
        ev = st.dataframe(show, hide_index=True, width="stretch", height=560, on_select="rerun", selection_mode="multi-row",
                          key=f"scr_tbl_{tab}",
                          column_config={"RS": st.column_config.ProgressColumn(format="%.0f", min_value=1, max_value=99),
                                         "RS 1M": st.column_config.NumberColumn(format="%+.0f"),
                                         "close": st.column_config.NumberColumn(format="%.2f"),
                                         "pivot": st.column_config.NumberColumn(format="%.2f"),
                                         "stop": st.column_config.NumberColumn(format="%.2f"),
                                         "to pivot %": st.column_config.NumberColumn(format="%+.1f"),
                                         "risk %": st.column_config.NumberColumn(format="%.1f"),
                                         "detail": st.column_config.TextColumn(width="large"),
                                         "score": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100)})
        rows = ev.selection.rows if ev and ev.selection else []
        picked = show.iloc[rows] if rows else show.head(0)
        b = st.columns([1.3, 1.6, 1.6, 1.1, 4])
        first = picked["symbol"].iloc[0] if not picked.empty else (show["symbol"].iloc[0] if not show.empty else None)
        if b[0].button(f"OPEN {first or ''}".strip(), type="primary", key="scr_open", disabled=first is None):
            shell.go("stock", stock_symbol=first, stock_list=show["symbol"].drop_duplicates().tolist(),
                     stock_list_name=f"SCAN {_label(tab)}", stock_scan=tab, stock_scan_date=day)
            st.rerun()
        if b[1].button(f"★ ADD {len(picked)} TO WATCHLIST", key="scr_wl", disabled=picked.empty):
            n = _add_watch(df[df["symbol"].isin(picked["symbol"])])
            st.toast(f"{n} added to the watchlist (tier WATCHING)")
        if b[2].button("REVIEW LIST IN STOCK PAGE", key="scr_review", disabled=show.empty):
            shell.go("stock", stock_symbol=show["symbol"].iloc[0], stock_list=show["symbol"].drop_duplicates().tolist(),
                     stock_list_name=f"SCAN {_label(tab)}", stock_scan=tab, stock_scan_date=day)
            st.rerun()
        b[3].download_button("EXPORT CSV", show.to_csv(index=False), f"screen_{tab}_{pd.Timestamp(day):%Y%m%d}.csv", "text/csv",
                             key="scr_exp")
    _history(tab)


def _add_watch(rows: pd.DataFrame) -> int:
    now = datetime.now().isoformat(timespec="seconds")
    con = db.user_conn()
    n = 0
    try:
        for r in rows.drop_duplicates("symbol").itertuples():
            cur = con.execute("INSERT OR IGNORE INTO watchlist (symbol, tier, added_on, pivot, stop, setup, notes, updated_at) "
                              "VALUES (?,?,?,?,?,?,?,?)", (r.symbol, "WATCHING", now[:10], None if pd.isna(r.pivot) else float(r.pivot),
                                                           None if pd.isna(r.stop) else float(r.stop), f"{r.screen_id} {r.setup}", "", now))
            n += cur.rowcount
        con.commit()
    finally:
        con.close()
    return n


def _history(tab: str) -> None:
    with ui.panel("Hits per screener over time (when setups cluster)", "SCRN HIST"):
        h = data.q("SELECT date, screen_id, count(*) n FROM screen_results GROUP BY 1, 2 ORDER BY 1")
        if tab != "ALL":
            h = h[h["screen_id"] == tab]
        else:
            h = h[~h["screen_id"].isin(["S4", "S8"])]  # the two big lists drown the rest
        if h.empty:
            ui.empty("no history")
        else:
            st.plotly_chart(charts.stacked_counts(h, 230), width="stretch", config=charts.CONFIG)

