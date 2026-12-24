"""5) Stock workspace - scan list (left), chart (centre), key metrics (right)."""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swingdesk.core import config, db
from swingdesk.engines import metrics, risk
from swingdesk.engines.screeners import BY_ID, SCREENS
from ui import v2 as ui_v2
from ui import charts, components as ui, data
from ui.theme import C, HEAT_COLOR, QUAD_COLOR

CATS = {"Swing": ["S1", "S2", "S3", "S5", "S6", "S7", "S10", "S20"], "EP": ["S13"], "20 EMA": ["S12"], "IPO": ["S11"], "Pullback": ["S14"]}
TAG = {"S1": "Swing", "S2": "Swing", "S3": "Swing", "S4": "Stage2", "S5": "VCP", "S6": "PPivot", "S7": "Brkout", "S8": "Ext",
       "S9": "Short", "S10": "MeanRev", "S11": "IPO Base", "S12": "20 EMA Base", "S13": "EP", "S14": "Retest",
       "S20": "Inside Bar"}
PERIODS = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504}


# ------------------------------------------------------------------ list building
def _scan_lists(day) -> tuple[dict[str, list[str]], dict[str, str]]:
    sr = data.q("SELECT screen_id, symbol, score FROM screen_results WHERE date = ? ORDER BY score DESC", day)
    lists: dict[str, list[str]] = {}
    tags: dict[str, str] = {}
    for sid in [s.id for s in SCREENS]:
        syms = sr.loc[sr["screen_id"] == sid, "symbol"].drop_duplicates().tolist()
        if syms:
            lists[f"{sid} {BY_ID[sid].name}"] = syms
    for r in sr.iloc[::-1].itertuples():  # best score wins the tag
        tags[r.symbol] = TAG.get(r.screen_id, r.screen_id)
    return lists, tags


def _filtered(day, cats: list[str]) -> list[str]:
    ids = [i for c in cats for i in CATS[c]]
    if not ids:
        return []
    sr = data.q("SELECT symbol, max(score) s FROM screen_results WHERE date = ? AND list_contains(?, screen_id) "
                "GROUP BY 1 ORDER BY s DESC", day, ids)
    return sr["symbol"].tolist()


def _set_symbol(sym: str) -> None:
    st.session_state["stock_symbol"] = sym


def _step(lst: list[str], delta: int) -> None:
    cur = st.session_state.get("stock_symbol")
    if not lst:
        return
    i = lst.index(cur) if cur in lst else -1
    st.session_state["stock_symbol"] = lst[(i + delta) % len(lst)]


# ------------------------------------------------------------------ watchlist + notes
def _in_watchlist(sym: str) -> bool:
    return not data.uq("SELECT 1 FROM watchlist WHERE symbol = ?", sym).empty


def _toggle_watch(sym: str, pivot, stop, setup) -> None:
    if _in_watchlist(sym):
        db.user_exec("DELETE FROM watchlist WHERE symbol = ?", [sym])
        st.toast(f"{sym} removed from the watchlist")
    else:
        now = datetime.now().isoformat(timespec="seconds")
        db.user_exec("INSERT INTO watchlist (symbol, tier, added_on, pivot, stop, setup, notes, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                     [sym, "WATCHING", now[:10], pivot, stop, setup, "", now])
        st.toast(f"{sym} added to the watchlist")


def _save_note(sym: str) -> None:
    txt = st.session_state.get(f"note_{sym}", "")
    db.user_exec("INSERT INTO notes (symbol, text, updated_at) VALUES (?,?,?) ON CONFLICT(symbol) DO UPDATE SET text=excluded.text, "
                 "updated_at=excluded.updated_at", [sym, txt, datetime.now().isoformat(timespec="seconds")])
    st.toast("note saved")


# ------------------------------------------------------------------ trade planner
@st.dialog("TRADE PLANNER", width="large")
def planner(sym: str, last: pd.Series, setup: dict) -> None:
    rg = data.regime_row()
    mult = float(rg["risk_mult"]) if rg is not None else 1.0
    piv = setup.get("pivot") or float(last["h"])
    c = st.columns(4)
    capital = c[0].number_input("Capital", 0.0, 1e10, float(config.get("risk.capital")), 10000.0)
    base = c[1].number_input("Base risk %", 0.1, 5.0, float(config.get("risk.base_risk_pct")), 0.1)
    entry = c[2].number_input("Entry", 0.0, 1e7, round(float(piv), 2), 0.05)
    mult = c[3].number_input(f"Regime mult ({rg['state'] if rg is not None else '–'})", 0.0, 1.0, mult, 0.25)
    opts = risk.stop_options(entry, setup.get("stop"), last.get("atr14"), last.get("ema21"))
    ui.section("Stop choices")
    ui.table(opts, fmts={"risk_pct": lambda v, r: ui.fmt(v, 2, pct=True)})
    choices = opts["method"].tolist() + ["Custom"]
    pick = st.radio("Stop", choices, horizontal=True, index=0 if len(choices) > 1 else 0)
    stop = float(opts.loc[opts["method"] == pick, "stop"].iloc[0]) if pick != "Custom" else st.number_input("Custom stop", 0.0, entry, entry * 0.93)
    s = risk.size_position(capital, entry, stop, mult, last.get("vol_sma20"), base)
    ui.tiles([ui.tile("Quantity", f"<span class='key'>{s.qty:,}</span>", f"limited by {s.limiting}", C["yellow"]),
              ui.tile("Risk amount", f"₹{s.risk_amount:,.0f}", f"{s.per_share_risk:,.2f} / share"),
              ui.tile("Position", f"₹{s.position_value:,.0f}", f"{s.position_pct:.1f}% of capital"),
              ui.tile("Targets", f"{s.target_2r:,.2f} / {s.target_3r:,.2f}", "2R / 3R · trail on EMA10/21 close", C["green"]),
              ui.tile("Risk % of entry", f"{s.risk_pct_of_entry:.2f}%", f"stop {stop:,.2f}", C["red"]),
              ui.tile("Est. costs", f"₹{s.est_costs:,.0f}", "round trip, verify current rates", C["grey"])], cols=3)
    ui.html_block(f"<div class='mut' style='font-size:11px;margin-top:4px'>Caps: risk qty {s.qty_risk:,} · position cap {s.qty_cap:,} · "
                  f"liquidity cap {s.qty_liquidity if s.qty_liquidity >= 0 else 'n/a':,} (1% of 20-day avg volume)</div>")
    u_sec = data.q("SELECT sector FROM universe WHERE symbol = ?", sym)
    guard_ok, guard_note = ui_v2.guard_box(entry, stop, s.qty, u_sec["sector"].iloc[0] if not u_sec.empty else None, f"st_guard_{sym}")
    b = st.columns(3)
    if b[0].button("SAVE LEVELS TO WATCHLIST", type="primary"):
        now = datetime.now().isoformat(timespec="seconds")
        db.user_exec("""INSERT INTO watchlist (symbol, tier, added_on, pivot, stop, target, setup, notes, updated_at)
                        VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(symbol) DO UPDATE SET pivot=excluded.pivot, stop=excluded.stop,
                        target=excluded.target, updated_at=excluded.updated_at""",
                     [sym, "WATCHING", now[:10], entry, stop, s.target_3r, setup.get("setup", ""), "", now])
        st.rerun()
    if b[1].button("RECORD AS OPEN POSITION", disabled=not guard_ok, help=None if guard_ok else "Blocked by the rules above"):
        u = data.q("SELECT sector, cap_bucket FROM universe WHERE symbol = ?", sym)
        db.user_exec("""INSERT INTO trades (symbol, side, setup, entry_date, entry, stop, qty, fees, regime_at_entry, sector, cap_bucket,
                        notes, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                     [sym, "long", setup.get("screen_id", ""), datetime.now().date().isoformat(), entry, stop, s.qty, s.est_costs / 2,
                      rg["state"] if rg is not None else None, u["sector"].iloc[0] if not u.empty else None,
                      u["cap_bucket"].iloc[0] if not u.empty else None, guard_note, datetime.now().isoformat(timespec="seconds")])
        st.rerun()


# ------------------------------------------------------------------ compare
def _compare(names: list[str]) -> None:
    with ui.panel("Compare · normalised to 100", "STCK CMP"):
        fig = go.Figure()
        palette = [C["amber"], C["white"], "#4fc3f7", C["green"], C["red"], C["yellow"]]
        start = (pd.Timestamp.today() - timedelta(days=370)).date()
        for k, n in enumerate(names):
            key = n.upper().replace(" ", "")
            idx_map = {x.replace(" ", ""): x for x in config.get("indices", {})}
            if key in idx_map:
                s = data.q("SELECT date, close c FROM index_prices WHERE index_name = ? AND date >= ? ORDER BY date", idx_map[key], start)
            else:
                s = data.q("SELECT date, c FROM prices_adj WHERE symbol = ? AND date >= ? ORDER BY date", key, start)
            if s.empty:
                st.caption(f"{n}: no data")
                continue
            fig.add_trace(go.Scatter(x=s["date"], y=s["c"] / s["c"].iloc[0] * 100, name=n, mode="lines",
                                     line=dict(color=palette[k % len(palette)], width=1.5)))
        st.plotly_chart(charts.base_layout(fig, 420, legend=True), width="stretch", config=charts.CONFIG)
        if st.button("CLOSE COMPARE"):
            st.session_state.pop("compare", None)
            st.rerun()


# ------------------------------------------------------------------ page
def render() -> None:
    ui.page_header('Trade', 'Stock Workspace', 'Review each candidate: scan list, chart and key metrics side by side.')
    if st.session_state.get("compare"):
        _compare(st.session_state["compare"])
    syms = data.symbols()
    if syms.empty:
        ui.empty("No stocks loaded yet. Run the update from the Data page (8).")
        return
    dates = data.screen_dates()
    day = st.session_state.get("stock_scan_date") or (dates[0] if dates else None)
    lists, tags = _scan_lists(day) if day is not None else ({}, {})
    wl = data.uq("SELECT symbol FROM watchlist ORDER BY tier, symbol")["symbol"].tolist()
    radar = data.q("SELECT symbol FROM interest_signals WHERE date = ? ORDER BY score DESC", day)["symbol"].tolist() if day is not None else []

    left, mid, right = st.columns([0.95, 3.0, 1.35])
    # ---------------- left pane
    with left, ui.panel("Review list", "", key="stock_list", sub="Pick a scan, then step with ← →"):
        options = []
        custom = st.session_state.get("stock_list")
        cname = st.session_state.get("stock_list_name") or "Current list"
        if custom:
            options.append(f"{cname} ({len(custom)})")
        cats = []
        options.append("Filtered Scan")
        options += [f"{k} ({len(v)})" for k, v in lists.items()]
        options += [f"Watchlist ({len(wl)})", f"Radar ({len(radar)})"]
        sel = st.selectbox("Scan", options, key="stock_scan_sel", label_visibility="collapsed")
        if sel.startswith("Filtered Scan"):
            cc = st.columns(2)
            cats = [c for i, c in enumerate(CATS) if cc[i % 2].checkbox(c, value=True, key=f"cat_{c}")]
            lst = _filtered(day, cats)
        elif custom and sel.startswith(cname):
            lst = list(custom)
        elif sel.startswith("Watchlist"):
            lst = wl
        elif sel.startswith("Radar"):
            lst = radar
        else:
            lst = lists.get(sel.rsplit(" (", 1)[0], [])
        if day is not None:
            ui.html_block(f"<div class='mut' style='font-size:11px'>scan data {pd.Timestamp(day):%d-%b-%Y} · {len(lst)} stocks</div>")
        with st.popover("Copy to TradingView", width="stretch", icon=":material/content_copy:"):
            st.code("\n".join(f"NSE:{s}" for s in lst) or "empty", language=None)
            st.caption("Use the copy icon, then import as a TradingView watchlist.")
        cur = st.session_state.get("stock_symbol")
        if cur not in syms["symbol"].values:
            cur = lst[0] if lst else syms["symbol"].iloc[0]
            st.session_state["stock_symbol"] = cur
        allsyms = syms["symbol"].tolist()
        pick = st.selectbox("Search", allsyms, index=allsyms.index(cur), key=f"stock_search_{cur}", label_visibility="collapsed",
                            placeholder="search symbol")
        if pick != cur:
            st.session_state["stock_symbol"] = pick
            st.rerun()
        with st.container(height=520, border=False):
            for i, s in enumerate(lst[:400], 1):
                active = s == cur
                st.button(f"{i}. {s}", key=f"li_{i}_{s}", on_click=_set_symbol, args=(s,), width="stretch",
                          type="primary" if active else "secondary", help=tags.get(s) or None)
            if not lst:
                ui.empty("empty list")

    sym = st.session_state["stock_symbol"]
    df = data.prices(sym, 620)
    if df.empty:
        with mid:
            ui.empty(f"No prices for {sym}")
        return
    last = df.iloc[-1]
    u = syms[syms["symbol"] == sym].iloc[0]
    hit = data.q("SELECT * FROM screen_results WHERE symbol = ? AND date = (SELECT max(date) FROM screen_results WHERE symbol = ?) "
                 "ORDER BY score DESC", sym, sym)
    want = st.session_state.get("stock_scan")
    srow = hit[hit["screen_id"] == want].iloc[0] if want and (hit["screen_id"] == want).any() else (hit.iloc[0] if not hit.empty else None)
    setup = {}
    if srow is not None:
        setup = data.details(srow["details_json"]) | {"pivot": srow["pivot"] if pd.notna(srow["pivot"]) else None,
                                                      "stop": srow["stop"] if pd.notna(srow["stop"]) else None,
                                                      "setup": srow["setup"], "screen_id": srow["screen_id"], "score": srow["score"],
                                                      "date": srow["date"]}

    # ---------------- centre pane
    with mid, ui.panel(u["name"] or sym, "", key="stock_chart", sub=f"{u['sector']} · {u['cap_bucket']}-cap{' · F&O' if u['is_fno'] else ''}"):
        pos = (lst.index(sym) + 1) if sym in lst else 0
        chg = (last["c"] / last["prev_c"] - 1) * 100 if pd.notna(last["prev_c"]) else None
        e10 = (last["c"] / last["ema10"] - 1) * 100 if pd.notna(last["ema10"]) else None
        e20 = (last["c"] / last["ema20"] - 1) * 100 if pd.notna(last["ema20"]) else None
        st.markdown(f"<div style='display:flex;align-items:baseline;gap:12px;flex-wrap:wrap'>"
                    f"<span style='font:800 24px var(--sans);letter-spacing:-.02em'>{sym}</span>"
                    f"<span class='num' style='font-size:20px;font-weight:700'>{last['c']:,.2f}</span>"
                    f"<span class='num' style='font-size:14px'>{ui.updown(chg)}</span>"
                    f"<span class='mut' style='font-size:12.5px'>{pos or '–'} of {len(lst)} in list</span></div>",
                    unsafe_allow_html=True)
        bb = st.columns([1.15, 1.3, 1, 1, 2.2])
        inwl = _in_watchlist(sym)
        bb[0].button("★ Watching" if inwl else "☆ Watch", key="wl_btn", on_click=_toggle_watch, help="Add / remove from watchlist (W)",
                     args=(sym, setup.get("pivot"), setup.get("stop"), setup.get("setup")), width="stretch",
                     type="primary" if inwl else "secondary")
        if bb[1].button("Trade plan", key="tp_btn", width="stretch", help="Position size and levels (T)", icon=":material/calculate:"):
            planner(sym, last, setup)
        bb[2].button("◀ Prev", key="prev_btn", on_click=_step, args=(lst, -1), width="stretch", disabled=not lst, help="Previous stock (←)")
        bb[3].button("Next ▶", key="next_btn", on_click=_step, args=(lst, 1), width="stretch", disabled=not lst, help="Next stock (→)")
        bb[4].link_button("Open in TradingView", f"https://www.tradingview.com/chart/?symbol=NSE:{sym}", width="stretch",
                          icon=":material/open_in_new:")
        ui.html_block(f"<div class='num' style='font-size:12.5px;color:var(--muted);display:flex;gap:16px;flex-wrap:wrap'>"
                      f"<span>O <b style='color:var(--text)'>{last['o']:,.2f}</b></span><span>H <b style='color:var(--text)'>{last['h']:,.2f}</b></span>"
                      f"<span>L <b style='color:var(--text)'>{last['l']:,.2f}</b></span>"
                      f"<span>vs EMA10 {ui.updown(e10, 1)}</span><span>vs EMA20 {ui.updown(e20, 1)}</span>"
                      f"<span>10-day turnover <b style='color:var(--text)'>{ui.crore(last['turnover_sma10'])}</b></span>"
                      f"<span>{pd.Timestamp(last['date']):%d %b %Y}</span></div>")
        tb = st.columns([1.3, 1], vertical_alignment="center")
        overlays = tb[0].pills("Overlays", ["MAs", "Earnings", "Cloud"], selection_mode="multi", default=["MAs", "Earnings", "Cloud"],
                               key="t_overlays", label_visibility="collapsed",
                               help="MAs: EMA 10/21, SMA 50/200 · Earnings: result dates · Cloud: how stretched price is above the 50 SMA") or []
        show_emas, show_earn, cloud = ("MAs" in overlays), ("Earnings" in overlays), ("Cloud" in overlays)
        period = tb[1].segmented_control("Period", list(PERIODS), default="1Y", key="t_period", label_visibility="collapsed") or "1Y"
        view = df.tail(PERIODS[period])
        earn = []
        if show_earn:
            e = data.q("SELECT date FROM earnings_calendar WHERE symbol = ? AND date BETWEEN ? AND ?", sym,
                       view["date"].min(), view["date"].max())
            earn = e["date"].tolist()
        fig = charts.stock_chart(view, show_emas, cloud, setup.get("pivot"), setup.get("stop"), earn, height=650)
        st.plotly_chart(fig, width="stretch", config=charts.CONFIG, key=f"chart_{sym}")
        ui.html_block("<div class='mut' style='font-size:11px'>Toolbar (top-right of chart): draw line · rectangle · erase · zoom · pan. "
                      "Cloud shades price above the 50 SMA by composite stretch (grey → yellow → orange → red).</div>")
        ui.section("Extension (ATR units vs calibrated sigma)")
        rows = []
        for ma, ext, sig in (("EMA 10", "ext10", "sig10"), ("EMA 21", "ext21", "sig21"), ("SMA 50", "ext50", "sig50"), ("SMA 200", "ext200", "sig200")):
            s, prev = last[sig], df[sig].iloc[-6] if len(df) > 6 else None
            lab, col = ui.sigma_status(s)
            arrow = "–" if prev is None or pd.isna(prev) or pd.isna(s) else ("▲" if s > prev else "▼")
            rows.append({"MA": ma, "ext (ATR)": last[ext], "sigma": s, "trend": arrow, "status": lab, "_c": col})
        ext_df = pd.DataFrame(rows)
        ui.table(ext_df.drop(columns="_c"), fmts={"status": lambda v, r: ui.tag(v, HEAT_COLOR.get(v)),
                                                  "trend": lambda v, r: f"<span class='{'up' if v == '▲' else 'down' if v == '▼' else 'mut'}'>{v}</span>",
                                                  "ext (ATR)": lambda v, r: ui.fmt(v, 2, sign=True), "sigma": lambda v, r: ui.fmt(v, 2, sign=True)},
                 numeric={"ext (ATR)", "sigma"})
        ui.html_block(f"<div style='margin-top:4px'>Heat {ui.heat_tag(last['heat_label'])} <span class='mut'>up {last['up_heat']} · "
                      f"down {last['down_heat']} · composite {ui.fmt(last['composite'], 2)}</span></div>")

    # ---------------- right pane
    with right, ui.panel("Key metrics", "", key="stock_key"):
        quad = data.q("SELECT quadrant FROM sector_daily WHERE sector = ? ORDER BY date DESC LIMIT 1", u["sector"])
        q = quad["quadrant"].iloc[0] if not quad.empty else None
        char, adr, cinfo = metrics.swing_character(df)
        mom = metrics.industry_momentum(q)
        trend = metrics.technical_trend(last["stage"])
        fh = (last["c"] / last["high_52w"] - 1) * 100 if pd.notna(last["high_52w"]) else None
        rs_c = C["green"] if (last["rs_rating"] or 0) >= 80 else C["yellow"] if (last["rs_rating"] or 0) >= 50 else C["red"]
        ui.tiles([
            ui.tile("Sector", mom, ui.esc(q or "no sector data"), QUAD_COLOR.get(q or "", C["grey"])),
            ui.tile("Trend", trend.split(" (")[0].replace("Stage 2 uptrend", "Uptrend"), f"stage {int(last['stage']) if pd.notna(last['stage']) else '–'}",
                    C["green"] if last["stage"] == 2 else C["red"] if last["stage"] == 4 else C["yellow"]),
            ui.tile("RS rating", f"{ui.fmt(last['rs_rating'], 0)}", f"1M change {ui.fmt(last['rs_chg_21'], 0, sign=True)}", rs_c),
            ui.tile("From 52W high", ui.updown(fh, 1), f"high {ui.fmt(last['high_52w'], 2)}", C["amber"]),
            ui.tile("Swing type", char, f"ER {cinfo.get('efficiency', '–')} · {cinfo.get('ema20_crosses', '–')} crosses", C["white"]),
            ui.tile("ADR %", ui.fmt(adr, 2, pct=True), f"ATR {ui.fmt(last['atr_pct'], 2, pct=True)}", C["grey"]),
        ], cols=2)
        ui.section(f"Setup · {setup.get('screen_id', '–')} {setup.get('setup', '')}")
        if setup:
            risk_pct = (setup["pivot"] - setup["stop"]) / setup["pivot"] * 100 if setup.get("pivot") and setup.get("stop") else None
            pairs = [("Pivot", ui.fmt(setup.get("pivot"))), ("Stop", ui.fmt(setup.get("stop"))), ("Risk to stop", ui.fmt(risk_pct, 1, pct=True)),
                     ("Score", f"<span class='key'>{ui.fmt(setup.get('score'), 0)}</span>"), ("Avg 10d turnover", ui.crore(last["turnover_sma10"]))]
            for k in ("contractions", "base_bars", "base_depth_pct", "depth_pct", "pivot_date", "dryup", "distance_pct", "tier", "prior_phase",
                      "reason", "catalyst", "gap_pct", "flag", "hint"):
                if setup.get(k) not in (None, "", False):
                    v = setup[k]
                    pairs.append((k.replace("_", " "), ui.fmt(v, 2) if isinstance(v, float) else ui.esc(v)))
            ui.kv(pairs, cols=2)
            others = ", ".join(f"{r.screen_id}" for r in hit.itertuples() if r.screen_id != setup.get("screen_id"))
            if others:
                ui.html_block(f"<div class='mut' style='font-size:11px'>also in: {others}</div>")
        else:
            ui.html_block("<div class='mut'>not in any scan on the latest date</div>")
        ui.section("Valuation")
        f = data.q("SELECT * FROM fundamentals WHERE symbol = ?", sym)
        fr = f.iloc[0] if not f.empty else {}
        mcap = fr.get("mcap") if len(f) else None
        ui.kv([("PE", ui.fmt(fr.get("pe") if len(f) else None, 1)), ("EPS TTM", ui.fmt(fr.get("eps_ttm") if len(f) else None, 2)),
               ("Market cap", ui.crore(mcap) if mcap is not None and pd.notna(mcap) else "–"),
               ("Promoter %", ui.fmt(fr.get("promoter_pct") if len(f) else None, 1))], cols=2)
        ui.section("Earnings")
        today = pd.Timestamp(last["date"])
        ec = data.q("SELECT min(date) FILTER (WHERE date >= ?) nxt, max(date) FILTER (WHERE date < ?) lst FROM earnings_calendar WHERE symbol = ?",
                    today, today, sym).iloc[0]
        nxt, lst_d = ec["nxt"], ec["lst"]
        warn = ""
        if pd.notna(nxt):
            bdays = len(pd.bdate_range(today, pd.Timestamp(nxt))) - 1
            if bdays <= 5:
                warn = f"<div class='sd-warn'>RESULTS IN {bdays} TRADING DAYS</div>"
        ui.kv([("Next results", ui.fmt(pd.Timestamp(nxt).strftime("%d-%b-%Y") if pd.notna(nxt) else None)),
               ("Last results", ui.fmt(pd.Timestamp(lst_d).strftime("%d-%b-%Y") if pd.notna(lst_d) else None))], cols=2)
        if warn:
            ui.html_block(warn)
        ui.section("Results")
        annual = st.segmented_control("Results", ["Quarterly", "Annual"], default="Quarterly", key="res_mode",
                                      label_visibility="collapsed") == "Annual"
        qr = data.q("SELECT quarter, sales, sales_chg_pct, eps, eps_chg_pct FROM quarterly_results WHERE symbol = ? AND is_annual = ? "
                    "ORDER BY quarter DESC LIMIT 8", sym, annual)
        if qr.empty:
            ui.html_block("<div class='mut'>– no results data –</div>")
        else:
            ui.table(qr.rename(columns={"sales_chg_pct": "sales %", "eps_chg_pct": "eps %"}),
                     fmts={"sales": lambda v, r: ui.fmt(v, 0), "sales %": lambda v, r: ui.updown(v, 0), "eps": lambda v, r: ui.fmt(v, 2),
                           "eps %": lambda v, r: ui.updown(v, 0)}, numeric={"sales", "sales %", "eps", "eps %"})
        ui.section("Personal note")
        note = data.uq("SELECT text, updated_at FROM notes WHERE symbol = ?", sym)
        key = f"note_{sym}"
        if key not in st.session_state:
            st.session_state[key] = note["text"].iloc[0] if not note.empty else ""
        st.text_area("Personal note", key=key, height=110, label_visibility="collapsed",
                     placeholder="thesis, IPO subscription, levels… (searchable: FIND text)")
        st.button("SAVE NOTE", key=f"save_{sym}", on_click=_save_note, args=(sym,), width="stretch")
        if not note.empty:
            st.caption(f"saved {note['updated_at'].iloc[0]}")

    # ---------------- V2 dossier (quality, tightness, swing profile, sequence, analogs, explainable score)
    from views import stock_v2
    stock_v2.dossier(sym)
