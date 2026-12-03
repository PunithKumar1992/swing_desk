"""Scan Board: every bullish scan grouped by category with hit counts -> stocks -> chart + trade plan.
Ported from the earlier Swing Desk app; runs on SwingDesk's NSE database. Separate page; other screens are untouched."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from swingdesk.core import bgjobs, config, db
from swingdesk.scanboard import runner
from swingdesk.scanboard.extras import monte_carlo, trade_reasons
from swingdesk.scanboard.strategies import CATEGORIES, CATEGORY_ICONS, CATEGORY_OF, STRATEGIES
from swingdesk.scanboard.tradeplan import build_plan, management_rules
from ui import components as ui, jobs, shell
from ui.scanboard_charts import chart_size_picker, levels_chart, tradingview_chart

ALL = "All setups"
LOG = config.ROOT / "data" / "exports" / "scanboard_task.log"

CSS = """<style>
[class*="st-key-tile_"] button {min-height: 64px; justify-content: flex-start; text-align: left; background: #0F1522 !important;}
[class*="st-key-tile_"] button p {font-size: 13px !important; line-height: 1.35; white-space: pre-line; text-align: left;}
[class*="st-key-tile_"] button[kind="primary"] {background: rgba(245,165,36,.14) !important; border-color: rgba(245,165,36,.7) !important;}
[class*="st-key-tile_"] button[kind="primary"] p {color: #E7EBF3 !important;}
.sb-cat {margin: 14px 0 6px 0; font: 700 15px var(--sans); color: var(--text);}
.sb-cat span {color: var(--muted); font-weight: 400; font-size: 13px;}
</style>"""


def _start_scan(universe: str) -> None:
    if not bgjobs.start("scanboard", ["-m", "swingdesk.tasks", "scanboard", universe], LOG,
                        label=f"Scan Board re-scan · {runner.UNIVERSES.get(universe, universe)}"):
        st.toast("A scan is already running")


@st.cache_data(ttl=900, show_spinner="Loading chart…")
def _load(symbol: str, setup: str, rs, _stamp: float):
    return runner.analyse(symbol, setup, rs)


@st.cache_data(ttl=3600, show_spinner=False)
def _results(run_id: int) -> pd.DataFrame:
    return runner.results(run_id)


def _detail(row: dict) -> None:
    from ui import data
    sym, setup = row["Symbol"], row.get("Setup", "")
    rs = row.get("RS Rating")
    rs = None if rs is None or pd.isna(rs) else float(rs)
    d, hit = _load(sym, setup, rs, data.stamp())
    extra = row.get("Extra")
    if isinstance(extra, str) and extra not in ("", "{}"):
        import json
        hit = {"setup": setup, "extra": json.loads(extra)}
    if d.empty:
        ui.empty(f"No price data for {sym}.")
        return
    cap, risk_pct, maxpos = float(config.get("risk.capital")), float(config.get("risk.base_risk_pct")), float(config.get("risk.position_cap_pct"))
    plan = build_plan(row["Entry"], row["Stop"], d["ATR"].iloc[-1], row.get("T3"), cap, risk_pct, maxpos)
    close = float(row.get("Close") or d["Close"].iloc[-1])
    h1, h2 = st.columns([3, 1.6])
    h1.markdown(f"<div style='display:flex;align-items:baseline;gap:12px;flex-wrap:wrap'><span style='font:800 26px var(--sans)'>{ui.esc(sym)}</span>"
                f"<span class='mut'>{ui.esc(row.get('Company', '') or '')} · {ui.esc(row.get('Industry', '') or '')}</span></div>",
                unsafe_allow_html=True)
    badges = [setup, CATEGORY_OF.get(setup, ""), str(row.get("Status") or ""), f"Score {row['Score']:.0f}" if pd.notna(row.get("Score")) else "",
              f"RS {rs:.0f}" if rs else ""]
    h1.markdown(" ".join(ui.tag(b) for b in badges if b), unsafe_allow_html=True)
    with h2:
        b = st.columns(2)
        if b[0].button("☆ Watch", key="sb_wl", width="stretch", help="Save to the watchlist with these levels"):
            now = datetime.now().isoformat(timespec="seconds")
            db.user_exec("""INSERT INTO watchlist (symbol, tier, added_on, pivot, stop, target, setup, notes, updated_at) VALUES (?,?,?,?,?,?,?,?,?)
                            ON CONFLICT(symbol) DO UPDATE SET pivot=excluded.pivot, stop=excluded.stop, target=excluded.target,
                            setup=excluded.setup, updated_at=excluded.updated_at""",
                         [sym, "WATCHING", now[:10], plan["Entry"], plan["Stop"], plan["T2 (3R)"], setup, row.get("Notes", "") or "", now])
            st.toast(f"{sym} saved to the watchlist", icon=":material/bookmark_added:")
        if b[1].button("Analyse", key="sb_an", width="stretch", icon=":material/candlestick_chart:", help="Open in the Stock Workspace"):
            shell.go("stock", stock_symbol=sym, stock_list=None)
            st.rerun()
    r_amt = plan["Entry"] - plan["Stop"]
    chg = row.get("Chg %")
    ui.tiles([
        ui.tile("Close", f"{close:,.2f}", ui.updown(chg) if chg is not None and pd.notna(chg) else "", "#8A94A8"),
        ui.tile("Entry", f"{plan['Entry']:,.2f}", f"{(plan['Entry'] / close - 1) * 100:+.1f}% · buy above, on volume", "#4F8CFF"),
        ui.tile("Stop", f"{plan['Stop']:,.2f}", f"-{plan['Risk %']:.1f}%", "#F04452"),
        ui.tile("T1 · 2R", f"{plan['T1 (2R)']:,.2f}", f"+{2 * r_amt / plan['Entry'] * 100:.1f}%", "#22C55E"),
        ui.tile("T2 · 3R", f"{plan['T2 (3R)']:,.2f}", f"+{3 * r_amt / plan['Entry'] * 100:.1f}%", "#22C55E"),
        ui.tile("T3 · measured", f"{plan['T3 (Measured)']:,.2f}", f"{plan['R:R (T3)']}R", "#22C55E"),
        ui.tile("Qty", f"{plan['Qty']:,}", f"₹{plan['Position ₹'] / 1000:,.0f}k position", "#8A94A8"),
        ui.tile("Risk", f"₹{plan['Risk ₹']:,.0f}", f"{risk_pct:g}% of capital", "#F5A524"),
    ], cols=4)
    height = chart_size_picker("sb_size")
    t1, t2, t3, t4, t5 = st.tabs(["📈 Trade chart — entry / stop / targets", "📐 Drawings", "🧭 Market Structure",
                                  "📉 Trendlines & Market Cycle", "📺 TradingView live chart"])
    with t1:
        levels_chart(d, plan, hit, height=height, bars=160, title=f"{sym} · {setup}")
        st.caption("Blue = entry, red = stop, green = targets · purple EMA21, blue SMA50, amber SMA200 · orange markers = pattern points. "
                   "Scroll to zoom, drag to pan.")
    with t2:
        levels_chart(d, None, hit or {"setup": setup}, height=height, bars=160, title="", mode="pattern")
    with t3:
        levels_chart(d, None, None, height=height, bars=160, title="", mode="structure")
        st.caption("Swing highs/lows (HH, HL, LH, LL), swing trendlines, demand/supply zones and fair-value gaps.")
    with t4:
        levels_chart(d, None, None, height=height, bars=160, title="", mode="cycle")
        st.caption("Phase bands (accumulation, markup, distribution, markdown) are estimated from slope, range and prior trend: visual context only.")
    with t5:
        tradingview_chart(sym, "BSE", height=height)
    a, b_, c = st.columns([1.5, 1.2, 0.9])
    with a, ui.panel("💡 Why this trade", "", key="sb_why"):
        for r in trade_reasons({**row, "Entry": plan["Entry"], "Stop": plan["Stop"]}, d):
            st.markdown(f"- {r}")
        ex = (hit or {}).get("extra", {}) if isinstance(hit, dict) else {}
        if ex.get("contractions"):
            ct = pd.DataFrame(ex["contractions"])
            ct.index = [f"C{i}" for i in range(1, len(ct) + 1)]
            st.dataframe(ct.rename(columns={"hi_date": "High date", "hi": "High", "lo_date": "Low date", "lo": "Low", "depth": "Depth %"}).round(2),
                         width="stretch")
    with b_, ui.panel("🎯 Trade management", "", key="sb_mgmt"):
        for rule in management_rules(plan):
            st.markdown(f"- {rule}")
        if plan["Stop capped"]:
            st.caption("The pattern stop was deeper than 8%, so it was capped at 8% below entry.")
    with c, ui.panel("🎲 Odds check", "", key="sb_odds"):
        mc = monte_carlo(d["Close"], days=20, sims=4000, entry=plan["Entry"], stop=plan["Stop"], target=plan["T2 (3R)"])
        ui.tiles([ui.tile("P(T2 before stop)", f"{mc['p_target'] * 100:.0f}%", "", "#22C55E"),
                  ui.tile("P(stop before T2)", f"{mc['p_stop'] * 100:.0f}%", "", "#F04452"),
                  ui.tile("Expectancy", f"{mc['expectancy_R']:+.2f}R", "", "#F5A524")], cols=1)
        st.caption("4,000 bootstrapped 20-session paths. A sanity check, not a forecast.")


def render() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    runs = runner.runs()
    running = bgjobs.running("scanboard")
    top = st.columns([3, 1.2, 1.2])
    if runs.empty:
        ui.page_header("Research", "Scan Board", "All 50 bullish scans in 8 categories → stocks → chart with entry, stop and targets.")
        ui.empty("No scan results yet. Start a scan (about 1–3 minutes).", "No scans yet")
    keys = list(runner.UNIVERSES)
    last_uni = runs["universe"].iloc[0] if not runs.empty else "nifty500"
    uni = top[1].selectbox("Universe", keys, format_func=runner.UNIVERSES.get, key="sb_uni",
                           index=keys.index(last_uni) if last_uni in keys else 1)
    with top[2]:
        st.write("")
        st.button("Re-scan now (background)", key="sb_rescan", type="primary", width="stretch", on_click=_start_scan, args=(uni,),
                  disabled=running, icon=":material/refresh:", help="Runs every scan on the latest NSE data stored by the update")
    jobs.banner("scanboard", done_hint="Showing the newest run below.", on_done=lambda: st.session_state.pop("sb_run", None))
    if runs.empty:
        return
    labels = {int(r.id): f"{r.run_at.replace('T', ' ')[:16]} · {runner.UNIVERSES.get(r.universe, r.universe)} · data {r.asof} · {r.n_hits} hits"
              for r in runs.itertuples()}
    run_id = top[0].selectbox("Scan results from", list(labels), format_func=labels.get, key="sb_run")
    run = runs.set_index("id").loc[run_id]
    df = _results(int(run_id))
    age_h = (datetime.now() - datetime.fromisoformat(run["run_at"])).total_seconds() / 3600
    counts = df.groupby("Setup")["Symbol"].nunique().to_dict() if not df.empty else {}
    ui.page_header("Research", "Scan Board",
                   f"{runner.UNIVERSES.get(run['universe'], run['universe'])} · scanned {int(run['n_scanned'])} stocks · data of {run['asof']} · "
                   f"{len(STRATEGIES)} bullish scans · {df['Symbol'].nunique() if not df.empty else 0} stocks · {len(df)} setups")
    if age_h > 30:
        st.warning("These results are more than a day old. Press **Re-scan now** (the nightly update also re-scans).")
    if df.empty:
        ui.empty("This run found no setups.")
        return

    sel = st.session_state.get("sb_setup")
    if sel not in counts and sel != ALL:
        sel = "VCP" if counts.get("VCP") else max(counts, key=counts.get)
    per_row = 6

    def tile(col, name, n, idx, icon):
        if col.button(f"{icon} {name}\n**{n} stock{'s' if n != 1 else ''}**", key=f"tile_{idx}", width="stretch",
                      type="primary" if name == sel else "secondary", disabled=(n == 0),
                      help=STRATEGIES[name][1] if name in STRATEGIES else "Every stock with at least one setup"):
            st.session_state["sb_setup"] = name
            st.rerun()

    cat_filter = st.pills("Categories", list(CATEGORIES), selection_mode="multi", default=list(CATEGORIES),
                          format_func=lambda c: f"{CATEGORY_ICONS[c]} {c}", key="sb_cats")
    tile(st.columns(per_row)[0], ALL, df["Symbol"].nunique(), 0, "📊")
    idx = 1
    for cat in CATEGORIES:
        if cat not in (cat_filter or []):
            continue
        names = list(CATEGORIES[cat])
        total = sum(counts.get(n, 0) for n in names)
        st.markdown(f"<div class='sb-cat'>{CATEGORY_ICONS[cat]} {cat} <span>· {total} hits</span></div>", unsafe_allow_html=True)
        for i in range(0, len(names), per_row):
            cols = st.columns(per_row)
            for col, name in zip(cols, names[i:i + per_row]):
                tile(col, name, counts.get(name, 0), idx, CATEGORY_ICONS[cat])
                idx += 1

    view = df if sel == ALL else df[df["Setup"] == sel]
    if sel == ALL:
        view = (view.sort_values("Score", ascending=False).groupby("Symbol", as_index=False)
                .agg(**{c: (c, "first") for c in view.columns if c != "Symbol"}, **{"All setups": ("Setup", lambda s: ", ".join(sorted(set(s))))}))
        view = view.sort_values("Score", ascending=False)
    view = view.reset_index(drop=True)
    st.divider()
    st.markdown(f"### {sel} — {view['Symbol'].nunique()} stocks")
    if sel in STRATEGIES:
        st.caption(STRATEGIES[sel][1])
    if sel == "VCP":
        st.caption("VCP candidates are shared with Screeners (market-wide, with the same regime gate); other Scan Board scans follow the selected universe.")
    cols = ["Symbol", "Company", "Status", "Score", "Close", "Chg %", "Entry", "Dist to Entry %", "Stop", "Risk %", "T1", "T2", "T3", "R:R",
            "RS Rating", "Vol Ratio", "Industry"] + (["All setups"] if sel == ALL else ["Notes"])
    cols = [c for c in cols if c in view.columns]
    ev = st.dataframe(view[cols], hide_index=True, width="stretch", height=min(38 + 35 * len(view), 420), on_select="rerun",
                      selection_mode="single-row", key=f"sb_tbl_{sel}",
                      column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                                     "RS Rating": st.column_config.NumberColumn("RS", format="%d"),
                                     "Chg %": st.column_config.NumberColumn(format="%+.2f%%")})
    c1, c2 = st.columns([1, 5])
    c1.download_button("Export CSV", view[cols].to_csv(index=False), f"scanboard_{sel}.csv", "text/csv", key="sb_csv")
    if c2.button("Review this list in Stock Workspace", key="sb_review", icon=":material/view_list:"):
        shell.go("stock", stock_symbol=view["Symbol"].iloc[0], stock_list=view["Symbol"].drop_duplicates().tolist(),
                 stock_list_name=f"SCAN BOARD · {sel}")
        st.rerun()
    if ev.selection.rows:
        st.session_state["sb_symbol"] = view.iloc[ev.selection.rows[0]]["Symbol"]
    sym = st.session_state.get("sb_symbol")
    if sym not in set(view["Symbol"]):
        sym = view["Symbol"].iloc[0]
        st.caption("👆 Click any stock to load its chart and trade plan (showing the top-ranked one).")
    st.divider()
    _detail(view[view["Symbol"] == sym].iloc[0].to_dict())
