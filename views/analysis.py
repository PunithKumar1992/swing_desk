"""Stock Analysis: every stock in one ranked table, then a full analysis workspace for any stock:
TradingView · Pro chart · Setups & trade plan · Drawings & execution · Technicals · Market Structure & Cycle · Quant · Fundamentals."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from swingdesk.core import config, db
from swingdesk.scanboard import analysis as AN, runner
from swingdesk.scanboard.extras import monte_carlo, trade_reasons
from swingdesk.scanboard.patterns import trend_template
from swingdesk.scanboard.strategies import CATEGORIES, CATEGORY_ICONS, CATEGORY_OF, STRATEGIES, detect_all
from swingdesk.scanboard.tradeplan import build_plan, management_rules
from ui import analysis_charts as AC, components as ui, data, shell
from ui.charts import CONFIG
from ui.scanboard_charts import chart_size_picker, levels_chart, tradingview_chart
from ui.theme import C, QUAD_COLOR
from views.ideas import screener_plan

ACTION_COLOR = {"Ready": C["green"], "Setting up": C["blue"], "Watch": C["yellow"], "Avoid": C["red"], "No setup": C["grey"]}
DRAW_LAYERS = ["Chart patterns", "Candlesticks", "Support / resistance", "Trade levels", "Moving averages"]
CSS = """<style>
.an-verdict {border:1px solid var(--vc); border-radius:10px; padding:14px 16px; background:color-mix(in srgb, var(--vc) 10%, transparent);}
.an-verdict .v {font:800 26px var(--sans); color:var(--vc); letter-spacing:.02em}
.an-verdict .s {color:var(--muted); font-size:13px; margin-top:2px}
.an-chk {display:grid; grid-template-columns:22px 1fr; gap:2px 6px; padding:6px 0; border-bottom:1px solid rgba(255,255,255,.05)}
.an-chk .d {grid-column:2; color:var(--muted); font-size:12px}
.an-step {display:grid; grid-template-columns:26px 1fr; gap:8px; padding:7px 0; border-bottom:1px solid rgba(255,255,255,.05)}
.an-step .n {width:22px; height:22px; border-radius:50%; background:rgba(79,140,255,.18); color:#8fb3ff; font:700 12px var(--sans);
             display:flex; align-items:center; justify-content:center}
.an-step b {color:var(--text)}
</style>"""


# ------------------------------------------------------------------ all-stocks table
@st.cache_data(ttl=3600, show_spinner="Analysing every stock…")
def _overview(_stamp: float) -> pd.DataFrame:
    df = db.query("""
        WITH d AS (SELECT max(date) d FROM indicators)
        SELECT i.symbol AS "Symbol", u.name AS "Company", u.sector AS "Sector", u.cap_bucket AS "Cap", i.liquid AS liquid,
               i.c AS "Close", i.ret_1 * 100 AS "Chg %", i.ret_21 * 100 AS "1M %", i.ret_63 * 100 AS "3M %",
               (i.c / i.high_52w - 1) * 100 AS "From 52W high %", (i.c / i.low_52w - 1) * 100 AS "From 52W low %",
               i.atr_pct AS "ATR %", i.rvol AS "RVol", i.turnover_sma20 / 1e7 AS "Turnover Cr", i.stage AS "Stage",
               r.rs_rating AS "RS",
               CAST(coalesce(i.c > i.sma150 AND i.c > i.sma200, false) AS INT) + CAST(coalesce(i.sma150 > i.sma200, false) AS INT)
             + CAST(coalesce(i.sma200 > i.sma200_lag, false) AS INT) + CAST(coalesce(i.sma50 > i.sma150 AND i.sma50 > i.sma200, false) AS INT)
             + CAST(coalesce(i.c > i.sma50, false) AS INT) + CAST(coalesce(i.c >= 1.3 * i.low_52w, false) AS INT)
             + CAST(coalesce(i.c >= 0.75 * i.high_52w, false) AS INT) + CAST(coalesce(r.rs_rating >= 70, false) AS INT) AS "TT"
        FROM indicators i JOIN d ON i.date = d.d LEFT JOIN universe u USING (symbol)
        LEFT JOIN rs_daily r ON r.symbol = i.symbol AND r.date = i.date""", [])
    runs = runner.runs(1)
    setups = runner.results(int(runs["id"].iloc[0])) if not runs.empty else pd.DataFrame()
    if not setups.empty:
        best = setups.sort_values("Score", ascending=False).groupby("Symbol", as_index=False).agg(
            **{"Setups": ("Setup", "nunique"), "Best setup": ("Setup", "first"), "Setup score": ("Score", "first"),
               "Status": ("Status", "first"), "Entry": ("Entry", "first"), "Stop": ("Stop", "first"), "Risk %": ("Risk %", "first"),
               "All setups": ("Setup", lambda s: ", ".join(sorted(set(s))))})
        df = df.merge(best, on="Symbol", how="left")
    for c in ("Setups", "Best setup", "Setup score", "Status", "Entry", "Stop", "Risk %", "All setups"):
        if c not in df:
            df[c] = np.nan
    df["Setups"] = df["Setups"].fillna(0).astype(int)
    df["Dist to entry %"] = (df["Entry"] / df["Close"] - 1) * 100

    def action(r):
        if r["Stage"] == 4 or r["TT"] <= 2:
            return "Avoid"
        if r["Setups"] == 0:
            return "No setup"
        if r["Status"] in ("Breakout", "Above pivot", "At pivot") and r["TT"] >= 6:
            return "Ready"
        return "Setting up" if r["TT"] >= 5 else "Watch"

    df["Action"] = df.apply(action, axis=1)
    rs = df["RS"].fillna(0)
    df["Rank"] = (df["TT"] / 8 * 40 + rs / 99 * 30 + df["Setup score"].fillna(0) / 100 * 30).round(0)
    return df.sort_values(["Rank", "RS"], ascending=False).reset_index(drop=True)


def _all_stocks() -> None:
    df = _overview(data.stamp())
    if df.empty:
        ui.empty("No indicator data yet. Run the update from Data & Settings.")
        return
    runs = runner.runs(1)
    f = st.columns([1.6, 1.4, 1, 1.2, 1])
    q = f[0].text_input("Search", placeholder="symbol or company", key="an_q", label_visibility="collapsed")
    sectors = f[1].multiselect("Sector", sorted(df["Sector"].dropna().unique()), key="an_sec", placeholder="All sectors",
                               label_visibility="collapsed")
    caps = f[2].multiselect("Cap", sorted(df["Cap"].dropna().unique()), key="an_cap", placeholder="All caps", label_visibility="collapsed")
    min_tt = f[3].slider("Min trend template", 0, 8, 0, key="an_tt")
    liquid = f[4].toggle("Liquid only", True, key="an_liq", help="Hide thinly traded stocks (the app's liquidity filter)")
    acts = st.pills("Action", list(ACTION_COLOR), selection_mode="multi", default=list(ACTION_COLOR), key="an_act",
                    label_visibility="collapsed") or []
    v = df
    if liquid:
        v = v[v["liquid"].fillna(False)]
    if q:
        v = v[v["Symbol"].str.contains(q, case=False, regex=False) | v["Company"].fillna("").str.contains(q, case=False, regex=False)]
    if sectors:
        v = v[v["Sector"].isin(sectors)]
    if caps:
        v = v[v["Cap"].isin(caps)]
    v = v[(v["TT"] >= min_tt) & v["Action"].isin(acts)].reset_index(drop=True)
    counts = v["Action"].value_counts()
    ui.html_block(" ".join(ui.tag(f"{a} {counts.get(a, 0)}", ACTION_COLOR[a]) for a in ACTION_COLOR) +
                  f" <span class='mut' style='font-size:12px'>· {len(v):,} of {len(df):,} stocks · setups from Scan Board run "
                  f"{runs['asof'].iloc[0] if not runs.empty else '– (none yet)'}</span>")
    cols = ["Symbol", "Company", "Action", "Rank", "Close", "Chg %", "TT", "RS", "Stage", "Setups", "Best setup", "Status", "Entry",
            "Dist to entry %", "Stop", "Risk %", "From 52W high %", "1M %", "3M %", "ATR %", "RVol", "Turnover Cr", "Sector", "All setups"]
    ev = st.dataframe(v[cols], hide_index=True, width="stretch", height=420, on_select="rerun", selection_mode="single-row", key="an_tbl",
                      column_config={
                          "Rank": st.column_config.ProgressColumn("Rank", min_value=0, max_value=100, format="%.0f",
                                                                  help="40% trend template + 30% RS + 30% best setup score"),
                          "TT": st.column_config.NumberColumn("TT /8", format="%d"), "RS": st.column_config.NumberColumn(format="%d"),
                          "Stage": st.column_config.NumberColumn(format="%d"),
                          **{c: st.column_config.NumberColumn(format="%+.1f%%") for c in ("Chg %", "1M %", "3M %", "From 52W high %",
                                                                                          "Dist to entry %")},
                          "Risk %": st.column_config.NumberColumn(format="%.1f%%"), "ATR %": st.column_config.NumberColumn(format="%.2f%%"),
                          "RVol": st.column_config.NumberColumn(format="%.2f×"), "Turnover Cr": st.column_config.NumberColumn(format="%.1f"),
                          **{c: st.column_config.NumberColumn(format="%.2f") for c in ("Close", "Entry", "Stop")}})
    b = st.columns([1, 1.6, 4])
    b[0].download_button("Export CSV", v[cols].to_csv(index=False), "stock_analysis_all.csv", "text/csv", key="an_csv")
    if b[1].button("Review this list in Stock Workspace", key="an_review", icon=":material/view_list:", disabled=v.empty):
        shell.go("stock", stock_symbol=v["Symbol"].iloc[0], stock_list=v["Symbol"].head(400).tolist(), stock_list_name="STOCK ANALYSIS")
        st.rerun()
    if ev.selection.rows:
        pick = v.iloc[ev.selection.rows[0]]["Symbol"]
        if pick != st.session_state.get("an_symbol"):
            st.session_state["an_symbol"] = pick
    st.caption("Click a row to open its full analysis below. Setups come from the latest Scan Board run (re-scan there for fresh hits); "
               "every other column is computed for every stock from the nightly data.")


# ------------------------------------------------------------------ single-stock analysis
@st.cache_data(ttl=3600, show_spinner=False)
def _ctx_maps(_stamp: float):
    with db.market(read_only=True) as con:
        asof = con.execute("SELECT max(date) FROM indicators").fetchall()[0][0]
        return runner._contexts(con, asof)


@st.cache_data(ttl=900, show_spinner="Analysing…", max_entries=64)
def _analyse(sym: str, _stamp: float):
    d, _ = runner.analyse(sym, None, None)
    if d.empty:
        return None
    rsr = data.q("SELECT rs_rating FROM rs_daily WHERE symbol = ? ORDER BY date DESC LIMIT 1", sym)
    rs = float(rsr["rs_rating"].iloc[0]) if not rsr.empty and pd.notna(rsr["rs_rating"].iloc[0]) else None
    try:
        fo, dv = _ctx_maps(_stamp)
    except Exception:  # noqa: BLE001 - F&O / delivery context is optional
        fo, dv = {}, {}
    hits = sorted(detect_all(d, rs, None, {"fo": fo.get(sym), "deliv": dv.get(sym)}), key=lambda h: -h["score"])
    tt = trend_template(d, rs) if len(d) >= 220 else None
    return {"d": d, "rs": rs, "hits": hits, "tt": tt, "candles": AN.candle_history(d, 120), "sr": AN.sr_levels(d)}


@st.cache_data(ttl=86400, show_spinner="Fetching fundamentals from Yahoo…")
def _yahoo(sym: str) -> dict:
    try:
        import yfinance as yf

        from swingdesk.fetchers.net import yf_session
        info = yf.Ticker(f"{sym}.NS", session=yf_session()).info or {}
    except Exception:  # noqa: BLE001
        return {}
    return info


def _context(sym: str, sector: str | None, last_date) -> dict:
    rg = data.regime_row()
    qd = data.q("SELECT quadrant FROM sector_daily WHERE sector = ? ORDER BY date DESC LIMIT 1", sector) if sector else pd.DataFrame()
    ec = data.q("SELECT min(date) nxt FROM earnings_calendar WHERE symbol = ? AND date >= ?", sym, last_date)
    nxt = ec["nxt"].iloc[0] if not ec.empty else None
    eb = len(pd.bdate_range(pd.Timestamp(last_date), pd.Timestamp(nxt))) - 1 if nxt is not None and pd.notna(nxt) else None
    return {"regime_state": rg["state"] if rg is not None else None, "risk_mult": float(rg["risk_mult"]) if rg is not None else None,
            "quadrant": qd["quadrant"].iloc[0] if not qd.empty else None, "earnings_bdays": eb, "next_results": nxt}


def _save_watch(sym: str, plan: dict, setup: str) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    db.user_exec("""INSERT INTO watchlist (symbol, tier, added_on, pivot, stop, target, setup, notes, updated_at) VALUES (?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(symbol) DO UPDATE SET pivot=excluded.pivot, stop=excluded.stop, target=excluded.target,
                    setup=excluded.setup, updated_at=excluded.updated_at""",
                 [sym, "WATCHING", now[:10], plan["Entry"], plan["Stop"], plan["T2 (3R)"], setup, "", now])
    st.toast(f"{sym} saved to the watchlist with these levels", icon=":material/bookmark_added:")


def _verdict_card(vd: dict) -> None:
    ui.html_block(f"<div class='an-verdict' style='--vc:{vd['color']}'><div class='v'>{vd['verdict']} · {vd['score']}/100</div>"
                  f"<div class='s'>{ui.esc(vd['line'])}</div></div>")


def _checklist(checks: list[dict]) -> None:
    rows = "".join(f"<div class='an-chk'><span>{'✅' if c['ok'] else '❌'}</span><span><b>{ui.esc(c['check'])}</b>"
                   f"{' <span class=\"mut\">· deal-breaker</span>' if c['hard'] and not c['ok'] else ''}</span>"
                   f"<span class='d'>{ui.esc(c['detail'])}</span></div>" for c in checks)
    ui.html_block(rows)


def _steps(steps: list[tuple[str, str]]) -> None:
    ui.html_block("".join(f"<div class='an-step'><div class='n'>{i}</div><div><b>{ui.esc(t)}</b><br>"
                          f"<span class='mut' style='font-size:13px'>{ui.esc(x)}</span></div></div>" for i, (t, x) in enumerate(steps, 1)))


def _fund_value(k: str, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if k in ("marketCap", "freeCashflow", "totalRevenue"):
        return f"₹{v / 1e7:,.0f} Cr"
    if k == "dividendYield":  # Yahoo already reports this one in percent
        return f"{v:.2f}%"
    if k == "debtToEquity":  # Yahoo reports D/E ×100
        return f"{v / 100:.2f}×"
    if k in ("returnOnEquity", "returnOnAssets", "profitMargins", "operatingMargins", "revenueGrowth", "earningsGrowth",
             "heldPercentInsiders", "heldPercentInstitutions"):
        return f"{v * 100:.2f}%"
    return f"{v:,.2f}" if isinstance(v, (int, float)) else str(v)


YAHOO_KEYS = {"trailingPE": "P/E (TTM)", "forwardPE": "Forward P/E", "priceToBook": "P/B", "trailingEps": "EPS (TTM)",
              "dividendYield": "Dividend yield", "returnOnEquity": "ROE", "returnOnAssets": "ROA", "debtToEquity": "Debt / equity",
              "profitMargins": "Net margin", "operatingMargins": "Operating margin", "revenueGrowth": "Revenue growth (YoY)",
              "earningsGrowth": "Earnings growth (YoY)", "heldPercentInsiders": "Promoter / insider", "heldPercentInstitutions": "Institutional",
              "beta": "Beta", "bookValue": "Book value", "currentRatio": "Current ratio", "freeCashflow": "Free cash flow",
              "totalRevenue": "Revenue", "marketCap": "Market cap"}


def _detail(syms: pd.DataFrame) -> None:
    allsyms = syms["symbol"].tolist()
    names = dict(zip(syms["symbol"], syms["name"].fillna("")))
    cur = st.session_state.get("an_symbol")
    if cur not in names:
        cur = "RELIANCE" if "RELIANCE" in names else allsyms[0]
        st.session_state["an_symbol"] = cur
    h = st.columns([2.2, 1.1, 1])
    pick = h[0].selectbox("Symbol", allsyms, index=allsyms.index(cur), key=f"an_pick_{cur}",
                          format_func=lambda s: f"{s} — {names.get(s, '')}")
    if pick != cur:
        st.session_state["an_symbol"] = pick
        st.rerun()
    bars = h[1].select_slider("Chart range", [60, 120, 250, 500], value=250, format_func=lambda b: f"{b} bars", key="an_bars")
    h[2].markdown("**TradingView feed**  \nBSE embedded chart")
    exch = "BSE"
    sym = cur
    a = _analyse(sym, data.stamp())
    if a is None:
        ui.empty(f"No price data for {sym}.")
        return
    d, hits, tt, rs, candles, sr = a["d"], a["hits"], a["tt"], a["rs"], a["candles"], a["sr"]
    det_hits = hits  # detector hits only (used for the strategy count)
    sp = screener_plan(sym, data.stamp())
    if sp:  # the Trade Ideas plan goes first, so Stock Analysis shows the same levels as the Trade Ideas page
        hits = [{"setup": f"Trade Ideas · {sp['setup_name']}", "score": float(sp["score"]), "entry": float(sp["entry"]),
                 "stop": float(sp["stop"]), "target": float(sp["t2"]), "t1": float(sp["t1"]), "extra": {},
                 "status": "Ready" if sp["ready"] else "Waiting for entry", "source": "screener",
                 "notes": f"Same plan as the Trade Ideas page (screener {sp['screen_id']}): buy {sp['entry']:,.2f}, "
                          f"stop {sp['stop']:,.2f}, T1 {sp['t1']:,.2f}, T2 {sp['t2']:,.2f}."}] + hits
    last, prev = d.iloc[-1], d.iloc[-2]
    u = syms[syms["symbol"] == sym].iloc[0]
    ctx = _context(sym, u["sector"], d.index[-1]) | {"rs_rating": rs, "tt": tt, "sr": sr}

    # ---- active setup + plan inputs (shared by every tab)
    labels = [f"{x['setup']} · {x['status']} · score {x['score']:.0f}" for x in hits] or ["No setup detected - custom plan"]
    hc = st.columns([3, 1])
    hc[0].markdown(f"<div style='display:flex;align-items:baseline;gap:12px;flex-wrap:wrap'><span style='font:800 30px var(--sans)'>"
                   f"{ui.esc(sym)}</span><span class='mut'>{ui.esc(u['name'] or '')} · {ui.esc(u['sector'] or '')} · "
                   f"{ui.esc(u['cap_bucket'] or '')}-cap{' · F&O' if u['is_fno'] else ''}</span></div>"
                   f"<div class='mut' style='font-size:13px'>Last bar {d.index[-1]:%d %b %Y} · {len(d)} sessions of history</div>",
                   unsafe_allow_html=True)
    idx = hc[1].selectbox("Active setup", range(len(labels)), format_func=lambda i: labels[i], key=f"an_setup_{sym}",
                          disabled=not hits, help="Drives the trade plan, the drawings and the execution checklist")
    hit = hits[idx] if hits else None
    cap, risk_pct, maxpos = float(config.get("risk.capital")), float(config.get("risk.base_risk_pct")), float(config.get("risk.position_cap_pct"))
    e0 = hit["entry"] if hit else float(last["High"]) * 1.001
    s0 = hit["stop"] if hit else float(last["Close"] - 2 * last["ATR"])
    t0 = hit.get("target") if hit else None

    chg = (last["Close"] / prev["Close"] - 1) * 100
    rs_txt = (f"{rs:.0f}", "RS rating /99") if rs is not None else (f"{last.get('MansfieldRS', np.nan):+.1f}", "Mansfield RS")
    ui.tiles([ui.tile("NSE EOD close", f"{last['Close']:,.2f}", ui.updown(chg), C["white"]),
              ui.tile("From 52W high", ui.updown((last["Close"] / last["Hi52"] - 1) * 100, 1), f"high {last['Hi52']:,.2f}", C["amber"]),
              ui.tile("From 52W low", ui.updown((last["Close"] / last["Lo52"] - 1) * 100, 1), f"low {last['Lo52']:,.2f}", C["grey"]),
              ui.tile("RSI 14", f"{last['RSI']:.0f}", "overbought" if last["RSI"] > 75 else "bullish zone" if last["RSI"] >= 50 else "weak",
                      C["blue"]),
              ui.tile("ATR %", f"{last['ATR%']:.2f}%", f"ATR {last['ATR']:,.2f}", C["grey"]),
              ui.tile("Relative strength", rs_txt[0], rs_txt[1], C["green"] if (rs or 0) >= 70 else C["yellow"]),
              ui.tile("Trend template", f"{tt['score']}/8" if tt else "–", "Stage-2 confirmed" if tt and tt["score"] >= 7 else "",
                      C["green"] if tt and tt["score"] >= 6 else C["red"]),
              ui.tile("Setups", f"{len(hits)}", ", ".join(x["setup"] for x in hits[:2]) or "none active", C["violet"])], cols=8)

    tabs = st.tabs(["📺 TradingView", "🕯️ Pro chart", "🎯 Setups & trade plan", "✏️ Drawings & execution", "🧪 Technicals",
                    "📉 Market Structure & Cycle", "🧮 Quant", "🏢 Fundamentals"])
    t_tv, t_pro, t_plan, t_draw, t_tech, t_ms, t_quant, t_fund = tabs

    with t_plan:
        if hit:
            ui.info(f"<b>{ui.esc(hit['setup'])}</b> ({ui.esc(CATEGORY_OF.get(hit['setup'], ''))}) — {ui.esc(hit['notes'])}")
        else:
            st.warning("No setup is active on the latest bar. A custom plan is shown (buy above today's high, 2×ATR stop) — "
                       "treat it as a what-if, not a signal.")
        cc = st.columns(4)
        entry = cc[0].number_input("Entry", value=round(float(e0), 2), step=0.05, key=f"an_e_{sym}_{idx}")
        stop = cc[1].number_input("Stop", value=round(float(s0), 2), step=0.05, key=f"an_s_{sym}_{idx}")
        capital = cc[2].number_input("Capital ₹", value=cap, step=10000.0, key="an_cap_in")
        rp = cc[3].number_input("Risk per trade %", value=risk_pct, step=0.25, min_value=0.1, max_value=5.0, key="an_risk_in")
        plan = build_plan(entry, stop, last["ATR"], t0, capital, rp, maxpos)
        if hit and hit.get("source") == "screener" and abs(entry - hit["entry"]) < 1e-6 and abs(stop - hit["stop"]) < 1e-6:
            plan["T1 (2R)"], plan["T2 (3R)"] = hit["t1"], hit["target"]  # exact tick-rounded levels, as on Trade Ideas
        r_amt = plan["Entry"] - plan["Stop"]
        ui.tiles([ui.tile("Entry", f"{plan['Entry']:,.2f}", f"{(plan['Entry'] / last['Close'] - 1) * 100:+.1f}% from close", C["blue"]),
                  ui.tile("Stop", f"{plan['Stop']:,.2f}", f"-{plan['Risk %']:.1f}%", C["red"]),
                  ui.tile("T1 · 2R", f"{plan['T1 (2R)']:,.2f}", f"+{2 * r_amt / plan['Entry'] * 100:.1f}%", C["green"]),
                  ui.tile("T2 · 3R", f"{plan['T2 (3R)']:,.2f}", f"+{3 * r_amt / plan['Entry'] * 100:.1f}%", C["green"]),
                  ui.tile("T3 · measured", f"{plan['T3 (Measured)']:,.2f}", f"{plan['R:R (T3)']}R", C["green"]),
                  ui.tile("Qty", f"{plan['Qty']:,}", f"₹{plan['Position ₹']:,.0f}", C["white"]),
                  ui.tile("Risk ₹", f"{plan['Risk ₹']:,.0f}", f"{rp:g}% of capital", C["amber"])], cols=7)
        if plan["Stop capped"]:
            st.caption("⚠️ The structural stop was deeper than 8%, so it was capped at 8% below entry.")
        mc = monte_carlo(d["Close"], days=20, sims=4000, entry=plan["Entry"], stop=plan["Stop"], target=plan["T2 (3R)"])
        ctx["mc"] = mc
        left, right = st.columns([2.2, 1])
        with left:
            levels_chart(d, plan, hit, height=600, bars=bars, title=f"{sym} · {hit['setup'] if hit else 'custom plan'}")
        with right:
            with ui.panel("Trade management", "", key="an_mgmt"):
                for r in management_rules(plan):
                    st.markdown(f"- {r}")
            with ui.panel("Odds check · 20 sessions, 4k paths", "", key="an_mc"):
                ui.tiles([ui.tile("P(T2 first)", f"{mc['p_target'] * 100:.0f}%", "", C["green"]),
                          ui.tile("P(stop first)", f"{mc['p_stop'] * 100:.0f}%", "", C["red"]),
                          ui.tile("Expectancy", f"{mc['expectancy_R']:+.2f}R", "", C["amber"])], cols=3)
                st.caption("Bootstrapped from the last 500 daily returns. A sanity check, not a forecast.")
            b = st.columns(2)
            b[0].button("☆ Add to watchlist", key="an_wl", width="stretch", on_click=_save_watch,
                        args=(sym, plan, hit["setup"] if hit else "Custom"))
            if b[1].button("Stock Workspace", key="an_ws", width="stretch", icon=":material/open_in_new:"):
                shell.go("stock", stock_symbol=sym, stock_list=None)
                st.rerun()

    with t_tv:
        st.info(f"This embedded chart uses BSE data. SwingDesk's NSE EOD close is ₹{last['Close']:,.2f} "
                f"for {d.index[-1]:%d %b %Y}; the exchanges and feeds can differ. Use Pro chart for SwingDesk's NSE price history.")
        tradingview_chart(sym, exch, height=chart_size_picker("an_tv_size"))

    with t_pro:
        st.plotly_chart(AC.pro_chart(d, bars, plan, height=780), width="stretch", config=CONFIG, key=f"an_pro_{sym}")
        st.caption("Purple EMA21 · blue SMA50 · pink SMA150 · amber SMA200 · dashed lines = entry / stop, dotted = targets. "
                   "Use the toolbar to draw lines and rectangles; scroll to zoom.")

    with t_draw:
        _drawings(sym, d, hits, hit, plan, candles, sr, ctx, bars)

    with t_tech:
        a1, a2 = st.columns(2)
        with a1:
            with ui.panel("Minervini trend template", "", key="an_tt"):
                if tt:
                    ui.html_block("".join(f"<div>{'✅' if ok else '❌'} {ui.esc(k)}</div>" for k, ok in tt["checks"].items()))
                else:
                    st.caption("Needs ≥ 220 sessions of history.")
            with ui.panel("All strategy checks", "", key="an_all", sub=f"{len(det_hits)} of {len(STRATEGIES)} active on the latest bar"):
                found = {x["setup"] for x in det_hits}
                for cat, group in CATEGORIES.items():
                    ui.html_block(f"<div style='margin-top:8px;font-weight:700'>{CATEGORY_ICONS[cat]} {ui.esc(cat)}</div>")
                    ui.html_block("".join(f"<div style='font-size:13px'>{'🟢' if n in found else '⚪'} <b>{ui.esc(n)}</b> "
                                          f"<span class='mut'>— {ui.esc(desc)}</span></div>" for n, (_, desc) in group.items()))
        with a2:
            with ui.panel("Indicator snapshot", "", key="an_snap"):
                snap = {"Close": last["Close"], "EMA 9": last["EMA9"], "EMA 21": last["EMA21"], "SMA 50": last["SMA50"],
                        "SMA 150": last["SMA150"], "SMA 200": last["SMA200"], "RSI 14": last["RSI"], "MACD": last["MACD"],
                        "MACD signal": last["MACDsig"], "ADX": last["ADX"], "+DI": last["+DI"], "-DI": last["-DI"], "ATR 14": last["ATR"],
                        "Supertrend": last["ST"], "BB upper": last["BBU"], "BB lower": last["BBL"], "BB width %": last["BBW"] * 100,
                        "Volume / 50d avg": last["VolRatio"], "Avg turnover 20d (₹ Cr)": d["Turnover"].iloc[-20:].mean() / 1e7}
                st.dataframe(pd.DataFrame({"Indicator": list(snap), "Value": [round(float(x), 2) if pd.notna(x) else None for x in snap.values()]}),
                             hide_index=True, width="stretch", height=600)
            trend = "Uptrend" if last["Close"] > last["SMA50"] > last["SMA200"] else \
                "Downtrend" if last["Close"] < last["SMA50"] < last["SMA200"] else "Sideways / transition"
            st.markdown(f"**Trend:** {trend} · **Supertrend:** {'🟢 bullish' if last['STdir'] == 1 else '🔴 bearish'} · "
                        f"**ADX:** {'trending' if last['ADX'] > 25 else 'non-trending'} · "
                        f"**Weekly:** {'🟢 above rising 30-week MA' if bool(last.get('W Trend Up')) else '⚪ not in a weekly uptrend'}")

    with t_ms:
        view = st.segmented_control("Chart view", ["Market Structure", "Market Cycle"], default="Market Structure",
                                    key=f"an_ms_{sym}") or "Market Structure"
        levels_chart(d, None, None, height=760, bars=bars, title="", mode="structure" if view == "Market Structure" else "cycle")
        st.caption("Swing highs/lows, swing trendlines, demand/supply zones, fair-value gaps and BOS / CHoCH." if view == "Market Structure"
                   else "Phase bands are estimates from recent price slope, range and prior trend: visual context only.")

    with t_quant:
        _quant(sym, d)

    with t_fund:
        _fundamentals(sym, ctx)


def _drawings(sym, d, hits, hit, plan, candles, sr, ctx, bars) -> None:
    c = st.columns([2.6, 1.4, 1])
    layers = set(c[0].pills("Draw", DRAW_LAYERS, selection_mode="multi", default=DRAW_LAYERS[:4], key="an_layers",
                            label_visibility="collapsed") or [])
    opts = [x["setup"] for x in hits] + (["All"] if len(hits) > 1 else [])
    chosen = c[1].selectbox("Patterns", opts or ["All"], index=opts.index(hit["setup"]) if hit and hit["setup"] in opts else 0,
                            key=f"an_draw_sel_{sym}_{hit['setup'] if hit else ''}", label_visibility="collapsed",
                            help="Which detected setup to draw (defaults to the active setup; 'All' overlays every one)")
    height = {"M": 600, "L": 760, "XL": 920}[c[2].segmented_control("Size", ["M", "L", "XL"], default="L", key="an_draw_size",
                                                                    label_visibility="collapsed") or "L"]
    ov = AN.drawing_overlay(d, hits, candles, sr, layers, chosen, bars)
    levels_chart(d, plan if "Trade levels" in layers else None, None, height=height, bars=bars, title=f"{sym} · drawings",
                 mode="custom", overlay=ov)
    st.caption("Coloured lines / boxes = detected chart patterns (each setup its own colour) · ▲ green / ▼ red = bullish / bearish "
               "candlestick patterns with their bars boxed · dashed green / red = support / resistance (×touches) · "
               "blue / red / green = entry / stop / targets.")

    p1, p2 = st.columns([1.25, 1])
    with p1, ui.panel("Detected patterns", "", key="an_pat", sub="Active on the latest bar"):
        if hits:
            st.dataframe(pd.DataFrame([{"Setup": x["setup"], "Category": CATEGORY_OF.get(x["setup"], ""), "Status": x["status"],
                                        "Score": round(x["score"]), "Entry": round(x["entry"], 2), "Stop": round(x["stop"], 2),
                                        "Evidence": x["notes"]} for x in hits]),
                         hide_index=True, width="stretch", height=min(38 + 35 * len(hits), 320),
                         column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d")})
        else:
            ui.empty("No chart, candlestick or momentum pattern is active on the latest bar.")
    with p2, ui.panel("Candlestick patterns · last 120 sessions", "", key="an_cdl", sub="With 3-session follow-through"):
        if candles.empty:
            ui.empty("No candlestick patterns printed recently.")
        else:
            cv = candles.assign(date=candles["date"].dt.strftime("%d %b %Y"))[["date", "pattern", "bias", "follow_through", "close"]]
            st.dataframe(cv, hide_index=True, width="stretch", height=320,
                         column_config={"follow_through": st.column_config.TextColumn("Follow-through"),
                                        "close": st.column_config.NumberColumn("Close", format="%.2f")})
            done = candles[candles["follow_through"].isin(["confirmed", "failed"])]
            if len(done) >= 3:
                st.caption(f"On this stock, {(done['follow_through'] == 'confirmed').mean() * 100:.0f}% of the last {len(done)} "
                           "candlestick signals were confirmed within 3 sessions.")

    checks = AN.execution_checks(d, hit, plan, ctx)
    vd = AN.verdict(checks)
    st.divider()
    ui.html_block(f"<div style='font:700 20px var(--sans);margin-bottom:6px'>Trade execution plan · {ui.esc(hit['setup'] if hit else 'custom plan')}</div>")
    e1, e2 = st.columns([1.15, 1])
    with e1:
        _verdict_card(vd)
        with ui.panel("On what basis — pre-trade checklist", "", key="an_basis",
                      sub=f"{sum(c_['ok'] for c_ in checks)} of {len(checks)} checks pass · weighted score {vd['score']}/100"):
            _checklist(checks)
        with ui.panel("Why this trade", "", key="an_why"):
            row = {"Setup": hit["setup"] if hit else "Custom", "Notes": hit["notes"] if hit else "", "RS Rating": ctx.get("rs_rating"),
                   "TT Score": (ctx.get("tt") or {}).get("score"), "Entry": plan["Entry"], "Stop": plan["Stop"]}
            for r in trade_reasons(row, d):
                st.markdown(f"- {r}")
    with e2:
        with ui.panel("Execution steps", "", key="an_steps", sub=f"{plan['Qty']:,} shares · risk ₹{plan['Risk ₹']:,.0f}"):
            _steps(AN.execution_steps(plan, hit, sr))
        with ui.panel("How to improve this trade", "", key="an_improve", sub="What has to change before it becomes an A+ setup"):
            if vd["improve"]:
                for tip in vd["improve"]:
                    st.markdown(f"- {tip}")
            else:
                st.markdown("- Every check passes. Keep risk at plan size, and only act when the entry trigger fires on volume.")
            alt = [x for x in hits if hit and x["setup"] != hit["setup"]]
            if alt:
                st.caption("Other setups on this stock: " + ", ".join(f"{x['setup']} ({x['score']:.0f})" for x in alt[:5]) +
                           " — pick one under *Active setup* to compare its plan.")
    nxt = ctx.get("next_results")
    sector_q = ctx.get("quadrant")
    res_txt = f"{pd.Timestamp(nxt):%d %b %Y}" if nxt is not None and pd.notna(nxt) else "not announced"
    ui.html_block(f"<div class='mut' style='font-size:12px;margin-top:6px'>Context: regime {ui.esc(ctx.get('regime_state') or '–')} · "
                  f"sector {ui.colored(sector_q or '–', QUAD_COLOR.get(sector_q or ''))} · next results {res_txt}</div>")


def _quant(sym: str, d: pd.DataFrame) -> None:
    with db.market(read_only=True) as con:
        bench = runner.benchmark(con)
    yrs = st.segmented_control("Lookback", ["1Y", "2Y", "All"], default="1Y", key="an_q_lb") or "1Y"
    n = {"1Y": 252, "2Y": 504, "All": len(d)}[yrs]
    close = d["Close"].iloc[-n:]
    met = AN.risk_metrics(close, bench.reindex(close.index).ffill() if len(bench) else None)
    q1, q2 = st.columns([1, 2])
    with q1:
        st.dataframe(AN.format_metrics(met), hide_index=True, width="stretch", height=600)
    with q2:
        mom = AN.momentum(d["Close"])
        ui.tiles([ui.tile(f"Return {k}", ui.updown(v, 1), "", C["green"] if (v or 0) > 0 else C["red"]) for k, v in mom.items()], cols=5)
        _, dd = AN.max_drawdown(close)
        if len(bench):
            ui.section("Growth of 100 vs NIFTY 50")
            st.plotly_chart(AC.growth_chart(close, bench, sym), width="stretch", config=CONFIG, key=f"an_g_{sym}")
        ui.section("Drawdown %")
        st.plotly_chart(AC.drawdown_chart(dd), width="stretch", config=CONFIG, key=f"an_dd_{sym}")
        ui.section("Daily return distribution %")
        st.plotly_chart(AC.returns_hist(close.pct_change().dropna()), width="stretch", config=CONFIG, key=f"an_h_{sym}")
    h = met.get("Hurst Exponent", np.nan)
    if pd.notna(h):
        st.caption(f"Hurst {h:.2f}: " + ("trending / persistent — breakouts tend to follow through." if h > 0.55 else
                                         "mean-reverting — prefer pullback entries and quicker profit-taking." if h < 0.45 else
                                         "random-walk-like — no strong persistence either way."))


def _fundamentals(sym: str, ctx: dict) -> None:
    f = data.q("SELECT * FROM fundamentals WHERE symbol = ?", sym)
    fr = f.iloc[0] if not f.empty else None
    nxt = ctx.get("next_results")
    ui.tiles([ui.tile("P/E", ui.fmt(fr["pe"] if fr is not None else None, 1), "", C["amber"]),
              ui.tile("EPS (TTM)", ui.fmt(fr["eps_ttm"] if fr is not None else None, 2), "", C["amber"]),
              ui.tile("Market cap", ui.crore(fr["mcap"]) if fr is not None else "–", "", C["amber"]),
              ui.tile("Promoter %", ui.fmt(fr["promoter_pct"] if fr is not None else None, 1, pct=True), "", C["amber"]),
              ui.tile("Next results", pd.Timestamp(nxt).strftime("%d %b %Y") if nxt is not None and pd.notna(nxt) else "–",
                      f"in {ctx['earnings_bdays']} sessions" if ctx.get("earnings_bdays") is not None else "", C["white"])], cols=5)
    qr = data.q("SELECT quarter, sales, sales_chg_pct, eps, eps_chg_pct FROM quarterly_results WHERE symbol = ? AND NOT is_annual "
                "ORDER BY quarter DESC LIMIT 8", sym)
    if not qr.empty:
        ui.section("Quarterly results")
        ui.table(qr.rename(columns={"sales_chg_pct": "sales YoY %", "eps_chg_pct": "EPS YoY %"}),
                 fmts={"sales": lambda v, r: ui.crore(v), "sales YoY %": lambda v, r: ui.updown(v, 0), "eps": lambda v, r: ui.fmt(v, 2),
                       "EPS YoY %": lambda v, r: ui.updown(v, 0)}, numeric={"sales", "sales YoY %", "eps", "EPS YoY %"})
    ui.section("Extended fundamentals (Yahoo Finance)")
    key = f"an_yf_{sym}"
    if not st.session_state.get(key):
        if st.button("Fetch from Yahoo", key=f"an_yf_btn_{sym}", icon=":material/cloud_download:",
                     help="Valuation, margins, growth and ownership — fetched on demand and cached for a day"):
            st.session_state[key] = True
            st.rerun()
        return
    info = _yahoo(sym)
    vals = [(lab, _fund_value(k, info.get(k))) for k, lab in YAHOO_KEYS.items() if info.get(k) is not None]
    if not vals:
        st.info("Yahoo returned nothing for this symbol right now (network or rate limit). Try again later.")
        return
    ui.tiles([ui.tile(lab, val, "", C["grey"]) for lab, val in vals], cols=4)
    if info.get("longBusinessSummary"):
        with st.expander("Business summary"):
            st.write(info["longBusinessSummary"])


def render() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    ui.page_header("Research", "Stock Analysis",
                   "Every stock ranked by trend, strength and setups — then the full analysis, drawings and execution plan for any one.")
    syms = data.symbols()
    if syms.empty:
        ui.empty("No stocks loaded yet. Run the update from Data & Settings.")
        return
    with st.expander("📋 All stocks — ranked analysis", expanded=True):
        _all_stocks()
    _detail(syms)
