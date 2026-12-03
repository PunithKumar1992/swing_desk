"""Market Dashboard: one screen for the day - indices, regime, breadth, sector heat, latest setups, watchlist alerts,
FII / DII flows and top movers. Click a setup or a watchlist name to open it in Stock Analysis."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swingdesk.scanboard import runner
from ui import components as ui, data, shell
from ui.charts import base_layout
from ui.theme import C, STATE_COLOR
from views.pulse import COMPONENTS, POSTURE

INDICES = [("NIFTY 50", "NIFTY 50"), ("NIFTY 500", "NIFTY 500"), ("NIFTY BANK", "BANK NIFTY"), ("NIFTY IT", "NIFTY IT"),
           ("NIFTY MIDCAP 100", "MIDCAP 100"), ("INDIA VIX", "INDIA VIX")]
STATE_LABEL = {"GREEN": "Risk-On", "YELLOW": "Caution", "ORANGE": "Defensive", "RED": "Risk-Off"}
PERIOD_COL = {"1D": "ret_1d", "1W": "ret_5d", "1M": "ret_21d", "3M": "ret_63d"}
CSS = """<style>
.db-idx {background:var(--panel, #121826); border:1px solid #232D40; border-radius:10px; padding:10px 12px 0 12px}
.db-idx .n {font:600 11px var(--sans); color:var(--muted); letter-spacing:.06em}
.db-idx .v {font:700 22px var(--sans); color:var(--text); margin-top:2px}
.db-chk {padding:4px 0; font-size:14px}
.db-badge {display:inline-block; padding:6px 14px; border-radius:20px; border:1px solid var(--bc); color:var(--bc); font-weight:700;
           background:color-mix(in srgb, var(--bc) 12%, transparent)}
</style>"""


# ------------------------------------------------------------------ data
def _index_hist(days: int = 130) -> pd.DataFrame:
    return data.q("""SELECT index_name, date, close FROM (
                       SELECT *, row_number() OVER (PARTITION BY index_name ORDER BY date DESC) rk FROM index_prices)
                     WHERE rk <= ? ORDER BY index_name, date""", max(days, 210))


def _spark(s: pd.Series, up: bool) -> go.Figure:
    col = C["green"] if up else C["red"]
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines", line=dict(color=col, width=1.5), fill="tozeroy",
                               fillcolor="rgba(34,197,94,.12)" if up else "rgba(240,68,82,.12)", hoverinfo="skip"))
    lo, hi = float(s.min()), float(s.max())
    fig.update_layout(height=70, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False, range=[lo - (hi - lo) * 0.05, hi + (hi - lo) * 0.05]))
    return fig


def _go_analysis(sym: str) -> None:
    shell.go("analysis", an_symbol=sym)


# ------------------------------------------------------------------ sections
def _indices(hist: pd.DataFrame) -> None:
    cols = st.columns(len(INDICES))
    for col, (name, label) in zip(cols, INDICES):
        s = hist[hist["index_name"] == name].set_index("date")["close"]
        with col:
            if len(s) < 2:
                ui.html_block(f"<div class='db-idx'><div class='n'>{label}</div><div class='v'>–</div></div>")
                continue
            chg = (s.iloc[-1] / s.iloc[-2] - 1) * 100
            w = s.iloc[-60:]
            good = chg >= 0 if name != "INDIA VIX" else chg <= 0  # rising VIX is bad news
            r1m = (s.iloc[-1] / s.iloc[-22] - 1) * 100 if len(s) > 22 else None
            m1 = f" <span class='mut'>· 1M {r1m:+.1f}%</span>" if r1m is not None else ""
            ui.html_block(f"<div class='db-idx'><div class='n'>{label}</div><div class='v'>{s.iloc[-1]:,.2f}</div>"
                          f"<div style='font-size:12.5px'>{ui.colored(f'{chg:+.2f}%', C['green'] if good else C['red'])}{m1}</div></div>")
            st.plotly_chart(_spark(w, (w.iloc[-1] >= w.iloc[0]) if name != "INDIA VIX" else (w.iloc[-1] <= w.iloc[0])),
                            width="stretch", config={"displayModeBar": False, "staticPlot": True}, key=f"db_sp_{name}")


def _regime(hist: pd.DataFrame, rg: pd.Series | None) -> None:
    with ui.panel("Market regime", "", key="db_regime", sub="Quick index checks + the 7-part regime score"):
        n = hist[hist["index_name"] == "NIFTY 50"].set_index("date")["close"]
        vix = hist[hist["index_name"] == "INDIA VIX"].set_index("date")["close"]
        checks = []
        if len(n) >= 200:
            m20, m50, m200 = n.rolling(20).mean().iloc[-1], n.rolling(50).mean().iloc[-1], n.rolling(200).mean().iloc[-1]
            c = n.iloc[-1]
            checks += [(f"NIFTY above 20 DMA ({m20:,.0f})", c > m20), (f"NIFTY above 50 DMA ({m50:,.0f})", c > m50),
                       (f"NIFTY above 200 DMA ({m200:,.0f})", c > m200), ("50 DMA above 200 DMA", m50 > m200)]
        if len(vix):
            checks.append((f"India VIX below 18 ({vix.iloc[-1]:.1f})", vix.iloc[-1] < 18))
        ui.html_block("".join(f"<div class='db-chk'>{'✅' if ok else '❌'} {ui.esc(t)}</div>" for t, ok in checks))
        if rg is None:
            return
        ui.html_block(f"<div style='margin-top:10px;font-weight:700'>Regime score {rg['score']:.0f}/100 · "
                      f"{ui.colored(rg['state'], STATE_COLOR.get(rg['state']))} · risk ×{rg['risk_mult']:g}</div>")
        st.progress(min(max(float(rg["score"]) / 100, 0.0), 1.0))
        comp = "".join(f"<div style='display:flex;justify-content:space-between;font-size:12.5px'><span class='mut'>{lab}</span>"
                       f"<span>{rg[k]:.0f}/{mx}</span></div>" for k, lab, mx, _ in COMPONENTS if pd.notna(rg.get(k)))
        ui.html_block(comp)
        ui.html_block(f"<div class='mut' style='font-size:12.5px;margin-top:8px'>{ui.esc(POSTURE.get(rg['state'], ''))}</div>")


def _breadth(day) -> None:
    with ui.panel("Breadth", "", key="db_breadth", sub="Liquid NSE stocks"):
        br = data.q("SELECT * FROM market_breadth ORDER BY date DESC LIMIT 30")
        if br.empty:
            ui.empty("No breadth data yet.")
            return
        b = br.iloc[0]
        ad = b["adv"] / max(b["dec"], 1)
        ui.tiles([ui.tile("Adv / Dec", f"{int(b['adv'])} / {int(b['dec'])}", f"A/D {ad:.2f}", C["green"] if ad >= 1 else C["red"]),
                  ui.tile("% > 50 DMA", f"{b['pct_above50']:.0f}%", f"5d ago {br['pct_above50'].iloc[min(5, len(br) - 1)]:.0f}%",
                          C["green"] if b["pct_above50"] >= 50 else C["red"]),
                  ui.tile("% > 200 DMA", f"{b['pct_above200']:.0f}%", "", C["green"] if b["pct_above200"] >= 50 else C["red"]),
                  ui.tile("New highs / lows", f"{int(b['new_highs'])} / {int(b['new_lows'])}", "52-week",
                          C["green"] if b["new_highs"] >= b["new_lows"] else C["red"])], cols=2)
        r = data.q("SELECT ret_1 * 100 r FROM indicators WHERE date = ? AND liquid AND ret_1 IS NOT NULL", day)["r"].clip(-10, 10)
        if not r.empty:
            fig = go.Figure(go.Histogram(x=r, xbins=dict(start=-10, end=10, size=0.5), marker_color=C["blue"]))
            fig.add_vline(x=0, line=dict(color=C["faint"], dash="dot"))
            base_layout(fig, 190)
            fig.update_layout(bargap=0.05, margin=dict(l=4, r=4, t=4, b=24), xaxis_title="1-day % change (clipped ±10%)")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="db_hist")
        t = br.sort_values("date")
        fig = go.Figure(go.Scatter(x=t["date"], y=t["pct_above50"], mode="lines", line=dict(color=C["amber"], width=1.5),
                                   name="% above 50 DMA"))
        fig.add_hline(y=50, line=dict(color=C["faint"], dash="dot"))
        st.plotly_chart(base_layout(fig, 110), width="stretch", config={"displayModeBar": False}, key="db_b50")
        ui.html_block(f"<div class='mut' style='font-size:12px'>{int(b['n_liquid'])} stocks · 30-day trend of % above 50 DMA · "
                      f"Stage-2 share {b['stage2_pct']:.0f}%</div>")


def _sector_heat() -> None:
    with ui.panel("Sector heat", "", key="db_sector", sub="Equal-weight sector return · colour = RRG quadrant on hover"):
        per = st.segmented_control("Period", list(PERIOD_COL), default="1W", key="db_sec_per", label_visibility="collapsed") or "1W"
        s = data.q(f"SELECT sector, {PERIOD_COL[per]} r, quadrant, pct_above50 FROM sector_daily "
                   "WHERE date = (SELECT max(date) FROM sector_daily) AND r IS NOT NULL ORDER BY r")
        if s.empty:
            ui.empty("No sector data yet.")
            return
        top = pd.concat([s.head(8), s.tail(10)]).drop_duplicates("sector") if len(s) > 18 else s
        fig = go.Figure(go.Bar(x=top["r"], y=top["sector"], orientation="h",
                               marker_color=[C["green"] if v >= 0 else C["red"] for v in top["r"]],
                               text=[f"{v:+.1f}%" for v in top["r"]], textposition="outside", cliponaxis=False,
                               customdata=np.stack([top["quadrant"].fillna("–"), top["pct_above50"].fillna(0)], axis=1),
                               hovertemplate="%{y}: %{x:+.2f}%<br>%{customdata[0]} · %{customdata[1]:.0f}% above 50 DMA<extra></extra>"))
        base_layout(fig, max(300, 22 * len(top)))
        fig.update_layout(margin=dict(l=4, r=40, t=4, b=4), hovermode="closest")
        fig.update_yaxes(side="left", tickfont=dict(size=11))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="db_sec")
        lead = s[s["quadrant"].isin(["Leading", "Improving"])]["sector"].tolist()
        ui.html_block(f"<div class='mut' style='font-size:12px'>{len(s)} sectors" + (" · showing top 10 and bottom 8" if len(s) > 18 else "")
                      + (f" · Leading/Improving: {ui.esc(', '.join(lead[:6]))}" if lead else " · no sector in Leading/Improving") + "</div>")


def _setups() -> None:
    runs = runner.runs(1)
    ui.html_block("<div style='font:700 22px var(--sans);margin:18px 0 2px'>🎯 Latest setups</div>")
    if runs.empty:
        ui.empty("No Scan Board run yet. Open Scan Board and press Re-scan.")
        return
    run = runs.iloc[0]
    df = runner.results(int(run["id"]))
    if df.empty:
        ui.empty("The last run found no setups.")
        return
    c = st.columns([2.2, 1.2, 1])
    mode = c[0].segmented_control("Show", ["Actionable", "All", "Best per stock"], default="Actionable", key="db_set_mode",
                                  label_visibility="collapsed") or "Actionable"
    min_rs = c[1].slider("Min RS", 0, 99, 70, key="db_set_rs")
    c[2].caption(f"Run #{int(run['id'])} · {str(run['run_at'])[:16].replace('T', ' ')} · data {run['asof']} · {len(df):,} setups")
    v = df[df["RS Rating"].fillna(0) >= min_rs]
    if mode == "Actionable":  # at / through the pivot, not chasing, risk sane
        v = v[v["Status"].isin(["Breakout", "At pivot", "Above pivot"]) & (v["Dist to Entry %"].between(-3, 3)) & (v["Risk %"] <= 8)]
    if mode != "All":
        v = v.sort_values("Score", ascending=False).drop_duplicates("Symbol")
    v = v.sort_values(["Score", "RS Rating"], ascending=False).reset_index(drop=True)
    cols = [x for x in ["Symbol", "Setup", "Status", "Score", "Close", "Chg %", "Entry", "Dist to Entry %", "Stop", "Risk %", "T2", "R:R",
                        "RS Rating", "Vol Ratio", "Industry"] if x in v.columns]
    ev = st.dataframe(v[cols], hide_index=True, width="stretch", height=min(38 + 35 * max(len(v), 1), 430), on_select="rerun",
                      selection_mode="single-row", key=f"db_set_{mode}",
                      column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
                                     "RS Rating": st.column_config.NumberColumn("RS", format="%d"),
                                     "Chg %": st.column_config.NumberColumn(format="%+.2f%%"),
                                     "Dist to Entry %": st.column_config.NumberColumn("To entry", format="%+.1f%%"),
                                     "Risk %": st.column_config.NumberColumn(format="%.1f%%"),
                                     "Vol Ratio": st.column_config.NumberColumn("Vol ×", format="%.2f")})
    st.caption(f"{v['Symbol'].nunique()} stocks · Actionable = at/through the pivot, within ±3% of entry, risk ≤ 8%. "
               "Click a row to open its full analysis.")
    if ev.selection.rows:
        _go_analysis(v.iloc[ev.selection.rows[0]]["Symbol"])
        st.rerun()


def _watchlist(day) -> None:
    with ui.panel("Watchlist alerts", "", key="db_wl", sub="Price vs your saved pivot and stop"):
        wl = data.uq("SELECT symbol, tier, pivot, stop, target, setup FROM watchlist ORDER BY tier, symbol")
        if wl.empty:
            ui.empty("Watchlist is empty. Add stocks from Stock Analysis or Scan Board (☆ Watch) to get alerts here.")
            return
        px = data.q("SELECT a.symbol, a.c, a.prev_c, a.h, a.l FROM prices_adj a WHERE a.date = ? AND list_contains(?, a.symbol)",
                    day, wl["symbol"].tolist())
        m = wl.merge(px, on="symbol", how="left")

        def alert(r):
            if pd.isna(r["c"]):
                return "no price", C["grey"], 9
            if pd.notna(r["stop"]) and r["l"] <= r["stop"]:
                return "STOP HIT", C["red"], 0
            if pd.notna(r["target"]) and r["h"] >= r["target"]:
                return "TARGET HIT", C["green"], 1
            if pd.notna(r["pivot"]) and r["c"] > r["pivot"] and (pd.isna(r["prev_c"]) or r["prev_c"] <= r["pivot"]):
                return "TRIGGERED today", C["green"], 2
            if pd.notna(r["pivot"]) and r["c"] > r["pivot"]:
                return "above pivot", C["blue"], 4
            if pd.notna(r["pivot"]) and r["c"] >= r["pivot"] * 0.98:
                return "within 2% of pivot", C["yellow"], 3
            return "waiting", C["grey"], 5

        m[["alert", "_c", "_o"]] = m.apply(lambda r: pd.Series(alert(r)), axis=1)
        m["to pivot %"] = (m["pivot"] / m["c"] - 1) * 100
        m = m.sort_values(["_o", "to pivot %"])
        ui.table(m[["symbol", "alert", "c", "pivot", "to pivot %", "stop", "target", "setup"]].rename(columns={"c": "close"}),
                 fmts={"alert": lambda v, r: ui.tag(v, m.loc[r.name, "_c"]), "close": lambda v, r: ui.fmt(v),
                       "pivot": lambda v, r: ui.fmt(v), "stop": lambda v, r: ui.fmt(v), "target": lambda v, r: ui.fmt(v),
                       "to pivot %": lambda v, r: ui.fmt(v, 1, pct=True, sign=True)},
                 numeric={"close", "pivot", "to pivot %", "stop", "target"})
        hot = m[m["_o"] <= 3]
        if not hot.empty:
            pick = st.selectbox("Open in Stock Analysis", hot["symbol"].tolist(), key="db_wl_pick", index=None, placeholder="open an alert…")
            if pick:
                _go_analysis(pick)
                st.rerun()


def _flows() -> None:
    with ui.panel("FII / DII activity", "", key="db_fii", sub="Cash market, ₹ Cr"):
        f = data.q("SELECT * FROM fii_dii ORDER BY date DESC LIMIT 20")
        if f.empty:
            ui.empty("No FII / DII data yet.")
            return
        s5, s20 = f.head(5), f
        ui.tiles([ui.tile("FII today", ui.updown(f["fii_net"].iloc[0], 0, pct=False), f"{pd.Timestamp(f['date'].iloc[0]):%d %b}", C["blue"]),
                  ui.tile("DII today", ui.updown(f["dii_net"].iloc[0], 0, pct=False), "", C["violet"]),
                  ui.tile("FII 5 / 20 days", ui.updown(s5["fii_net"].sum(), 0, pct=False), f"20d {s20['fii_net'].sum():+,.0f}", C["blue"]),
                  ui.tile("DII 5 / 20 days", ui.updown(s5["dii_net"].sum(), 0, pct=False), f"20d {s20['dii_net'].sum():+,.0f}", C["violet"])],
                 cols=4)
        t = f.sort_values("date")
        fig = go.Figure([go.Bar(x=t["date"], y=t["fii_net"], name="FII net", marker_color=C["blue"]),
                         go.Bar(x=t["date"], y=t["dii_net"], name="DII net", marker_color=C["violet"])])
        base_layout(fig, 200, legend=True)
        fig.update_layout(barmode="group", margin=dict(l=4, r=4, t=24, b=4))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="db_fii_chart")
        tb = f.head(5)[["date", "fii_buy", "fii_sell", "fii_net", "dii_buy", "dii_sell", "dii_net"]].copy()
        tb["date"] = pd.to_datetime(tb["date"]).dt.strftime("%d-%b")
        ui.table(tb.rename(columns={"fii_buy": "FII buy", "fii_sell": "FII sell", "fii_net": "FII net", "dii_buy": "DII buy",
                                    "dii_sell": "DII sell", "dii_net": "DII net"}),
                 fmts={**{k: (lambda v, r: ui.fmt(v, 0)) for k in ("FII buy", "FII sell", "DII buy", "DII sell")},
                       "FII net": lambda v, r: ui.updown(v, 0, pct=False), "DII net": lambda v, r: ui.updown(v, 0, pct=False)},
                 numeric={"FII buy", "FII sell", "FII net", "DII buy", "DII sell", "DII net"})


def _movers(day) -> None:
    with ui.panel("Top movers", "", key="db_movers", sub="Liquid stocks today (moves beyond ±20% circuit excluded as corporate-action gaps)"):
        mv = data.q("""SELECT i.symbol, i.c, i.ret_1 * 100 chg, i.rvol, r.rs_rating rs FROM indicators i
                       LEFT JOIN rs_daily r ON r.symbol = i.symbol AND r.date = i.date
                       WHERE i.date = ? AND i.liquid AND i.ret_1 IS NOT NULL
                         AND abs(i.ret_1) <= 0.20""", day)  # >20% = split/bonus gap, not a real move
        if mv.empty:
            return
        a, b = st.columns(2)
        for col, title, part in ((a, "Gainers", mv.nlargest(8, "chg")), (b, "Losers", mv.nsmallest(8, "chg"))):
            with col:
                ui.section(title)
                ui.table(part[["symbol", "c", "chg", "rvol", "rs"]].rename(columns={"c": "close", "chg": "chg %", "rvol": "vol ×", "rs": "RS"}),
                         fmts={"close": lambda v, r: ui.fmt(v), "chg %": lambda v, r: ui.updown(v, 1), "vol ×": lambda v, r: ui.fmt(v, 1),
                               "RS": lambda v, r: ui.fmt(v, 0)}, numeric={"close", "chg %", "vol ×", "RS"})


# ------------------------------------------------------------------ page
def render() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    rg = data.regime_row()
    day = data.q("SELECT max(date) d FROM indicators")["d"].iloc[0]
    if day is None or pd.isna(day):
        ui.empty("No market data yet. Run the update from Data & Settings.")
        return
    h = st.columns([4, 1])
    with h[0]:
        ui.page_header("Market", "Market Dashboard", f"{pd.Timestamp(day):%A, %d %B %Y} market data · page loaded "
                                                     f"{datetime.now():%H:%M} IST")
    if rg is not None:
        col = STATE_COLOR.get(rg["state"], C["grey"])
        h[1].markdown(f"<div style='text-align:right;margin-top:26px'><span class='db-badge' style='--bc:{col}'>"
                      f"{STATE_LABEL.get(rg['state'], rg['state'])} · {rg['state']}</span></div>", unsafe_allow_html=True)
    hist = _index_hist()
    _indices(hist)
    a, b, c = st.columns([1, 1.25, 1.2])
    with a:
        _regime(hist, rg)
    with b:
        _breadth(day)
    with c:
        _sector_heat()
    _setups()
    w, f = st.columns([1, 1.1])
    with w:
        _watchlist(day)
        _movers(day)
    with f:
        _flows()
