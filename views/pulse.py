"""1) Pulse - is the market healthy enough to take new longs?"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from swingdesk.core import config
from ui import charts, components as ui, data
from ui.theme import C, STATE_COLOR

COMPONENTS = [
    ("c_trend", "Index trend", 20, "Nifty 500 above 50 DMA (6), above 200 DMA (6), 50>200 (4), 50 DMA rising (4)"),
    ("c_breadth", "Breadth", 25, "% above 50 DMA (10) + % above 200 DMA (8) + A/D line above its 20-day avg (7)"),
    ("c_leadership", "Leadership", 15, "5-day net new highs (8) + 10-day 4% up vs 4% down ratio (7)"),
    ("c_distribution", "Distribution", 10, "Index down 0.2%+ on higher volume in last 25 sessions: 0-2 → 10, 3-4 → 6, 5 → 3"),
    ("c_vol", "Volatility", 10, "India VIX <15 → 10, 15-20 → 7, 20-25 → 3; −3 if VIX +15% in 5 days"),
    ("c_flow", "Inst. flow", 10, "FII+DII 5-day net > 0 (4), FII 20-day > 0 (3), FII index-futures long share (3)"),
    ("c_leaders", "Leader health", 10, "Share of recent breakouts still above entry after 5 days (neutral 5 if <10 samples)"),
]
POSTURE = {"GREEN": "Aggressive · full risk, normal screens, adding on strength is fine",
           "YELLOW": "Selective · half size, only RS 85+ and setup score 75+",
           "ORANGE": "Defensive · tighten stops, no new breakouts, only pocket pivots and pullbacks",
           "RED": "Cash · no new longs, focus on the Short Watchlist"}


def render() -> None:
    ui.page_header('Market', 'Market Pulse', 'Is the market healthy enough to take new long positions today?')
    rg = data.regime_row()
    if rg is None:
        ui.empty("No regime yet. Load data from the Data page (8): run backfill.py once, then update.py daily "
                 "(or python seed_demo.py for an offline demo).")
        return
    d = pd.Timestamp(rg["date"])
    from ui import v2 as ui_v2
    ui_v2.today_line(rg)
    ui_v2.gate_panel()
    br = data.q("SELECT * FROM market_breadth WHERE date = ?", d)
    b = br.iloc[0] if not br.empty else None

    c1, c2, c3 = st.columns([1.15, 1.35, 1.1])
    with c1, ui.panel("Market regime", "PULS", sub="7-component score that sets your risk for the day"):
        col = STATE_COLOR.get(rg["state"], C["grey"])
        ui.html_block(
            f"<div style='display:flex;align-items:center;gap:16px;margin:6px 0 8px 0'><span class='sd-big'>{rg['score']:.0f}</span>"
            f"<div>{ui.state_pill(rg['state'])}<div class='mut' style='margin-top:6px;font-size:13px'>Risk multiplier "
            f"<b class='num' style='color:var(--text)'>{rg['risk_mult']:g}x</b></div></div></div>"
            f"<div style='font-size:13px;color:{col};margin-bottom:8px'>{ui.esc(POSTURE.get(rg['state'], ''))}</div>")
        g = config.get("regime")
        pos = rg["score"]
        segs = [(0, g["orange_min"], C["red"]), (g["orange_min"], g["yellow_min"], C["orange"]),
                (g["yellow_min"], g["green_min"], C["yellow"]), (g["green_min"], 100, C["green"])]
        band = "".join(f"<div style='width:{(b_ - a)}%;background:{c};opacity:.45'></div>" for a, b_, c in segs)
        ui.html_block(f"<div style='position:relative;display:flex;gap:2px;height:8px;border-radius:99px;overflow:visible'>{band}"
                      f"<div style='position:absolute;left:calc({pos}% - 7px);top:-4px;width:14px;height:14px;border-radius:50%;"
                      f"background:#fff;box-shadow:0 0 0 3px {col}66'></div></div>"
                      f"<div style='display:flex;justify-content:space-between;font:500 11px var(--mono);margin-top:4px' class='mut'><span>0</span><span>{g['orange_min']}</span>"
                      f"<span>{g['yellow_min']}</span><span>{g['green_min']}</span><span>100</span></div>")
        rows = []
        for key, name, mx, why in COMPONENTS:
            v = float(rg[key] or 0)
            rows.append(f"<tr title='{ui.esc(why)}'><td class='txt' style='color:var(--muted)'>{name}</td>"
                        f"<td style='width:55%'>{ui.block_bar(v / mx, 16)}</td><td class='n'>{v:g}<span class='mut'>/{mx}</span></td></tr>")
        ui.html_block(f"<table class='sd' style='margin-top:6px'>{''.join(rows)}</table>")
        notes = []
        if rg.get("ftd_flag"):
            notes.append("<span class='up'>FOLLOW-THROUGH DAY</span> – early green-light hint")
        if b is not None and b.get("thrust_flag"):
            notes.append("<span class='up'>BREADTH THRUST</span> (Zweig)")
        if rg.get("notes"):
            notes.append(f"<span class='mut'>{ui.esc(rg['notes'])}</span>")
        if notes:
            ui.html_block("<div style='margin-top:6px;font-size:12px'>" + "<br>".join(notes) + "</div>")
        with st.expander("What each component measures"):
            ui.table(pd.DataFrame([(n, m, w) for _, n, m, w in COMPONENTS], columns=["component", "max", "rule"]))

    with c2, ui.panel("Indices", "IDX", sub="Advancers vs decliners and trend for each index"):
        ib = data.q("SELECT * FROM index_breadth WHERE date = ? ORDER BY members DESC", d)
        if ib.empty:
            ui.empty("index members not loaded yet")
        else:
            ib["trend"] = ib["pct_above_ema50"].map(lambda x: "UP" if x >= 60 else ("DOWN" if x < 40 else "MIXED"))
            ib["ad"] = list(zip(ib["adv"], ib["dec"]))
            ui.table(ib[["index_name", "close", "ret_1d", "ad", "pct_above_ema20", "pct_above_ema50", "trend"]].rename(
                columns={"index_name": "index", "ret_1d": "1d %", "ad": "adv / dec", "pct_above_ema20": ">EMA20", "pct_above_ema50": ">EMA50"}),
                fmts={"close": lambda v, r: ui.fmt(v, 0) if pd.notna(v) else "<span class='mut' title='no official close loaded; equal-weight return shown'>–</span>",
                      "1d %": lambda v, r: ui.updown(v), "adv / dec": lambda v, r: ui.ad_bar(*v),
                      ">EMA20": lambda v, r: ui.fmt(v, 0, pct=True), ">EMA50": lambda v, r: ui.fmt(v, 0, pct=True),
                      "trend": lambda v, r: ui.tag(v, C["green"] if v == "UP" else C["red"] if v == "DOWN" else C["yellow"])},
                numeric={"close", "1d %", ">EMA20", ">EMA50"})
        if b is not None:
            ui.html_block("<div style='margin-top:8px'></div>")
            ui.tiles([
                ui.tile("All liquid A/D", ui.ad_bar(b["adv"], b["dec"]), f"{int(b['n_liquid'])} liquid stocks"),
                ui.tile("New highs / lows", f"<span class='up'>{int(b['new_highs'])}</span> / <span class='down'>{int(b['new_lows'])}</span>",
                        f"net {int(b['new_highs'] - b['new_lows']):+d}", C["green"] if b["new_highs"] >= b["new_lows"] else C["red"]),
                ui.tile("4% up / down", f"<span class='up'>{int(b['up4'])}</span> / <span class='down'>{int(b['down4'])}</span>", "on rising volume"),
                ui.tile("Stage 2 share", ui.fmt(b["stage2_pct"], 1, pct=True), "of liquid stocks", C["yellow"]),
            ], cols=2)

    with c3, ui.panel("Participation", "MA", sub="Share of liquid stocks above key averages"):
        if b is None:
            ui.empty("no breadth")
        else:
            rows = []
            for k in (10, 20, 50, 100):
                p = b[f"pct_above_ema{k}"]
                rows.append(f"<tr><td class='txt' style='color:var(--muted)'>{k} EMA</td><td class='n'><b>{p:.0f}%</b></td>"
                            f"<td class='n'>{int(b[f'n_above_ema{k}']):,}</td><td>{ui.block_bar(p / 100, 14)}</td></tr>")
            ui.html_block(f"<table class='sd'><thead><tr><th>Average</th><th class='n'>Share</th><th class='n'>Stocks</th><th></th></tr></thead>"
                          f"<tbody>{''.join(rows)}</tbody></table>"
                          "<div class='mut' style='font-size:12px;margin-top:6px'>Read short to long: 10/20 EMA turn first, 50/100 confirm.</div>")
            ui.section("Simple MAs")
            ui.kv([("> 20 DMA", ui.fmt(b["pct_above20"], 1, pct=True)), ("> 50 DMA", ui.fmt(b["pct_above50"], 1, pct=True)),
                   ("> 200 DMA", ui.fmt(b["pct_above200"], 1, pct=True))], cols=3)
            ui.section("Flows · volatility · leaders")
            fl = data.q("SELECT date, fii_net, dii_net FROM fii_dii WHERE date <= ? ORDER BY date DESC LIMIT 20", d)
            vix = data.q("SELECT close FROM index_prices WHERE index_name='INDIA VIX' AND date <= ? ORDER BY date DESC LIMIT 6", d)
            items = []
            if not fl.empty:
                items += [("FII 5d", ui.updown(fl["fii_net"].head(5).sum(), 0, False)), ("DII 5d", ui.updown(fl["dii_net"].head(5).sum(), 0, False)),
                          ("FII 20d", ui.updown(fl["fii_net"].sum(), 0, False))]
            if not vix.empty:
                ch = (vix["close"].iloc[0] / vix["close"].iloc[-1] - 1) * 100 if len(vix) > 1 else None
                items += [("India VIX", f"<span class='key'>{vix['close'].iloc[0]:.2f}</span> {ui.updown(ch)}")]
            items += [("Dist. days /25", f"<span class='{'down' if rg['dist_days'] >= 5 else 'key'}'>{int(rg['dist_days'])}</span>"),
                      ("Cap divergence 21d", ui.updown(b.get("cap_divergence"), 1)),
                      ("Up / down vol", ui.fmt((b["up_vol"] or 0) / max(b["down_vol"] or 1, 1), 2) + "x")]
            ui.kv(items, cols=3)

    hist = data.q("""SELECT r.date, r.score, r.state, p.close, m.pct_above50, m.pct_above200, m.ad_line, m.pct_above_ema20,
                            m.new_highs - m.new_lows AS net_highs
                     FROM regime r LEFT JOIN market_breadth m USING (date)
                     LEFT JOIN (SELECT date, close FROM index_prices WHERE index_name = ?) p USING (date)
                     ORDER BY r.date""", config.get("benchmark", "NIFTY 500"))
    period = st.segmented_control("Period", ["6M", "1Y", "2Y", "ALL"], default="1Y", key="pulse_period", label_visibility="collapsed")
    n = {"6M": 126, "1Y": 252, "2Y": 504}.get(period or "1Y", len(hist))
    h = hist.tail(n).copy()
    c4, c5 = st.columns([1.7, 1])
    with c4, ui.panel(f"{config.get('benchmark')} with 50 / 200 DMA · regime strip", "PULS CHRT"):
        full = hist.copy()
        full["dma50"] = full["close"].rolling(50, min_periods=30).mean()
        full["dma200"] = full["close"].rolling(200, min_periods=120).mean()
        hh = full.tail(n)
        st.plotly_chart(charts.line_chart(hh, "date", {"close": C["white"], "dma50": C["amber"], "dma200": C["grey"]},
                                          height=320, bands=hh[["date", "state"]]), width="stretch", config=charts.CONFIG)
    with c5, ui.panel("Regime score history", "HIST", sub="Dotted lines mark the Green / Yellow / Orange thresholds"):
        fig = charts.line_chart(h, "date", {"score": C["yellow"]}, height=320, area="score", legend=False)
        for lvl, colr in ((config.get("regime.green_min"), C["green"]), (config.get("regime.yellow_min"), C["yellow"]),
                          (config.get("regime.orange_min"), C["orange"])):
            fig.add_hline(y=lvl, line=dict(color=colr, width=1, dash="dot"))
        st.plotly_chart(fig, width="stretch", config=charts.CONFIG)
    c6, c7 = st.columns(2)
    with c6, ui.panel("% of liquid stocks above 50 / 200 DMA and 20 EMA", "PULS BRD"):
        st.plotly_chart(charts.line_chart(h, "date", {"pct_above50": C["amber"], "pct_above200": C["white"], "pct_above_ema20": "#4fc3f7"},
                                          height=250), width="stretch", config=charts.CONFIG)
    with c7, ui.panel("Advance / decline line and net new highs", "PULS A/D"):
        fig = charts.line_chart(h, "date", {"ad_line": C["green"]}, height=250, legend=False)
        fig.add_bar(x=h["date"], y=h["net_highs"], marker=dict(color=[C["dim_green"] if v >= 0 else C["dim_red"] for v in h["net_highs"].fillna(0)]),
                    yaxis="y3", name="net highs", opacity=0.8)
        fig.update_layout(yaxis3=dict(overlaying="y", side="left", showgrid=False, visible=False))
        st.plotly_chart(fig, width="stretch", config=charts.CONFIG)
