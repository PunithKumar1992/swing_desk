"""Shared V2 UI blocks: market gate panel, grade chips, sample-size aware stat text."""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import charts, components as ui, data
from .theme import C

GATE_COLOR = {"GREEN": C["green"], "AMBER": C["amber"], "RED": C["red"]}
GRADE_COLOR = {"A": C["green"], "B": C["amber"], "C": "#B8862E", "D": C["red"]}
GEO_COLOR = {"CALM": C["green"], "ELEVATED": C["yellow"], "HIGH": C["orange"], "EXTREME": C["red"], "UNKNOWN": C["grey"]}


def gate_pill(state: str | None) -> str:
    col = GATE_COLOR.get(state or "", C["grey"])
    return (f"<span class='sd-state' style='color:{col};background:{col}1F;box-shadow:inset 0 0 0 1px {col}55'><i></i>"
            f"{ui.esc(state or '–')}</span>")


def grade_tag(g: str | None) -> str:
    return ui.tag(f"Grade {g}", GRADE_COLOR.get(g or "", C["grey"])) if g else ""


def n_text(n, value_html: str, min_n: int | None = None) -> str:
    """Every statistic shows its sample size; below the minimum it reads 'insufficient evidence'."""
    from swingdesk.core import config
    m = min_n if min_n is not None else int(config.get_v2("quant.min_n", 30))
    if n is None or pd.isna(n) or int(n) < m:
        return f"<span class='mut'>insufficient evidence (n={0 if n is None or pd.isna(n) else int(n)})</span>"
    return f"{value_html} <span class='mut'>(n={int(n)})</span>"


def latest_gate(d=None) -> dict | None:
    df = data.q("SELECT * FROM market_gate WHERE date = coalesce(?, (SELECT max(date) FROM market_gate))", d)
    if df.empty:
        return None
    r = df.iloc[0].to_dict()
    r.update(json.loads(r.get("reasons_json") or "{}"))
    return r


def current_gate(rg=None) -> dict:
    """Today's buy rules for guard checks: V2 gate when present, else the V1 regime."""
    g = latest_gate()
    if g is not None:
        return {"state": g["final_state"], "risk_mult": float(g["risk_mult"]), "max_new_entries": int(g["max_new_entries"])}
    rg = rg if rg is not None else data.regime_row()
    if rg is None:
        return {"state": "GREEN", "risk_mult": 1.0, "max_new_entries": None}
    return {"state": rg["state"], "risk_mult": float(rg["risk_mult"]), "max_new_entries": None}


def guard_box(entry: float, stop: float, qty: int, sector: str | None, key: str, on=None) -> tuple[bool, str]:
    """Show the guard-rail checks for a trade about to be recorded. Returns (allowed, note for the journal).
    Blocks can be overridden only by ticking the box and writing a reason, which is saved with the trade."""
    from swingdesk.engines import guards
    issues = guards.check(entry, stop, int(qty or 0), sector, current_gate(), on)
    blocks = [m for lv, m in issues if lv == "block"]
    for lv, m in issues:
        ui.html_block(f"<div class='{'sd-warn' if lv == 'warn' else 'sd-err'}' style='margin:3px 0;"
                      f"{'' if lv == 'warn' else 'border-color:#EF4444;color:#FCA5A5'}'>{'⛔' if lv == 'block' else '⚠️'} {ui.esc(m)}</div>")
    if not blocks:
        return True, ""
    over = st.checkbox("I understand and want to break these rules anyway", key=f"{key}_over")
    why = st.text_input("Why? (saved in the journal so you can review it later)", key=f"{key}_why", disabled=not over)
    if over and why.strip():
        return True, "RULE OVERRIDE: " + why.strip() + " | " + " / ".join(blocks)
    return False, ""


def today_line(rg) -> None:
    """One sentence a beginner can act on, at the top of Pulse."""
    g = latest_gate()
    if g is not None:
        state, n, mult, grade = g["final_state"], int(g["max_new_entries"]), float(g["risk_mult"]), g["min_grade"]
    else:
        state = {"YELLOW": "AMBER", "ORANGE": "RED"}.get(rg["state"], rg["state"])
        n, mult, grade = (3 if state == "GREEN" else 2), float(rg["risk_mult"]), "B"
    if state == "GREEN" and mult > 0:
        text = f"<b>Normal day.</b> Up to <b>{n}</b> new trades at the size Trade Ideas shows. Always place the stop loss."
    elif state == "RED" or mult == 0 or n == 0:
        text = ("<b>No new buys today.</b> Only manage open trades: keep stops in place, move them up, sell at targets. "
                "Sitting in cash is a position.")
    else:
        text = (f"<b>Be selective.</b> At most <b>{n}</b> new trades, at <b>×{mult:g}</b> size, grade <b>{grade}</b> or better, "
                "RS 85+ only. As a beginner, taking no trade today is a fine choice.")
    col = GATE_COLOR.get(state, C["grey"])
    ui.html_block(f"<div class='sd-card' style='border-color:{col}88;background:linear-gradient(90deg,{col}1F,transparent);"
                  f"padding:12px 16px;font-size:15px;margin-bottom:8px'>{gate_pill(state)}&nbsp; <b>Today:</b> {text}</div>")


def gate_panel() -> None:
    """V2 Market Gate on Pulse: final state, risk dial, reasons, geo-stress, 1-month highs, cues, events, digest."""
    g = latest_gate()
    if g is None:
        return
    d = pd.Timestamp(g["date"])
    dg = data.q("SELECT payload_json FROM digest WHERE date = ?", d)
    if not dg.empty:
        p = json.loads(dg["payload_json"].iloc[0])
        lines = p.get("lines", [])
        if lines:
            ui.html_block("<div class='sd-info' style='font-size:13.5px;line-height:1.6'><b>What changed since the last run</b><br>"
                          + "<br>".join(f"• {ui.esc(x)}" for x in lines[:10]) + "</div>")
    ev = data.q("""SELECT date, event, impact FROM event_calendar WHERE impact = 'High' AND date BETWEEN ? AND ? + INTERVAL 4 DAY
                   ORDER BY date""", d, d)
    if not ev.empty:
        ui.html_block("<div class='sd-warn' style='font-size:13.5px'><b>Event risk:</b> " + " · ".join(
            f"{pd.Timestamp(r.date):%d %b} {ui.esc(r.event)}" for r in ev.itertuples()) + " — consider fewer new positions.</div>")
    col = GATE_COLOR.get(g["final_state"], C["grey"])
    with ui.panel("Market gate (V2)", "GATE", key="v2_gate",
                  sub="Mentor rules + V1 regime; the more cautious one wins. Geo-stress can only make it more cautious."):
        a, b, c = st.columns([1.15, 1.2, 1.25])
        with a:
            ui.html_block(f"<div style='display:flex;align-items:center;gap:12px;margin:4px 0 8px 0'>{gate_pill(g['final_state'])}"
                          f"<span class='mut' style='font-size:12.5px'>mentor {g['mentor_state']} · V1 {g['v1_state']}</span></div>")
            ui.tiles([
                ui.tile("Position size", f"×{g['risk_mult']:g}", "of normal risk", col),
                ui.tile("Targets", f"×{g['target_mult']:g}", "of normal exit zone", col),
                ui.tile("New entries / day", f"{int(g['max_new_entries'])}", "maximum", col),
                ui.tile("Minimum grade", f"{g['min_grade']}", "pullback grade", col),
            ], cols=2)
        with b:
            ui.section("Why")
            ui.html_block("<div style='font-size:13px;line-height:1.6'>" + "<br>".join(f"• {ui.esc(r)}" for r in g.get("reasons", []))
                          + "</div>")
            for al in g.get("alerts", []):
                ui.html_block(f"<div class='sd-warn' style='margin-top:6px'>{ui.esc(al)}</div>")
            geo = data.q("SELECT * FROM geo_stress WHERE date = ?", d)
            if not geo.empty and pd.notna(geo["score"].iloc[0]):
                gs, gstate = float(geo["score"].iloc[0]), geo["state"].iloc[0]
                comps = json.loads(geo["components_json"].iloc[0] or "{}")
                ui.section("Geo-stress (context only)")
                ui.html_block(f"<div style='display:flex;align-items:center;gap:10px'><b class='num'>{gs:.0f}</b>"
                              f"{ui.tag(gstate, GEO_COLOR.get(gstate))}<div style='flex:1'>{ui.block_bar(gs / 100, 18, GEO_COLOR.get(gstate))}</div></div>"
                              "<div class='mut' style='font-size:11.5px;margin-top:3px'>" +
                              " · ".join(f"{k} {v:.0f}" for k, v in comps.items()) + "</div>")
        with c:
            nh = data.q("SELECT date, nh_1m_count, nh_1m_sma10 FROM market_gate ORDER BY date DESC LIMIT 60").sort_values("date")
            ui.section(f"Stocks at 1-month highs · {g['nh_trend'].lower()}")
            fig = go.Figure()
            fig.add_bar(x=nh["date"], y=nh["nh_1m_count"], marker=dict(color=C["blue"], line=dict(width=0)), opacity=0.55, name="count")
            fig.add_scatter(x=nh["date"], y=nh["nh_1m_sma10"], mode="lines", line=dict(color=C["amber"], width=2), name="10-day avg")
            st.plotly_chart(charts.base_layout(fig, 170), width="stretch", config={"displayModeBar": False}, key="v2_nh")
            cues = data.q("""SELECT name, arg_max(close, date) close, arg_max(chg_1d_pct, date) chg FROM global_cues
                             WHERE date <= ? + INTERVAL 1 DAY GROUP BY name""", d)
            if not cues.empty:
                order = ["Brent", "USDINR", "US 10Y", "S&P 500", "Nasdaq", "Nikkei", "Hang Seng", "Gold", "Dollar index"]
                cues["o"] = cues["name"].map({n: i for i, n in enumerate(order)}).fillna(99)
                items = []
                for r in cues.sort_values("o").itertuples():
                    unit = " bp" if r.name == "US 10Y" else "%"
                    items.append(f"<span style='white-space:nowrap;margin-right:12px'><span class='mut'>{ui.esc(r.name)}</span> "
                                 f"{ui.updown(r.chg, 0 if r.name == 'US 10Y' else 1, False)}<span class='mut'>{unit}</span></span>")
                ui.html_block("<div style='font-size:12.5px;line-height:1.9'>" + "".join(items) + "</div>")
