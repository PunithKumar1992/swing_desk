"""Chart Gym (V2 D5): bar-by-bar replay of a hidden past chart. Buy, set a stop, sell; the session is scored on the rules."""
from __future__ import annotations

import json
import random
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swingdesk.core import config, db
from ui import charts, components as ui, data
from ui.theme import C

SHOW = 120


def _new_session(focus_only: bool) -> None:
    pool = data.q("""SELECT symbol, date FROM setup_signals WHERE setup_type = 'TIGHT' AND tightness_score >= 60
                     AND date < (SELECT max(date) - INTERVAL 60 DAY FROM setup_signals) USING SAMPLE 400""")
    if pool.empty:
        pool = data.q("SELECT symbol, date FROM indicators WHERE liquid AND date < (SELECT max(date) - INTERVAL 90 DAY FROM indicators) USING SAMPLE 400")
    if pool.empty:
        st.session_state.pop("gym", None)
        return
    r = pool.sample(1, random_state=random.randint(0, 10**6)).iloc[0]
    px = data.q("""SELECT date, o, h, l, c, v FROM prices_adj WHERE symbol = ? AND date BETWEEN ? - INTERVAL 220 DAY AND ? + INTERVAL 90 DAY
                   ORDER BY date""", r["symbol"], r["date"], r["date"])
    start = int(np.searchsorted(px["date"].to_numpy(), np.datetime64(pd.Timestamp(r["date"]))))
    st.session_state["gym"] = {"symbol": r["symbol"], "px": px.to_dict("list"), "i": start, "start": start, "pos": None, "stop": None,
                               "log": [], "entry_i": None, "exit": None}


def _score(g: dict) -> dict:
    """Rules score: tight entry bar, order-plan entry (above prior high), stop size within limits, ladder followed; plus R."""
    px = pd.DataFrame(g["px"])
    if g["entry_i"] is None:
        return {"rules_score": None, "pnl_r": None, "notes": ["no trade taken (skipping is fine when nothing is tight)"]}
    e = g["entry_i"]
    entry, stop = g["pos"], g["stop"]
    notes, pts = [], 0
    rng = (px["h"] - px["l"]) / px["c"]
    tight = rng.iat[e - 1] * 100 <= config.get_v2("manage.stop_pref_pct", 3.0) and rng.iat[e - 1] <= rng.iat[e - 2] * 0.6
    pts += 30 if tight else 0
    notes.append("entry after a tight bar ✓" if tight else "entry bar before was not tight ✗")
    above = entry >= px["h"].iat[e - 1]
    pts += 25 if above else 0
    notes.append("bought above the prior high (order plan) ✓" if above else "bought below the prior high ✗")
    sp = (entry - stop) / entry * 100 if stop else None
    ok_stop = sp is not None and sp <= config.get_v2("manage.stop_max_pct", 5.0)
    pts += 25 if ok_stop else 0
    notes.append(f"stop {sp:.1f}% within limits ✓" if ok_stop else "no stop or stop too wide ✗")
    ladder = all(a.get("stop_never_lowered", True) for a in g["log"])
    pts += 20 if ladder else 0
    notes.append("stop never lowered ✓" if ladder else "stop was lowered ✗")
    xp = g["exit"] or px["c"].iat[min(g["i"], len(px) - 1)]
    R = (xp - entry) / (entry - stop) if stop and entry > stop else None
    return {"rules_score": pts, "pnl_r": None if R is None else round(R, 2), "notes": notes}


def render() -> None:
    ui.page_header("Review", "Chart Gym", "Practise on hidden past charts: step bar by bar, buy on the rules, manage the stop, get scored.")
    c = st.columns([1, 1, 3])
    focus_only = c[1].toggle("Tight setups only", value=True, key="gym_focus")
    if c[0].button("New chart", type="primary", icon=":material/casino:", key="gym_new") or "gym" not in st.session_state:
        _new_session(focus_only)
    g = st.session_state.get("gym")
    if not g:
        ui.empty("No history available for the gym yet.")
        return
    px = pd.DataFrame(g["px"])
    i = g["i"]
    view = px.iloc[max(0, i - SHOW):i + 1]
    fig = go.Figure(go.Candlestick(x=list(range(len(view))), open=view["o"], high=view["h"], low=view["l"], close=view["c"],
                                   increasing=dict(line=dict(color=C["green"], width=1), fillcolor=C["green"]),
                                   decreasing=dict(line=dict(color=C["red"], width=1), fillcolor=C["red"])))
    for k, col in ((10, C["blue"]), (20, C["amber"])):
        fig.add_scatter(x=list(range(len(view))), y=px["c"].rolling(k).mean().iloc[max(0, i - SHOW):i + 1], mode="lines", line=dict(color=col, width=1))
    if g["pos"]:
        fig.add_hline(y=g["pos"], line=dict(color=C["blue"], dash="dot"))
    if g["stop"]:
        fig.add_hline(y=g["stop"], line=dict(color=C["red"], dash="dash"))
    charts.base_layout(fig, 460)
    fig.update_xaxes(showticklabels=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="gym_chart")
    last = px.iloc[i]
    ui.html_block(f"<div class='num mut' style='font-size:12.5px'>bar {i - g['start'] + 1} · O {last['o']:,.2f} H {last['h']:,.2f} L {last['l']:,.2f} "
                  f"C {last['c']:,.2f} · stock hidden until you finish</div>")
    b = st.columns(5)
    done = g["exit"] is not None or i >= len(px) - 1
    if b[0].button("Next bar ▶", key="gym_next", disabled=done):
        g["i"] = min(i + 1, len(px) - 1)
        if g["pos"] and g["stop"] and px["l"].iat[g["i"]] <= g["stop"]:
            g["exit"] = g["stop"]
            g["log"].append({"bar": g["i"], "action": "stopped"})
        st.rerun()
    if b[1].button("Buy at next open", key="gym_buy", disabled=g["pos"] is not None or done):
        g["i"] = min(i + 1, len(px) - 1)
        g["pos"], g["entry_i"] = float(px["o"].iat[g["i"]]), g["i"]
        g["stop"] = float(px["l"].iat[i])  # default: prior-day low
        g["log"].append({"bar": g["i"], "action": "buy"})
        st.rerun()
    new_stop = b[2].number_input("Stop", 0.0, 1e7, float(g["stop"] or 0), key=f"gym_stop_{i}", label_visibility="collapsed")
    if b[3].button("Set stop", key="gym_set", disabled=g["pos"] is None or done):
        g["log"].append({"bar": i, "action": "stop", "stop_never_lowered": not (g["stop"] and new_stop < g["stop"])})
        g["stop"] = new_stop
        st.rerun()
    if b[4].button("Sell / finish", key="gym_sell"):
        g["exit"] = float(px["c"].iat[i]) if g["pos"] else None
        done = True
    if done:
        s = _score(g)
        ui.html_block(f"<div class='sd-card lit'><b>{ui.esc(g['symbol'])}</b> · rules score <b>{s['rules_score'] if s['rules_score'] is not None else '–'}</b>/100"
                      f" · result {ui.updown(s['pnl_r'], 2, False)}R<br>" + "<br>".join(ui.esc(n) for n in s["notes"]) + "</div>")
        if st.button("Save session", key="gym_save"):
            db.user_exec("INSERT INTO gym_sessions (symbol, start_date, end_date, actions_json, rules_score, pnl_r, updated_at) VALUES (?,?,?,?,?,?,?)",
                         [g["symbol"], str(pd.Timestamp(px['date'].iat[g['start']]).date()), str(pd.Timestamp(px['date'].iat[g['i']]).date()),
                          json.dumps(g["log"]), s["rules_score"], s["pnl_r"], datetime.now().isoformat(timespec="seconds")])
            st.toast("saved")
    hist = data.uq("SELECT updated_at, symbol, rules_score, pnl_r FROM gym_sessions ORDER BY id DESC LIMIT 30")
    if not hist.empty:
        ui.section(f"Your gym history · average rules score {hist['rules_score'].mean():.0f}")
        ui.table(hist)
