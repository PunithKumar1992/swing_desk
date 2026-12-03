"""Stock page, V2 dossier: quality, tightness checks, swing profile, setup sequence, analogs, explainable score."""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swingdesk.core import db
from swingdesk.engines.v2 import setups as SE, unified as UN
from ui import charts, components as ui, data
from ui.theme import C
from ui.v2 import grade_tag, n_text

CHECK_LABEL = {"final_contraction_under_stop": "Last bar's range under the 3% stop", "shrinking_vs_prior_bar": "Range ≤ 40% of the bar before",
               "volume_dry_up": "Volume dry-up (≤ 0.8× avg and below yesterday)", "higher_lows": "Higher lows on the right side",
               "contracting_sequence": "Last 3 ranges shrinking or inside bar", "upper_base_above_sma20": "Upper part of the base, above SMA20",
               "circuit_locked_bar": "Circuit-locked bar (not a real tight day)"}


@st.cache_data(ttl=3600, show_spinner=False)
def _sequence(sym: str, _stamp: float) -> pd.DataFrame:
    """Stored nightly by the SE5 step; computed on the spot for stocks outside the liquid list."""
    with db.market(read_only=True) as con:
        s = con.execute("SELECT symbol, seq_no, setup_type, start_date, end_date, outcome FROM setup_sequence WHERE symbol = ? "
                        "ORDER BY seq_no", [sym]).df()
        s = s if not s.empty else SE.sequence(con, sym)
    for col in ("start_date", "end_date"):
        if col in s:
            s[col] = pd.to_datetime(s[col]).dt.date
    return s


def dossier(sym: str) -> None:
    d = data.q("SELECT max(date) d FROM stock_quality WHERE symbol = ?", sym)["d"].iloc[0]
    if pd.isna(d):
        return
    q = data.q("SELECT * FROM stock_quality WHERE symbol = ? AND date = ?", sym, d).iloc[0]
    cs = data.q("SELECT * FROM contraction_stats WHERE symbol = ? AND date = ?", sym, d)
    sp = data.q("SELECT * FROM swing_profile WHERE symbol = ?", sym)
    sig = data.q("SELECT * FROM setup_signals WHERE symbol = ? AND date = ? ORDER BY tightness_score DESC", sym, d)
    ts = data.q("SELECT * FROM trade_scores WHERE date = ? ORDER BY rank", d)
    fl = data.uq("SELECT status, first_seen, theme FROM focus_list WHERE symbol = ?", sym)
    with ui.panel("V2 dossier · mentor checklist view", "", key="v2_dossier",
                  sub=f"Data of {pd.Timestamp(d):%d %b %Y}" + (f" · focus list: {fl['status'].iloc[0]} since {fl['first_seen'].iloc[0]}" if not fl.empty else " · not on the focus list")):
        a, b, c = st.columns([1.1, 1.2, 1.1])
        with a:
            ui.section("Quality")
            ui.html_block(f"<div style='display:flex;gap:8px;align-items:center;margin-bottom:6px'>{grade_tag(q['pullback_grade'])}"
                          f"{ui.tag(q['speed_tag'], {'Fast': C['green'], 'Slow': C['grey']}.get(q['speed_tag'], C['amber']))}"
                          f"{ui.tag(q['trap_flags'], C['red']) if q['trap_flags'] else ''}</div>")
            ui.kv([("Quality score", f"<b>{q['quality_score']:.0f}</b>/100"), ("Fast-mover score", f"{q['fast_score']:.0f}/100"),
                   ("Purple dots 60 / 90d", f"{int(q['dots_60'])} / {int(q['dots_90'])}"), ("Up from 84-day low", ui.fmt(q["up_from_low_pct"], 1, pct=True)),
                   ("Pullback from swing high", ui.fmt(q["pullback_depth_pct"], 1, pct=True)), ("Red dots since high", f"{int(q['red_dots'])}"),
                   ("Up/down volume", ui.fmt(q["updown_vol_ratio"], 2)), ("50% retracement held", "yes" if q["retr50_held"] else "no"),
                   ("SMA10 / SMA20 rising", f"{'yes' if q['sma10_up'] else 'no'} / {'yes' if q['sma20_up'] else 'no'}"),
                   ("Higher highs", "yes" if q["hh_flag"] else "no"), ("Trend slope (annual)", ui.fmt(q["trend_slope_ann"], 0, pct=True)),
                   ("Trend R²", ui.fmt(q["trend_r2"], 2)), ("Efficiency ratio", ui.fmt(q["eff_ratio"], 2)),
                   ("Hurst (experimental)", ui.fmt(q["hurst"], 2))], cols=2)
        with b:
            ui.section("Tightness (SE1) and setup")
            if sig.empty:
                ui.html_block("<div class='mut'>Not evaluated today (setups run on focus-list stocks).</div>")
            else:
                s0 = sig.iloc[0]
                checks = json.loads(s0["checks_json"] or "{}")
                ui.html_block(f"<div style='margin-bottom:6px'><b class='num' style='font-size:20px'>{s0['tightness_score']:.0f}</b>/100 · "
                              f"{ui.tag(s0['setup_type'], C['blue'])}{ui.tag('VALID', C['green']) if s0['valid'] else ui.tag('NOT VALID', C['grey'])}"
                              f"{ui.tag(s0['late_flag'], C['orange']) if isinstance(s0['late_flag'], str) else ''}"
                              f"{'' if s0['rest_ok'] else ui.tag(f'NEEDS REST ({int(s0.rest_missing)} more sessions)', C['orange'])}</div>")
                ui.html_block("<div style='font-size:13px;line-height:1.7'>" + "".join(
                    f"<div>{'✅' if v['pass'] else '⬜'} {ui.esc(CHECK_LABEL.get(k, k))} <span class='mut'>({v['points']} pts)</span></div>"
                    for k, v in checks.items()) + "</div>")
                ui.html_block(f"<div class='mut num' style='font-size:12.5px;margin-top:6px'>trigger ₹{s0['trigger']:,.2f} · stop ₹{s0['proxy_stop']:,.2f} "
                              f"({s0['stop_pct']:.2f}%)</div>")
            if not cs.empty:
                x = cs.iloc[0]
                ui.html_block(f"<div class='mut' style='font-size:12px;margin-top:6px'>ATR5/ATR20 {ui.fmt(x['atr5_atr20'], 2)} · range pctile "
                              f"{ui.fmt(x['range_pctile_120'], 0)} · BB-width pctile {ui.fmt(x['bbw_pctile_126'], 0)} · higher lows {int(x['hl_count'])}</div>")
        with c:
            ui.section("Swing profile (Q4)")
            if sp.empty:
                ui.html_block("<div class='mut'>–</div>")
            else:
                p = sp.iloc[0]
                ui.kv([("Typical up-move", f"{ui.fmt(p['med_gain_pct'], 0, pct=True)} (80th pct {ui.fmt(p['p80_gain_pct'], 0, pct=True)})"),
                       ("Typical length", f"{ui.fmt(p['med_days'], 0)} sessions"), ("Typical pullback", ui.fmt(p["med_pullback_pct"], 0, pct=True)),
                       ("Exit zone", f"{ui.fmt(p['exit_lo_pct'], 0)}–{ui.fmt(p['exit_hi_pct'], 0)}%"),
                       ("Source", f"{p['source']} ({int(p['n_swings'])} swings)")], cols=1)
            row = ts[ts["symbol"] == sym]
            if not row.empty:
                ui.section("Unified score (explained)")
                r = row.iloc[0]
                comp = json.loads(r["components_json"])
                keys = ["quality", "tightness", "fast", "list_theme", "factor", "liquidity_flow"]
                fig = go.Figure(go.Bar(x=[comp.get(k, 0) for k in keys], y=[k.replace("_", " ") for k in keys], orientation="h",
                                       marker=dict(color=C["amber"])))
                st.plotly_chart(charts.base_layout(fig, 170), width="stretch", config={"displayModeBar": False}, key="v2_explain")
                nxt = ts[ts["rank"] == (r["rank"] + 1)] if pd.notna(r["rank"]) else pd.DataFrame()
                why = UN.explain(r["components_json"], nxt["components_json"].iloc[0] if not nxt.empty else None)
                ui.html_block(f"<div style='font-size:12.5px'>score <b>{ui.fmt(r['score'], 0)}</b> · rank {ui.fmt(r['rank'], 0)} · evidence ×{comp.get('evidence_mult', 1)} "
                              f"({n_text(comp.get('evidence_n', 0), 'n')}) · market ×{comp.get('state_mult', 1)}<br>" +
                              "<br>".join(f"• {ui.esc(w)}" for w in why) + "</div>")
        s1, s2 = st.columns([1.3, 1])
        with s1:
            seq = _sequence(sym, data.stamp())
            ui.section("Setup sequence in this trend (SE5)")
            if seq.empty:
                ui.html_block("<div class='mut'>–</div>")
            else:
                br = seq[seq["setup_type"] == "BREAKOUT"]
                ui.html_block(f"<div class='mut' style='font-size:12.5px'>Setup number <b style='color:var(--text)'>{len(br)}</b> in the last 250 sessions "
                              "— many setups in one trend means the move is maturing.</div>")
                ui.table(seq.tail(10), fmts={"outcome": lambda v, r: ui.updown(v, 1)}, numeric={"outcome"})
        with s2:
            an = data.q("SELECT * FROM analogs WHERE symbol = ? AND date = (SELECT max(date) FROM analogs) ORDER BY rank", sym)
            ui.section("Historical analogs (Y3)")
            if an.empty:
                ui.html_block("<div class='mut'>Analogs appear for tonight's tickets once 200+ historical setups exist.</div>")
            else:
                ui.html_block(f"<div style='font-size:12.5px'>Median outcome of the 10 most similar past setups: "
                              f"<b>{an['outcome_r'].median():+.2f}R</b> (spread {an['outcome_r'].quantile(.25):+.2f} to {an['outcome_r'].quantile(.75):+.2f})</div>")
                ui.table(an[["analog_symbol", "analog_date", "distance", "outcome_r"]], fmts={"outcome_r": lambda v, r: ui.updown(v, 2, False)})
