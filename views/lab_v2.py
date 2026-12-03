"""Lab, V2 tabs: MAE/MFE, edge stats, walk-forward, Monte Carlo, factor baseline, journal v2, weekly review, broker import."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swingdesk.core import config, db
from swingdesk.engines.v2 import discipline as DS, quant as QT
from ui import charts, components as ui, data
from ui.theme import C
from ui.v2 import n_text

SETUP_IDS = {"S17 Tight setup": "S17", "S18 Reclaim / retest": "S18", "S19 Weak-market reversal": "S19", "S7 Breakout (V1)": "S7",
             "S5 VCP (V1)": "S5"}


@st.cache_data(ttl=3600, show_spinner="Simulating the order plan over history…")
def _trades(sid: str, exit_mode: str, _stamp: float) -> pd.DataFrame:
    with db.market(read_only=True) as con:
        return QT.setup_trades(con, sid, exit_mode)


def _badge() -> None:
    ui.html_block(f"<div class='sd-warn'>Survivorship bias: delisted stocks are missing; every backtest trade already has "
                  f"{config.get_v2('backtest.survivorship_haircut_r', 0.05)}R subtracted. History before the focus list existed uses the "
                  "point-in-time stand-in (fast score ≥ 60, grade ≥ C).</div>")


def tab_mae() -> None:
    c = st.columns([1.5, 1, 3])
    sid = SETUP_IDS[c[0].selectbox("Setup", list(SETUP_IDS), key="mae_sid")]
    mode = c[1].selectbox("Exit", ["ladder", "v1"], key="mae_mode")
    T = _trades(sid, mode, data.stamp())
    _badge()
    if T.empty:
        ui.empty("No history for this setup yet (run the replay from Data & Settings).")
        return
    saved = data.uq("SELECT count(*) n, max(updated_at) last FROM mae_mfe WHERE setup IN (SELECT DISTINCT setup FROM mae_mfe) "
                    "AND run_id IN (SELECT run_id FROM backtest_runs WHERE screen_id = ?)", sid)
    if not saved.empty and saved["n"].iloc[0]:
        st.caption(f"Saved MAE/MFE rows for {sid}: {int(saved['n'].iloc[0]):,} · last validation run "
                   f"{str(saved['last'].iloc[0])[:16].replace('T', ' ')}")
    a = QT.mae_mfe_analysis(T)
    st.markdown(n_text(len(T), f"<b>{len(T)}</b> trades"), unsafe_allow_html=True)
    cc = st.columns(2)
    with cc[0]:
        cv = a["curve"]
        fig = go.Figure()
        fig.add_scatter(x=cv["stop_pct"], y=cv["winners_kept_pct"], name="winners kept %", line=dict(color=C["green"]))
        fig.add_scatter(x=cv["stop_pct"], y=cv["expectancy_pct"], name="expectancy % / trade", yaxis="y2", line=dict(color=C["amber"]))
        fig.update_layout(yaxis2=dict(overlaying="y", side="left", showgrid=False))
        st.plotly_chart(charts.base_layout(fig, 300, legend=True), width="stretch", config={"displayModeBar": False})
        st.markdown(f"Recommended stop (smallest that keeps ≥ {QT.Q('winner_keep', 0.8) * 100:.0f}% of winners): "
                    f"**{a['recommended_stop_pct'] or '–'}%** · mentor: 3% preferred, 5% max")
    with cc[1]:
        z = pd.DataFrame([{"bucket": k, **v} for k, v in a["exit_zones"].items()])
        ui.section("Exit zone: MFE percentiles of winners (%)")
        ui.table(z)
        st.caption("Compare with the swing profile and the mentor's 40–50% zone.")


def tab_edge() -> None:
    e = data.q("SELECT * FROM edge_stats ORDER BY setup, market_state")
    if e.empty:
        ui.empty("Edge stats are computed nightly once the replay has produced setup history.")
        return
    e["result"] = [n_text(n, f"{x:+.2f}R [{lo:+.2f}, {hi:+.2f}]") for n, x, lo, hi in zip(e["n"], e["expectancy_r"], e["ci_lo"], e["ci_hi"])]
    e["sizing"] = [("paper-trade only (no edge)" if m == 0 else f"×{m:g}") for m in e["edge_mult"]]
    ui.table(e[["setup", "market_state", "n", "win_rate", "avg_win_r", "avg_loss_r", "result", "shrunk_expectancy", "kelly_cap", "sizing"]],
             fmts={"result": lambda v, r: v})
    st.caption("Expectancy with a 90% bootstrap interval. Shrunk toward 0 with k = 30. Sizing changes only after n ≥ 30; "
               "it rises above ×1 only with n ≥ 100 and a positive lower bound, never above ×1.25.")


def tab_wf() -> None:
    st.caption("Picks min tightness × max stop % on each 12-month window and tests it on the next 3 months.")
    if st.button("Run walk-forward", type="primary", key="wf_go"):
        with st.spinner("Running…"), db.market(read_only=True) as con:
            st.session_state["wf"] = QT.walk_forward(con)
    r = st.session_state.get("wf")
    if not r:
        W = data.uq("SELECT * FROM wf_results WHERE run_id = (SELECT run_id FROM wf_results ORDER BY updated_at DESC LIMIT 1) "
                    "ORDER BY window_id")
        if W.empty:
            ui.empty("No walk-forward saved yet. Press Run walk-forward, or V2 VALIDATION RUN on Data & Settings.")
            return
        share = round(float((W["exp_test"].fillna(-1) > 0).mean() * 100), 1)
        col = C["green"] if share >= 60 else C["orange"]
        ui.html_block(f"<div class='sd-card' style='border-color:{col}'>Last saved run <b>{ui.esc(W['run_id'].iloc[0])}</b> "
                      f"({ui.esc(str(W['updated_at'].iloc[0])[:16].replace('T', ' '))}) · {share}% of test windows positive · "
                      f"{len(W)} windows · {int(W['n_test'].sum())} test trades</div>")
        ui.table(W[["window_id", "train_start", "train_end", "test_start", "test_end", "params_json", "n_train", "n_test", "exp_train",
                    "exp_test"]])
        st.caption("Press Run walk-forward for the plateau verdict and heat map; each run is saved.")
        return
    if r["verdict"] == "INSUFFICIENT":
        ui.empty(f"Only {r['n_signals']} usable signals. Run a longer replay.", "Insufficient evidence")
        return
    col = C["green"] if r["verdict"] == "ROBUST" else C["orange"]
    ui.html_block(f"<div class='sd-card' style='border-color:{col}'>Verdict {ui.tag(r['verdict'], col)} "
                  f"{r['share_positive']}% of test windows positive · median plateau {r['median_plateau']:.2f} · n = {r['n_signals']} signals</div>")
    ui.table(r["windows"])
    hm = r["heatmap"]
    fig = go.Figure(go.Heatmap(z=hm.to_numpy(), x=[f"stop ≤ {c}%" for c in hm.columns], y=[f"tight ≥ {i}" for i in hm.index],
                               colorscale=[[0, C["red"]], [0.5, "#1C2536"], [1, C["green"]]], zmid=0))
    st.plotly_chart(charts.base_layout(fig, 300), width="stretch", config={"displayModeBar": False})


def _mc_history() -> None:
    hist = data.uq("SELECT run_id, source, n_trades, streak_rule, final_p05, final_p50, final_p95, dd_p50, dd_p95, ruin_prob, "
                   "longest_loss_streak_p95, updated_at FROM mc_results ORDER BY updated_at DESC LIMIT 30")
    if not hist.empty:
        ui.section(f"Saved runs ({len(hist)} latest)")
        hist["streak_rule"] = hist["streak_rule"].map({1: "halve after 4 losses", 0: "none"})
        hist["updated_at"] = hist["updated_at"].str[:16].str.replace("T", " ")
        ui.table(hist)


def tab_mc() -> None:
    c = st.columns([1.5, 1, 1, 1])
    src = c[0].selectbox("Source", ["My journal"] + list(SETUP_IDS), key="mc_src")
    trades = c[1].number_input("Trades per path", 20, 500, int(QT.Q("mc_trades", 100)), key="mc_n")
    block = c[2].number_input("Block size", 1, 10, int(QT.Q("mc_block", 1)), key="mc_b")
    risk = c[3].number_input("Risk per trade %", 0.25, 3.0, float(config.get("risk.base_risk_pct")), 0.25, key="mc_r")
    if src == "My journal":
        r = data.uq("SELECT r_multiple FROM trades WHERE r_multiple IS NOT NULL")["r_multiple"].to_numpy(float)
    else:
        T = _trades(SETUP_IDS[src], "ladder", data.stamp())
        r = T["r_multiple"].to_numpy(float) if not T.empty else np.array([])
    if len(r) < 10:
        ui.empty(f"Need at least 10 R-multiples (have {len(r)}). Pick a setup as the source.", "Insufficient evidence")
        _mc_history()
        return
    a = QT.monte_carlo(r, risk, trades=int(trades), block=int(block), streak_rule=False)
    b = QT.monte_carlo(r, risk, trades=int(trades), block=int(block), streak_rule=True)
    tbl = pd.DataFrame([{k: v for k, v in x.items() if k != "sample_paths"} for x in (a, b)])
    tbl.insert(0, "rule", ["no streak rule", "halve after 4 losses"])
    ui.table(tbl[["rule", "n", "final_p05", "final_p50", "final_p95", "dd_p50", "dd_p95", "prob_dd_over_20", "ruin_prob", "longest_loss_streak_p95"]])
    fig = go.Figure()
    for row in a["sample_paths"][:40]:
        fig.add_scatter(y=row, mode="lines", line=dict(color="rgba(79,140,255,0.25)", width=1), showlegend=False)
    st.plotly_chart(charts.base_layout(fig, 280), width="stretch", config={"displayModeBar": False})
    if st.button("Save result", key="mc_save"):
        QT.save_mc(src, a)
        QT.save_mc(src, b)
        st.toast("Saved (with and without the streak rule)")
    _mc_history()


def tab_factor() -> None:
    st.caption("Forward 20-session return: mentor setups vs top-decile factor stocks vs both vs everything. Sampled every 10 sessions.")
    if st.button("Run baseline", type="primary", key="fb_go"):
        with st.spinner("Computing factors on past dates…"), db.market(read_only=True) as con:
            st.session_state["fb"] = QT.factor_baseline(con)
    fb = st.session_state.get("fb")
    if fb is not None and not fb.empty:
        ui.table(fb)
        m = fb.set_index("group")
        if m.loc["mentor setups", "n"] >= 30 and m.loc["top-decile factor", "n"] >= 30:
            better = m.loc["mentor setups", "avg_fwd_20d_pct"] > m.loc["top-decile factor", "avg_fwd_20d_pct"]
            ui.html_block(f"<div class='{'sd-info' if better else 'sd-warn'}'>The mentor list "
                          f"{'beats' if better else 'does NOT beat'} the simple factor baseline on this history.</div>")


def tab_journal() -> None:
    tr = data.uq("SELECT * FROM trades ORDER BY entry_date DESC")
    open_ = tr[tr["exit_date"].isna() | (tr["exit_date"] == "")] if not tr.empty else tr
    with ui.panel("Close a trade (journal v2)", "", key="j2_close", sub="Mistake tags and rule breaks feed the process score"):
        if open_.empty:
            ui.empty("No open trades.")
        else:
            c = st.columns([1.3, 1, 1, 1, 1.4])
            tid = c[0].selectbox("Trade", open_["id"].tolist(), format_func=lambda i: f"#{i} {open_.loc[open_['id'] == i, 'symbol'].iloc[0]}", key="j2_id")
            xp = c[1].number_input("Exit price", 0.0, 1e7, 0.0, key="j2_x")
            xd = c[2].date_input("Exit date", date.today(), key="j2_d")
            fees = c[3].number_input("Fees ₹", 0.0, 1e7, 0.0, key="j2_f")
            reason = c[4].selectbox("Exit reason", ["stop", "breakeven stop", "trail SMA20", "trail SMA10", "target / sell into strength",
                                                    "time stop", "discretionary"], key="j2_r")
            mistakes = st.multiselect("Mistake tags", DS.MISTAKES, key="j2_m")
            rb = st.number_input("Rule breaks after entry (stop moved down, ladder ignored, oversized)", 0, 10, 0, key="j2_rb")
            shot = st.file_uploader("Exit screenshot", type=["png", "jpg", "jpeg"], key="j2_shot")
            if st.button("Close trade", type="primary", disabled=not xp, key="j2_go"):
                path = None
                if shot is not None:
                    folder = config.ROOT / "data" / "journal_shots"
                    folder.mkdir(parents=True, exist_ok=True)
                    path = str(folder / f"{tid}_exit_{Path(shot.name).name}")
                    Path(path).write_bytes(shot.getvalue())
                DS.close_trade(int(tid), xp, xd.isoformat(), fees, reason, mistakes, int(rb), path)
                st.rerun()
    closed = tr[tr["exit_date"].notna() & (tr["exit_date"] != "")] if not tr.empty else tr
    with ui.panel("Process vs outcome", "", key="j2_grid", sub="Good process + bad outcome = unlucky, keep doing it. Bad process + good outcome = lucky, fix it."):
        if closed.empty or closed["process_score"].isna().all():
            ui.empty("Closed trades with a checklist appear here.")
        else:
            g = closed.dropna(subset=["outcome_class"]).groupby("outcome_class")["r_multiple"].agg(["count", "sum"]).round(2)
            cells = {k: (int(g.loc[k, "count"]), float(g.loc[k, "sum"])) if k in g.index else (0, 0.0)
                     for k in ("GOOD_GOOD", "GOOD_BAD", "BAD_GOOD", "BAD_BAD")}
            lab = {"GOOD_GOOD": ("Good process · good outcome", "repeat", C["green"]), "GOOD_BAD": ("Good process · bad outcome", "unlucky, keep doing", C["blue"]),
                   "BAD_GOOD": ("Bad process · good outcome", "lucky, fix it", C["orange"]), "BAD_BAD": ("Bad process · bad outcome", "deserved", C["red"])}
            ui.tiles([ui.tile(lab[k][0], f"{v[0]} trades", f"{v[1]:+.2f}R total · {lab[k][1]}", lab[k][2]) for k, v in cells.items()], cols=2)
        if not closed.empty:
            ui.table(closed[["id", "symbol", "setup_type", "market_state_at_entry", "grade_at_entry", "process_score", "r_multiple", "outcome_class",
                             "mistakes", "exit_reason"]].head(50))
    with ui.panel("Profitability leaks (where your R is going)", "", key="j2_leaks",
                  sub="Spots setups, market regimes, and rule-break habits that are costing you money."):
        if closed.empty or closed["r_multiple"].isna().all():
            ui.empty("Close a few trades with R-multiples to see leak diagnostics.")
        else:
            cl = closed.dropna(subset=["r_multiple"]).copy()
            c1, c2 = st.columns(2)
            with c1:
                ui.section("By setup")
                by_s = (cl.assign(setup_type=cl["setup_type"].fillna("Unknown"))
                        .groupby("setup_type", as_index=False)
                        .agg(trades=("r_multiple", "count"),
                             win_rate=("r_multiple", lambda s: round(float((s > 0).mean() * 100), 1)),
                             avg_r=("r_multiple", "mean"),
                             total_r=("r_multiple", "sum"))
                        .sort_values("total_r"))
                ui.table(by_s.round(2), fmts={"avg_r": lambda v, r: ui.updown(v, 2, False), "total_r": lambda v, r: ui.updown(v, 2, False)})
            with c2:
                ui.section("By market state at entry")
                by_m = (cl.assign(market_state=cl["market_state_at_entry"].fillna("Unknown"))
                        .groupby("market_state", as_index=False)
                        .agg(trades=("r_multiple", "count"),
                             win_rate=("r_multiple", lambda s: round(float((s > 0).mean() * 100), 1)),
                             avg_r=("r_multiple", "mean"),
                             total_r=("r_multiple", "sum"))
                        .sort_values("total_r"))
                ui.table(by_m.round(2), fmts={"avg_r": lambda v, r: ui.updown(v, 2, False), "total_r": lambda v, r: ui.updown(v, 2, False)})
            clean = cl[(cl["mistakes"].fillna("") == "") & (cl["process_score"].fillna(100) >= 70)]
            leaky = cl[~cl.index.isin(clean.index)]
            ui.tiles([
                ui.tile("Clean-process trades", f"{len(clean)}", f"total {clean['r_multiple'].sum():+.2f}R", C["green"]),
                ui.tile("Mistake / low-process trades", f"{len(leaky)}", f"total {leaky['r_multiple'].sum():+.2f}R",
                        C["red"] if leaky["r_multiple"].sum() < 0 else C["amber"]),
            ], cols=2)
    with ui.panel("Entry screenshots", "", key="j2_shots"):
        if not tr.empty:
            tid2 = st.selectbox("Trade", tr["id"].tolist(), format_func=lambda i: f"#{i} {tr.loc[tr['id'] == i, 'symbol'].iloc[0]}", key="j2_sid")
            up = st.file_uploader("Entry screenshot", type=["png", "jpg", "jpeg"], key="j2_eshot")
            if up is not None and st.button("Save screenshot", key="j2_save"):
                folder = config.ROOT / "data" / "journal_shots"
                folder.mkdir(parents=True, exist_ok=True)
                p = folder / f"{tid2}_entry_{Path(up.name).name}"
                p.write_bytes(up.getvalue())
                db.user_exec("UPDATE trades SET screenshot_path=? WHERE id=?", [str(p), int(tid2)])
                st.toast("saved")
            row = tr[tr["id"] == tid2].iloc[0]
            for k in ("screenshot_path", "exit_screenshot_path"):
                if isinstance(row.get(k), str) and Path(row[k]).exists():
                    st.image(row[k], caption=k.replace("_", " "), width=480)


def tab_review() -> None:
    days = st.select_slider("Period", [7, 14, 30, 90], value=7, key="rv_days")
    rv = DS.weekly_review(days)
    if not rv.get("closed"):
        ui.empty(f"No trades closed in the last {days} days.")
        return
    ui.tiles([ui.tile("Closed", f"{rv['closed']}", f"since {rv['since']}"), ui.tile("Win rate", f"{rv['win_rate']}%"),
              ui.tile("Avg R", f"{rv['avg_r']:+.2f}"), ui.tile("Process avg", f"{rv['process_avg'] or '–'}", f"{rv['rule_breaks']} rule breaks")], cols=4)
    for k in ("mistakes", "by_setup", "by_state", "grid"):
        ui.section(k.replace("_", " "))
        ui.table(pd.DataFrame(rv.get(k, [])))
    if st.button("Save and send weekly review", key="rv_save"):
        st.toast(DS.save_weekly_review())


def tab_import() -> None:
    st.caption("Upload a Zerodha / Groww / Upstox tradebook CSV. Column names are matched with v2.import.aliases in config.yaml.")
    up = st.file_uploader("Tradebook CSV", type=["csv"], key="imp_file")
    if up is None:
        return
    try:
        raw = pd.read_csv(up)
        fills = DS.map_columns(raw)
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
        return
    C_, O_ = DS.fifo_match(fills)
    ui.section(f"Preview: {len(fills)} fills → {len(C_)} closed trades, {len(O_)} open lots")
    ui.table(C_.head(50))
    ui.table(O_.head(50))
    if st.button("Confirm import", type="primary", key="imp_go"):
        st.success(DS.import_fills(fills))


def render_tabs() -> None:
    tabs = st.tabs(["MAE / MFE", "EDGE STATS", "WALK-FORWARD", "MONTE CARLO", "FACTOR BASELINE", "JOURNAL V2", "WEEKLY REVIEW", "BROKER IMPORT"])
    for t, fn in zip(tabs, (tab_mae, tab_edge, tab_wf, tab_mc, tab_factor, tab_journal, tab_review, tab_import)):
        with t:
            fn()
