"""7) Lab - backtests and the trade journal."""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import streamlit as st

from swingdesk.core import config, db
from swingdesk.engines import backtest, metrics
from swingdesk.engines.screeners import BY_ID, SCREENS
from ui import charts, components as ui, data
from ui.theme import C


def _stats_tiles(s: dict) -> None:
    ui.tiles([
        ui.tile("Trades", f"{s.get('trades', 0)}", f"avg {s.get('avg_bars', '–')} bars"),
        ui.tile("Win rate", ui.fmt(s.get("win_rate"), 1, pct=True), f"avg win {ui.fmt(s.get('avg_win_r'), 2)}R · loss {ui.fmt(s.get('avg_loss_r'), 2)}R",
                C["green"] if (s.get("win_rate") or 0) >= 45 else C["yellow"]),
        ui.tile("Expectancy", f"{ui.fmt(s.get('expectancy_r'), 3)}R", f"total {ui.fmt(s.get('total_r'), 1)}R",
                C["green"] if (s.get("expectancy_r") or 0) > 0 else C["red"]),
        ui.tile("90% expectancy interval", f"{ui.fmt(s.get('expectancy_ci90_cluster_lo'), 2)} to {ui.fmt(s.get('expectancy_ci90_cluster_hi'), 2)}R",
                "bootstrap resamples whole symbols"),
        ui.tile("Profit factor", ui.fmt(s.get("profit_factor"), 2), "gross win / gross loss"),
        ui.tile("Max drawdown", ui.fmt(s.get("max_drawdown_pct"), 1, pct=True),
                f"daily marked · closed trades only {ui.fmt(s.get('max_drawdown_closed_pct'), 1, pct=True)}" if s.get("max_drawdown_closed_pct") is not None
                else "on R-based equity", C["red"]),
        ui.tile("Trade-sequence CAGR", ui.fmt(s.get("cagr_pct"), 1, pct=True), "not an overlapping-position portfolio return", C["yellow"]),
        ui.tile("Longest losing streak", f"{s.get('max_consecutive_losses', '–')}", "consecutive closed trades"),
    ], cols=8)


_CAL_TEXT = {
    "PREDICTIVE": ("green", "Higher scores led to better trades. Ranking by score and using a min-score filter are supported by this run."),
    "NOT PREDICTIVE": ("yellow", "Expectancy does not rise steadily with score. The score is not ranking these trades; "
                                 "a min-score filter mostly removes trades at random."),
    "INVERTED": ("red", "Lower scores did better than higher scores. The score weights work against this screener."),
    "INSUFFICIENT": ("mut", "Too few trades (or too few distinct scores) to judge. Widen the date range or lower the min score."),
}


def _calibration(cal: dict, min_score_used: float = 0) -> None:
    """Score calibration: expectancy by equal-count score band, lowest band first."""
    v = cal.get("verdict", "INSUFFICIENT")
    color, text = _CAL_TEXT[v]
    col = C.get(color, C["amber"]) if color != "mut" else None
    head = f"<b style='color:{col}'>{v}</b>" if col else f"<b>{v}</b>"
    rho = lambda x: "–" if x is None else f"{x:+.2f}"  # noqa: E731
    ui.html_block(f"<div>{head} · {text}</div><div class='mut'>n={cal.get('n', 0)} simulated signals across {cal.get('independent_symbols', 0)} independent symbols (before max-open limit) in {cal.get('bins', 5)} equal-count bands · "
                  f"symbol-mean Spearman score↔R {rho(cal.get('rho_trades'))} (needs ±{ui.fmt(cal.get('rho_crit'), 3)}) · band order↔expectancy {rho(cal.get('rho_bands'))} · "
                  f"top − bottom band {ui.fmt(cal.get('spread_r'), 2, sign=True)}R</div>")
    if min_score_used:
        ui.html_block(f"<div class='mut'>Min score {min_score_used:g} is on, so only part of the score range is tested. "
                      f"Set it to 0 for a full calibration.</div>")
    tab = cal.get("table")
    if tab is None or tab.empty:
        return
    tab = tab.assign(band=tab["band"].map(lambda b: f"B{b}" + (" (low)" if b == 1 else " (high)" if b == tab["band"].max() else "")))
    ui.table(tab, fmts={"expectancy_r": lambda v, r: ui.updown(v, 3, False), "ci_lo": lambda v, r: ui.updown(v, 2, False),
                        "ci_hi": lambda v, r: ui.updown(v, 2, False), "total_r": lambda v, r: ui.updown(v, 1, False)},
             numeric={"score_lo", "score_hi", "trades", "win_rate", "expectancy_r", "ci_lo", "ci_hi", "total_r"})
    ui.html_block("<div class='mut'>ci_lo / ci_hi resample whole symbols, keeping repeat trades from one symbol together. "
                  "Bands whose intervals overlap heavily are not reliably different.</div>")


WF_TEXT = {"ROBUST": ("green", "The best setting kept working on months it had not seen. This is the evidence you want before trusting a setup."),
           "NOT ROBUST": ("red", "What looked best in the past did not hold up in the following months. Do not trade this screener with real money."),
           "INSUFFICIENT": ("grey", "Not enough history or trades for an out-of-sample test yet.")}


def _walk_forward(sid: str) -> None:
    with ui.panel(f"Walk-forward test · {sid} {BY_ID[sid].name}", "LABX WF",
                  sub="Picks the best entry/exit setting on 6 months, then tests it on the next 2 months it has never seen; repeats"):
        c = st.columns([1, 1, 2])
        tm = c[0].selectbox("Train months", [4, 6, 9, 12], index=1, key="wfs_tm")
        sm = c[1].selectbox("Test months", [1, 2, 3], index=1, key="wfs_sm")
        if c[2].button(f"RUN WALK-FORWARD FOR {sid}", key="wfs_go", width="stretch"):
            with st.spinner("Simulating 6 settings over the whole history…"), db.market(read_only=True) as con:
                st.session_state["wfs_res"] = (sid, backtest.walk_forward_screen(con, sid, int(tm), int(sm)))
        got = st.session_state.get("wfs_res")
        if not got or got[0] != sid:
            ui.html_block("<div class='mut'>A backtest over the whole history can be tuned to look good. This test only counts results "
                          "on months the setting was not chosen on.</div>")
            return
        w = got[1]
        col, text = WF_TEXT[w["verdict"]]
        ui.html_block(f"<div><b style='color:{C[col]}'>{w['verdict']}</b> · {text}</div>"
                      f"<div class='mut'>out-of-sample: {w.get('oos_trades', 0)} trades, "
                      f"{'–' if w.get('oos_exp_r') is None else format(w['oos_exp_r'], '+.2f') + 'R'} average · "
                      f"90% symbol-cluster interval {ui.fmt(w.get('oos_ci90_cluster_lo'), 2)} to {ui.fmt(w.get('oos_ci90_cluster_hi'), 2)}R · "
                      f"positive test windows {ui.fmt(w.get('pos_windows'), 0, pct=True)} · stayed out of {w.get('stay_out', 0)} window(s)</div>")
        if not w["windows"].empty:
            ui.table(w["windows"], fmts={"train_exp_r": lambda v, r: ui.updown(v, 2, False), "test_exp_r": lambda v, r: ui.updown(v, 2, False)},
                     numeric={"train_trades", "train_exp_r", "test_trades", "test_exp_r"})
        with st.expander("Each setting over the whole history (in-sample, for reference)"):
            ui.table(w["grid"], fmts={"expectancy_r": lambda v, r: ui.updown(v, 2, False)}, numeric={"trades", "expectancy_r", "win_rate"})


def _backtest() -> None:
    rng = data.q("SELECT min(date) lo, max(date) hi FROM screen_results").iloc[0]
    if pd.isna(rng["lo"]):
        ui.empty("No stored screener history yet.")
        return
    with ui.panel("Backtest", "LABX BT"):
        with st.form("bt_form"):
            c = st.columns(6)
            sid = c[0].selectbox("Screener", [s.id for s in SCREENS], index=6, key="bt_sid", format_func=lambda s: f"{s} {BY_ID[s].name}")
            start = c[1].date_input("From", pd.Timestamp(rng["lo"]).date(), min_value=pd.Timestamp(rng["lo"]).date(), max_value=pd.Timestamp(rng["hi"]).date())
            end = c[2].date_input("To", pd.Timestamp(rng["hi"]).date(), min_value=pd.Timestamp(rng["lo"]).date(), max_value=pd.Timestamp(rng["hi"]).date())
            entry = c[3].selectbox("Entry", ["next_open", "trigger", "order_plan"], format_func=lambda x: {"next_open": "Next day open", "trigger": "Next day trigger above pivot", "order_plan": "V2 order plan (buy-stop + cap)"}[x])
            trail = c[4].selectbox("Trailing exit", ["ema21", "ema10", "none", "ladder"], format_func=lambda x: {"ema21": "Close < EMA21", "ema10": "Close < EMA10", "none": "None", "ladder": "V2 exit ladder"}[x])
            min_score = c[5].number_input("Min score", 0.0, 100.0, 0.0, 5.0)
            c = st.columns(6)
            tstop = c[0].number_input("Time stop (days, 0=off)", 0, 200, 15)
            rt = c[1].number_input("R target (0=off)", 0.0, 20.0, 3.0, 0.5)
            max_open = c[2].number_input("Max open positions", 1, 100, 10)
            slip = c[3].number_input("Slippage x (cap table)", 0.0, 10.0, 1.0, 0.25)
            cost = c[4].number_input("Flat cost % (0 = real charges)", 0.0, 5.0, 0.0, 0.05,
                                     help="0 uses the charge-by-charge model (STT, stamp duty, exchange, SEBI, GST, DP charge) on a "
                                          "position sized from your capital and risk. Enter a % to use a flat round-trip cost instead.")
            gate = c[5].toggle("Regime gate", True)
            go = st.form_submit_button("RUN BACKTEST", type="primary")
        st.caption(f"Execution model: skip next-session entries that gap more than {float(config.get('backtest.max_entry_gap_pct', 1.0)):g}% above the planned level; apply configured cap-bucket slippage and statutory charges. Daily OHLC bars cannot reveal actual bid/ask spreads or the order within a candle.")
        if go:
            p = backtest.BTParams(screen_id=sid, start=start, end=end, entry=entry, trail="ema21" if trail == "ladder" else trail,
                                  exit_mode="ladder" if trail == "ladder" else "v1", time_stop=int(tstop), r_target=float(rt),
                                  max_open=int(max_open), regime_gate=gate, min_score=float(min_score), slippage_mult=float(slip), cost_pct=float(cost) if cost > 0 else None)
            with st.spinner("Simulating…"), db.market(read_only=True) as con:
                st.session_state["bt_params"] = p
                st.session_state.pop("bt_holdout_result", None)
                st.session_state["bt_result"] = backtest.run(con, p)
        res = st.session_state.get("bt_result")
        if not res:
            ui.html_block("<div class='mut'>Pick a screener and run. Signals come from stored screen_results (point-in-time, no look-ahead).</div>")
            return
        ui.html_block(f"<div class='sd-warn'>Coverage limits: delisted symbols and point-in-time universe membership are unavailable, so survivorship bias remains. "
                      f"Signal history covers {res['range'][0]} → {res['range'][1]}. Historical size groups are per-date turnover quantiles "
                      f"(a liquidity proxy, not historical market capitalization); sector mapping uses current classifications.</div>")
        if not res["stats"]:
            ui.empty("No trades for these settings.")
            return
        _stats_tiles(res["stats"])
        s = res["stats"]
        if s.get("benchmark_return_pct") is not None:
            ui.html_block(f"<div class='mut'>Daily marked strategy return {ui.fmt(s.get('portfolio_return_pct'), 2, pct=True)} vs "
                          f"{ui.esc(s.get('benchmark_name'))} {ui.fmt(s.get('benchmark_return_pct'), 2, pct=True)} · "
                          f"difference {ui.fmt(s.get('return_vs_benchmark_pp'), 2, sign=True)} percentage points · "
                          f"daily Sharpe {ui.fmt(s.get('daily_sharpe'), 2)} vs benchmark {ui.fmt(s.get('benchmark_daily_sharpe'), 2)} · "
                          f"Sortino {ui.fmt(s.get('daily_sortino'), 2)}. Ratios use zero risk-free rate and are historical estimates, not forecasts.</div>")
        if st.button("RUN LATEST 20% CHRONOLOGICAL HOLDOUT", key="bt_holdout", icon=":material/verified:",
                     help="Evaluates your current fixed backtest settings on the latest fifth of stored signal dates."):
            hp = st.session_state.get("bt_params")
            if hp is not None:
                with st.spinner("Testing the latest untouched-by-this-run date slice…"), db.market(read_only=True) as con:
                    st.session_state["bt_holdout_result"] = backtest.holdout_test(con, hp)
        holdout = st.session_state.get("bt_holdout_result")
        if holdout:
            hstats = holdout.get("stats", {})
            stt = holdout.get("status", "INSUFFICIENT")
            color = C["green"] if stt == "ROBUST" else C["red"] if stt == "NOT ROBUST" else C["grey"]
            ui.html_block(f"<div class='sd-card' style='border-color:{color}66'><b style='color:{color}'>Holdout: {stt}</b> · "
                          f"{holdout.get('start', '–')} → {holdout.get('end', '–')} · {hstats.get('trades', 0)} trades · "
                          f"expectancy {ui.fmt(hstats.get('expectancy_r'), 3)}R · 90% symbol-cluster CI "
                          f"{ui.fmt(hstats.get('expectancy_ci90_cluster_lo'), 2)} to {ui.fmt(hstats.get('expectancy_ci90_cluster_hi'), 2)}R. "
                          "This is a chronological holdout slice, not an immutable study registration; repeated tuning against it can overfit it.</div>")
        c1, c2 = st.columns([1.6, 1])
        with c1:
            eq = res["equity"]
            st.plotly_chart(charts.line_chart(eq, "date", {"equity": C["amber"]}, height=280, legend=False, ytitle="EQUITY (x start)"),
                            width="stretch", config=charts.CONFIG)
        with c2:
            st.plotly_chart(charts.histogram(res["trades"]["r_multiple"], 280), width="stretch", config=charts.CONFIG)
        tabs = st.tabs(["By score band", "By regime", "By sector", "By cap bucket", "By exit reason", "Trades"])
        with tabs[0]:
            _calibration(res.get("calibration") or {}, min_score_used=res["params"].get("min_score", 0))
        for t, k in zip(tabs[1:5], ["regime", "sector", "cap_bucket", "exit_reason"]):
            with t:
                ui.table(res["breakdowns"][k], fmts={"expectancy_r": lambda v, r: ui.updown(v, 2, False), "total_r": lambda v, r: ui.updown(v, 1, False)},
                         numeric={"trades", "win_rate", "expectancy_r", "total_r"})
        with tabs[5]:
            T = res["trades"]
            st.dataframe(T[["symbol", "signal_date", "entry_date", "exit_date", "entry", "stop", "exit", "r_multiple", "pnl_pct", "exit_reason",
                            "bars", "regime", "sector", "cap_bucket", "score"]], hide_index=True, width="stretch", height=360,
                         column_config={"r_multiple": st.column_config.NumberColumn("R", format="%+.2f"),
                                        "pnl_pct": st.column_config.NumberColumn("P&L %", format="%+.2f")})
            st.download_button("EXPORT TRADES CSV", T.to_csv(index=False), "backtest_trades.csv", "text/csv", key="bt_exp")
        if st.button("SAVE THIS RUN", key="bt_save"):
            st.toast(f"saved {backtest.save(res)}")
    runs = data.uq("SELECT run_id, screen_id, started, stats_json FROM backtest_runs ORDER BY started DESC LIMIT 20")
    if not runs.empty:
        with ui.panel("Saved runs", "LABX RUNS"):
            s = pd.json_normalize(runs["stats_json"].map(json.loads))
            ui.table(pd.concat([runs[["run_id", "screen_id", "started"]], s[["trades", "win_rate", "expectancy_r", "profit_factor", "max_drawdown_pct"]]], axis=1))


def _journal() -> None:
    tr = data.uq("SELECT * FROM trades ORDER BY entry_date DESC")
    with ui.panel("Trade journal", "LABX JRNL"):
        with st.expander("Add or edit a trade", expanded=tr.empty):
            ids = ["(new)"] + tr["id"].tolist()
            pick = st.selectbox("Trade", ids, format_func=lambda i: "New trade" if i == "(new)" else
                                f"#{i} {tr.loc[tr['id'] == i, 'symbol'].iloc[0]} {tr.loc[tr['id'] == i, 'entry_date'].iloc[0]}", key="jr_pick")
            row = tr[tr["id"] == pick].iloc[0] if pick != "(new)" else None
            g = (lambda k, d=None: (row[k] if row is not None and pd.notna(row[k]) and row[k] != "" else d))
            with st.form(f"jr_form_{pick}"):
                c = st.columns(6)
                syms = data.symbols()["symbol"].tolist()
                sym = c[0].selectbox("Symbol", syms, index=syms.index(g("symbol")) if g("symbol") in syms else 0)
                side = c[1].selectbox("Side", ["long", "short"], index=0 if g("side", "long") == "long" else 1)
                setup = c[2].selectbox("Setup", [s.id for s in SCREENS] + ["other"],
                                       index=([s.id for s in SCREENS] + ["other"]).index(g("setup", "S5")) if g("setup", "S5") in [s.id for s in SCREENS] + ["other"] else 0)
                ed = c[3].date_input("Entry date", pd.Timestamp(g("entry_date", datetime.now().date().isoformat())).date())
                e = c[4].number_input("Entry", 0.0, 1e7, float(g("entry", 0.0)))
                stp = c[5].number_input("Stop", 0.0, 1e7, float(g("stop", 0.0)))
                c = st.columns(6)
                qty = c[0].number_input("Qty", 0.0, 1e9, float(g("qty", 0.0)))
                closed = c[1].checkbox("Closed", value=g("exit_date") is not None)
                xd = c[2].date_input("Exit date", pd.Timestamp(g("exit_date", datetime.now().date().isoformat())).date())
                xp = c[3].number_input("Exit", 0.0, 1e7, float(g("exit", 0.0)))
                fees = c[4].number_input("Fees ₹", 0.0, 1e7, float(g("fees", 0.0)))
                reg = c[5].selectbox("Regime at entry", ["GREEN", "YELLOW", "ORANGE", "RED"],
                                     index=["GREEN", "YELLOW", "ORANGE", "RED"].index(g("regime_at_entry", "GREEN")) if g("regime_at_entry", "GREEN") in ["GREEN", "YELLOW", "ORANGE", "RED"] else 0)
                notes = st.text_input("Notes", g("notes", ""))
                shot = st.text_input("Screenshot path", g("screenshot", ""))
                ok = st.form_submit_button("SAVE TRADE", type="primary")
            if ok:
                sgn = 1 if side == "long" else -1
                risk_ps = (e - stp) * sgn
                r = ((xp - e) * sgn - fees / max(qty, 1)) / risk_ps if closed and risk_ps > 0 else None
                u = data.q("SELECT sector, cap_bucket FROM universe WHERE symbol = ?", sym)
                vals = [sym, side, setup, ed.isoformat(), e, stp, qty, xd.isoformat() if closed else None, xp if closed else None, fees, r, reg,
                        u["sector"].iloc[0] if not u.empty else None, u["cap_bucket"].iloc[0] if not u.empty else None, notes, shot,
                        datetime.now().isoformat(timespec="seconds")]
                cols = "symbol, side, setup, entry_date, entry, stop, qty, exit_date, exit, fees, r_multiple, regime_at_entry, sector, cap_bucket, notes, screenshot, updated_at"
                if row is None:
                    db.user_exec(f"INSERT INTO trades ({cols}) VALUES ({','.join('?' * 17)})", vals)
                else:
                    db.user_exec(f"UPDATE trades SET {', '.join(c.strip() + '=?' for c in cols.split(','))} WHERE id=?", vals + [int(pick)])
                st.rerun()
            if row is not None and st.button("DELETE TRADE", key="jr_del"):
                db.user_exec("DELETE FROM trades WHERE id=?", [int(pick)])
                st.rerun()
        closed = tr[tr["exit_date"].notna() & (tr["exit_date"] != "")].copy()
        if closed.empty:
            ui.empty("No closed trades yet.")
            return
        mae, mfe = [], []
        for r in closed.itertuples():
            px = data.q("SELECT date, h, l FROM prices_adj WHERE symbol = ? AND date BETWEEN ? AND ?", r.symbol, r.entry_date, r.exit_date)
            a, f = metrics.mae_mfe(px, r.entry_date, r.exit_date, r.entry, r.side)
            mae.append(a)
            mfe.append(f)
        closed["MAE %"], closed["MFE %"] = mae, mfe
        closed["days"] = (pd.to_datetime(closed["exit_date"]) - pd.to_datetime(closed["entry_date"])).dt.days
        closed["weekday"] = pd.to_datetime(closed["entry_date"]).dt.day_name().str[:3]
        r = closed["r_multiple"].dropna()
        wins, losses = r[r > 0], r[r <= 0]
        _stats_tiles({"trades": len(r), "win_rate": round(len(wins) / len(r) * 100, 1) if len(r) else 0,
                      "avg_win_r": wins.mean() if len(wins) else 0, "avg_loss_r": losses.mean() if len(losses) else 0,
                      "expectancy_r": r.mean() if len(r) else 0, "total_r": r.sum(), "avg_bars": round(closed["days"].mean(), 1),
                      "profit_factor": wins.sum() / -losses.sum() if losses.sum() < 0 else None, "max_drawdown_pct": None, "cagr_pct": None})
        c1, c2 = st.columns([1.6, 1])
        with c1:
            ui.table(closed[["id", "symbol", "setup", "entry_date", "exit_date", "entry", "exit", "stop", "qty", "r_multiple", "MAE %", "MFE %",
                             "days", "regime_at_entry", "sector", "notes"]],
                     fmts={"r_multiple": lambda v, r: ui.updown(v, 2, False), "MAE %": lambda v, r: ui.updown(v), "MFE %": lambda v, r: ui.updown(v)},
                     numeric={"entry", "exit", "stop", "qty", "r_multiple", "MAE %", "MFE %", "days"}, height=360)
        with c2:
            st.plotly_chart(charts.histogram(r, 260, 20), width="stretch", config=charts.CONFIG)
        tabs = st.tabs(["By setup", "By regime", "By sector", "By cap bucket", "By weekday"])
        for t, k in zip(tabs, ["setup", "regime_at_entry", "sector", "cap_bucket", "weekday"]):
            with t:
                g = closed.dropna(subset=["r_multiple"]).groupby(closed[k].fillna("–"))["r_multiple"]
                tab = pd.DataFrame({"trades": g.size(), "win_rate": g.apply(lambda x: (x > 0).mean() * 100).round(1),
                                    "avg_r": g.mean().round(2), "expectancy_r": g.mean().round(2),
                                    "profit_factor": g.apply(lambda x: round(x[x > 0].sum() / -x[x <= 0].sum(), 2) if (x <= 0).any() and x[x <= 0].sum() < 0 else None)}).reset_index()
                ui.table(tab, fmts={"avg_r": lambda v, r: ui.updown(v, 2, False), "expectancy_r": lambda v, r: ui.updown(v, 2, False)})
        st.download_button("EXPORT JOURNAL CSV", tr.to_csv(index=False), "journal.csv", "text/csv", key="jr_exp")


PAPER_COLOR = {"PENDING": C["yellow"], "OPEN": C["blue"], "CLOSED": C["grey"], "EXPIRED": C["grey"], "CANCELLED": C["grey"]}


PAPER_KINDS = {"ready": "Buy at the next open (never above the cap) · 1 session",
               "wait": "Buy-stop at the buy price · valid 5 sessions",
               "pullback": "Buy-stop at the buy price (pullback, 10-day trail) · 1 session"}


def _paper_new() -> None:
    """Create a paper trade by hand, right here, with the same rules as a Trade Ideas plan."""
    from swingdesk.core import config
    from swingdesk.engines import paper
    flash = st.session_state.pop("paper_new_flash", None)
    if flash:
        (st.success if flash[0] else st.warning)(flash[1])
    with st.expander("➕ NEW PAPER TRADE", expanded=bool(flash and not flash[0])):
        syms = data.symbols()
        last = data.latest_date()
        if syms.empty or last is None:
            st.info("No price data yet. Run the data update first.")
            return
        names = dict(zip(syms["symbol"], syms["name"]))
        c = st.columns([2, 3])
        sym = c[0].selectbox("Stock", syms["symbol"].tolist(), index=None, placeholder="Type a symbol…", key="pn_sym",
                             format_func=lambda s: f"{s} · {names.get(s) or ''}")
        kind = c[1].radio("Order", list(PAPER_KINDS), format_func=PAPER_KINDS.get, key="pn_kind")
        if not sym:
            st.caption("Pick a stock. Buy, stop and targets are pre-filled from its last close and ATR; change any of them.")
            return
        px = data.q("SELECT date, c, atr14 FROM indicators WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1", sym, last)
        if px.empty:
            st.warning(f"No prices for {sym}.")
            return
        close, atr = float(px["c"].iloc[0]), float(px["atr14"].iloc[0] or 0) or float(px["c"].iloc[0]) * 0.03
        e0 = round(close, 2)
        s0 = round(e0 - 1.5 * atr, 2)
        k = f"{sym}_{kind}"  # new defaults whenever the stock or order type changes
        c = st.columns(6)
        entry = c[0].number_input("Buy at", min_value=0.01, value=e0, step=0.05, format="%.2f", key=f"pn_e_{k}")
        cap = c[1].number_input("Do not pay above", min_value=0.01, value=round(entry * 1.01, 2), step=0.05, format="%.2f",
                                key=f"pn_cap_{k}_{entry}")
        stop = c[2].number_input("Stop loss", min_value=0.01, value=min(s0, round(entry * 0.97, 2)), step=0.05, format="%.2f",
                                 key=f"pn_s_{k}_{entry}")
        R = entry - stop
        t1 = c[3].number_input("Target 1", min_value=0.01, value=round(entry + 2 * max(R, 0.01), 2), step=0.05, format="%.2f",
                               key=f"pn_t1_{k}_{entry}_{stop}")
        t2 = c[4].number_input("Target 2", min_value=0.01, value=round(entry + 3 * max(R, 0.01), 2), step=0.05, format="%.2f",
                               key=f"pn_t2_{k}_{entry}_{stop}")
        capital = float(config.get("risk.capital", 1_000_000))
        risk_pct = float(config.get("risk.base_risk_pct", 1.0))
        q0 = int(capital * risk_pct / 100 // R) if R > 0 else 1
        q0 = max(1, min(q0, int(capital * float(config.get("risk.position_cap_pct", 20)) / 100 // entry) or 1))
        qty = c[5].number_input("Shares", min_value=1, value=q0, step=1, key=f"pn_q_{k}_{entry}_{stop}")
        c = st.columns([1, 2, 2])
        plan_day = c[0].date_input("Plan date", value=last.date(), max_value=last.date(), key="pn_day",
                                   help="The order is checked from the session after this date. Pick an earlier date to "
                                        "practise on past prices.")
        setup = c[1].text_input("Setup / reason", value="Manual", key="pn_setup", max_chars=40)
        rg = data.q("SELECT state FROM regime WHERE date <= ? ORDER BY date DESC LIMIT 1", pd.Timestamp(plan_day))
        state = str(rg["state"].iloc[0]) if not rg.empty else "GREEN"
        errs = [m for bad, m in [
            (stop >= entry, "Stop must be below the buy price."),
            (cap < entry, "\"Do not pay above\" must be at or above the buy price."),
            (t1 <= entry, "Target 1 must be above the buy price."),
            (t2 < t1, "Target 2 must be at or above Target 1."),
        ] if bad]
        risk_amt = (entry - stop) * qty
        rr = (t2 - entry) / R if R > 0 else 0
        ui.html_block(f"<div class='mut' style='margin:4px 0'>Last close ₹{close:,.2f} ({pd.Timestamp(px['date'].iloc[0]):%d %b}) · "
                      f"ATR ₹{atr:,.2f} · risk <b>₹{risk_amt:,.0f}</b> ({risk_amt / capital * 100:.2f}% of capital) · "
                      f"position ₹{entry * qty:,.0f} · Target 2 = <b>{rr:.1f}R</b> · market on plan date: "
                      f"{ui.tag(state, {'GREEN': C['green'], 'YELLOW': C['yellow'], 'ORANGE': C['orange'], 'RED': C['red']}.get(state))}</div>")
        if state in ("ORANGE", "RED"):
            ui.html_block("<div class='sd-warn'>The market gate says no new buys today. You can still save it, but it counts "
                          "against \"Respects the market gate\" in the readiness checks.</div>")
        for m in errs:
            st.error(m)
        if c[2].button("EXECUTE PAPER TRADE", key="pn_go", type="primary", disabled=bool(errs), width="stretch",
                       icon=":material/play_arrow:"):
            idea = {"symbol": sym, "kind": "pullback" if kind == "pullback" else "breakout", "ready": kind == "ready",
                    "qty": int(qty), "entry": float(entry), "max_buy": float(cap), "stop": float(stop), "t1": float(t1),
                    "t2": float(t2), "screen_id": "", "setup_name": setup.strip() or "Manual", "verdict": "MANUAL", "score": 0}
            ok, msg = paper.add(idea, plan_day, state)
            st.session_state["paper_new_flash"] = (ok, msg)
            if ok:
                for key in [x for x in st.session_state if str(x).startswith("pn_")]:
                    del st.session_state[key]
            st.rerun()


def _paper() -> None:
    """Paper trades saved from Trade Ideas or entered here, played out on end-of-day prices."""
    from swingdesk.engines import paper
    _paper_new()
    try:
        paper.evaluate()
    except db.DatabaseBusy:
        st.info("Prices are being updated; paper results refresh when the update finishes.")
    T = data.uq("SELECT * FROM paper_trades ORDER BY coalesce(entry_date, plan_date) DESC, id DESC")
    if T.empty:
        ui.empty("Use NEW PAPER TRADE above, or open Trade Ideas and press Paper trade on any card. The app saves the plan and, "
                 "every evening after the data update, checks whether it would have filled, hit the stop or reached the targets.",
                 "No paper trades yet")
        return
    s = paper.stats(T)

    def _r(v, d=2):
        return "–" if v is None else f"{v:+.{d}f}R"
    ui.tiles([
        ui.tile("Closed paper trades", f"{s['closed']}", f"{s['open']} open · {s['pending']} waiting to fill"),
        ui.tile("Win rate", ui.fmt(s["win_rate"], 0, pct=True), f"avg win {_r(s['avg_win_r'])} · loss {_r(s['avg_loss_r'])}",
                C["green"] if (s["win_rate"] or 0) >= 40 else C["yellow"]),
        ui.tile("Expectancy", _r(s["expectancy_r"]), f"total {_r(s['total_r'], 1)} · ₹{s['pnl']:,.0f}",
                C["green"] if (s["expectancy_r"] or 0) > 0 else C["red"]),
        ui.tile("Market gate respected", ui.fmt(s["gate_ok_pct"], 0, pct=True), "trades not taken on ORANGE / RED days",
                C["green"] if (s["gate_ok_pct"] or 0) >= 100 else C["orange"]),
    ], cols=4)
    rd = paper.readiness(T)
    head_col = C["green"] if rd["ready"] else C["orange"]
    with ui.panel("Am I ready for real money?", "", key="paper_ready",
                  sub="Judged only on your paper record. Every check must pass."):
        ui.html_block(f"<div style='font-size:15px;margin-bottom:6px'><b style='color:{head_col}'>"
                      f"{'READY' if rd['ready'] else 'NOT YET'}</b> · {rd['passed']} of {rd['total']} checks passed. "
                      + ("Start real money at <b>half</b> the size the app suggests, and keep recording every trade."
                         if rd["ready"] else "Keep paper trading. Nothing is lost by waiting.") + "</div>")
        ui.html_block("<table class='sd'><tbody>" + "".join(
            f"<tr><td class='txt'>{'✅' if c['pass'] else '❌'} <b>{ui.esc(c['check'])}</b></td>"
            f"<td class='txt num'>{ui.esc(c['value'])}</td><td class='txt mut'>{ui.esc(c['rule'])}</td></tr>"
            for c in rd["checks"]) + "</tbody></table>")
    act = T[T["status"].isin(["PENDING", "OPEN"])]
    with ui.panel("Active paper trades", "", key="paper_active", sub="PENDING = order waiting to fill · OPEN = in the trade, marked at the last close"):
        if act.empty:
            ui.html_block("<div class='mut'>None right now.</div>")
        else:
            v = act[["id", "symbol", "setup", "status", "plan_date", "plan_entry", "entry", "cur_stop", "t1", "t2", "qty", "last_close",
                     "r_multiple", "pnl"]].rename(columns={"plan_entry": "buy at", "cur_stop": "stop now", "r_multiple": "R now", "pnl": "P&L now"})
            ui.table(v, fmts={"status": lambda x, r: ui.tag(x, PAPER_COLOR.get(x)), "R now": lambda x, r: ui.updown(x, 2, False),
                              "P&L now": lambda x, r: ui.updown(x, 0, False)},
                     numeric={"buy at", "entry", "stop now", "t1", "t2", "qty", "last_close", "R now", "P&L now"})
            pend = act[act["status"] == "PENDING"]
            if not pend.empty:
                c = st.columns([2, 1, 3])
                pick = c[0].selectbox("Cancel a waiting order", pend["id"].tolist(), key="paper_cancel_pick",
                                      format_func=lambda i: f"#{i} {pend.set_index('id').loc[i, 'symbol']}")
                if c[1].button("CANCEL ORDER", key="paper_cancel"):
                    paper.cancel(int(pick))
                    st.rerun()
    done = T[T["status"].isin(paper.FINAL)]
    with ui.panel("Finished paper trades", "", key="paper_done", sub="EXPIRED / CANCELLED orders never filled and do not count in the results"):
        if done.empty:
            ui.html_block("<div class='mut'>None yet.</div>")
        else:
            v = done[["id", "symbol", "setup", "status", "entry_date", "entry", "exit_date", "exit", "exit_reason", "r_multiple", "pnl",
                      "regime_state"]].rename(columns={"r_multiple": "R", "pnl": "P&L", "regime_state": "market"})
            ui.table(v, fmts={"status": lambda x, r: ui.tag(x, PAPER_COLOR.get(x)), "R": lambda x, r: ui.updown(x, 2, False),
                              "P&L": lambda x, r: ui.updown(x, 0, False), "exit_reason": lambda x, r: f"<span class='mut'>{ui.esc(x or '')}</span>"},
                     numeric={"entry", "exit", "R", "P&L"}, height=360)
    with st.expander("How paper trades are played out"):
        st.markdown(paper.RULES_MD)
    c = st.columns([2, 1, 3])
    pick = c[0].selectbox("Delete a paper trade", T["id"].tolist(), key="paper_del_pick",
                          format_func=lambda i: f"#{i} {T.set_index('id').loc[i, 'symbol']} ({T.set_index('id').loc[i, 'status']})")
    if c[1].button("DELETE", key="paper_del"):
        paper.delete(int(pick))
        st.rerun()
    st.download_button("EXPORT PAPER TRADES CSV", T.to_csv(index=False), "paper_trades.csv", "text/csv", key="paper_exp")


def _weekly() -> None:
    """Beginner weekly review over real and paper trades."""
    from swingdesk.engines import review
    days = st.radio("Period", [7, 14, 30], horizontal=True, format_func=lambda d: f"last {d} days", key="wk_days")
    w = review.weekly(int(days))
    with ui.panel("Lesson for next week", "", key="wk_lesson", sub="Rule-based, from what you actually did"):
        ui.html_block(f"<div style='font-size:15px'><b>{ui.esc(w['lessons'][0])}</b></div>"
                      + "".join(f"<div class='mut' style='margin-top:4px'>• {ui.esc(x)}</div>" for x in w["lessons"][1:]))

    def _r(v):
        return "–" if v is None else f"{v:+.2f}R"
    ui.tiles([
        ui.tile("Closed trades", f"{w['n']}", f"{w['n_real']} real · {w['n_paper']} paper"),
        ui.tile("Win rate", ui.fmt(w["win_rate"], 0, pct=True), f"average {_r(w['avg_r'])}"),
        ui.tile("Total", _r(w["total_r"]) if w["n"] else "–", "sum of R this period", C["green"] if w["total_r"] > 0 else C["red"]),
        ui.tile("Rule overrides", f"{w['overrides']}", f"{w['unfilled']} paper order(s) never filled",
                C["red"] if w["overrides"] else C["green"]),
    ], cols=4)
    if w["n"]:
        b, wst = w["best"], w["worst"]
        ui.html_block(f"<div style='margin:6px 0'>Best: <b>{ui.esc(b['symbol'])}</b> {_r(b['r_multiple'])} ({b['kind']}) · "
                      f"Worst: <b>{ui.esc(wst['symbol'])}</b> {_r(wst['r_multiple'])} ({wst['kind']})</div>")
        T = w["trades"][["kind", "symbol", "setup", "entry_date", "exit_date", "r_multiple", "market", "notes"]]
        ui.table(T.rename(columns={"r_multiple": "R"}), fmts={"R": lambda v, r: ui.updown(v, 2, False),
                                                               "notes": lambda v, r: f"<span class='mut'>{ui.esc(v or '')}</span>"},
                 numeric={"R"})


def render() -> None:
    ui.page_header('Review', 'Backtest & Journal', 'Which setups and market conditions actually pay you?')
    t0, tw, t1, t2, t3 = st.tabs(["PAPER TRADES", "WEEKLY REVIEW", "BACKTEST", "TRADE JOURNAL", "V2 QUANT LAB & JOURNAL"])
    with t0:
        _paper()
    with tw:
        _weekly()
    with t1:
        _backtest()
        if data.q("SELECT 1 FROM screen_results LIMIT 1").shape[0]:
            _walk_forward(st.session_state.get("bt_sid") or SCREENS[6].id)
    with t2:
        _journal()
    with t3:
        from views import lab_v2
        lab_v2.render_tabs()
