"""8) Data - freshness per dataset, update log, maintenance actions, settings editor."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st
import yaml

from swingdesk.core import bgjobs, config
from ui import components as ui, data, jobs
from ui.theme import C

ROOT = config.ROOT
LOG = ROOT / "data" / "exports" / "last_task.log"
ACTIONS = [("RUN UPDATE", "update", "Load missing days, fetch extras, run every engine"),
           ("RE-RUN LAST DAY", "rerun-last", "Reload the latest bhavcopy and recompute it"),
           ("REBUILD ALL", "rebuild", "Recompute indicators, RS, breadth, regime and screens over full history"),
           ("RECALIBRATE EXTENSION", "recalibrate", "Refresh the sigma thresholds from your own data"),
           ("REFRESH UNIVERSE", "universe", "Cap buckets, sectors and index members from NSE lists"),
           ("DAILY REPORT", "report", "HTML + Excel report into data/exports"),
           ("BACKUP NOW", "backup", "Copy the DuckDB file to data/backups"),
           ("ADJ. CROSS-CHECK", "cross-check", "Compare adjusted closes with yfinance for 50 symbols"),
           ("V2 REPLAY HISTORY", "replay", "Point-in-time replay of quality + setups (v2.replay.sessions; slow, resumable)"),
           ("MERGE V2 REPLAY", "merge-replay", "Import completed replay results from data/replay_work.duckdb into the app database"),
           ("V2 RE-RUN NIGHTLY LAYER", "v2-nightly", "Gate, quality, focus, setups, tickets, ladder, scores, digest"),
           ("V2 SWING PROFILES", "swing-profile", "Recompute every stock's typical swing (weekly by default)"),
           ("V2 VALIDATION RUN", "validation", "Back-test S17-S19 and save MAE/MFE, walk-forward and Monte Carlo for the Lab (weekly by itself)"),
           ("V2 BUILD PACK", "build-pack", "Write build_pack/ for any AI builder (spec, schema, sample DB)")]
DAILY = ["prices_raw", "prices_adj", "indicators", "rs_daily", "market_breadth", "regime", "sector_daily",
         "screen_results", "index_prices", "fno_oi", "participant_oi", "fii_dii"]  # deals / radar only exist on event days


def _running() -> bool:
    return bgjobs.running("data_task")


def _start(task: str) -> None:
    label = next((lab.title() for lab, t, _ in ACTIONS if t == task), task)
    if not bgjobs.start("data_task", ["-m", "swingdesk.tasks", task], LOG, label=label):
        st.toast("a task is already running")


REPLAY_LOG = ROOT / "data" / "exports" / "replay.log"
REPLAY_WORK = ROOT / "data" / "replay_work.duckdb"


def _work_locked() -> bool:
    """True while a replay process holds the working copy open for writing (probe opens and closes instantly)."""
    import duckdb
    if not REPLAY_WORK.exists():
        return False
    try:
        duckdb.connect(str(REPLAY_WORK), read_only=True).close()
        return False
    except duckdb.Error:
        return True


@st.fragment(run_every=30)
def _replay_panel() -> None:
    """V2 history replay coverage; stock_quality is the per-session completion sentinel."""
    with ui.panel("History replay (V2 evidence)", "DATA RPLY", sub="Point-in-time replay of quality + setups · refreshes every 30 s"):
        sessions = int(config.get_v2("replay.sessions", 750))
        dates = data.q("SELECT DISTINCT date FROM indicators ORDER BY 1 DESC LIMIT ?", sessions)["date"]
        if dates.empty:
            ui.empty("No price history yet.")
            return
        target_dates = set(dates.tolist())
        app_dates = set(data.q("SELECT DISTINCT date FROM stock_quality WHERE date >= ? AND date <= ?",
                               dates.min(), dates.max())["date"].tolist()) & target_dates
        in_app = len(app_dates)
        work_dates: set = set()
        work_locked = _work_locked()
        if REPLAY_WORK.exists() and not work_locked:
            try:
                import duckdb
                work_con = duckdb.connect(str(REPLAY_WORK), read_only=True)
                try:
                    work_dates = set(work_con.execute(
                        "SELECT DISTINCT date FROM stock_quality WHERE date >= ? AND date <= ?",
                        [dates.min(), dates.max()]).df()["date"].tolist()) & target_dates
                finally:
                    work_con.close()
            except Exception:  # noqa: BLE001 - older or unavailable work copy
                work_dates = set()
        work_sessions = len(work_dates)
        lines = REPLAY_LOG.read_text(encoding="utf-8", errors="ignore").splitlines() if REPLAY_LOG.exists() else []
        running = work_locked or (REPLAY_LOG.exists() and time.time() - REPLAY_LOG.stat().st_mtime < 120
                                  and not any("rows:" in ln for ln in lines[-2:]))
        complete = in_app >= len(target_dates)
        state = "RUNNING" if running else ("COMPLETE" if complete else "INCOMPLETE")
        col = {"RUNNING": C["yellow"], "COMPLETE": C["green"], "INCOMPLETE": C["orange"]}[state]
        ui.html_block(f"<div>{ui.tag(state, col)} <b>{in_app}</b> of {len(target_dates)} target sessions available in the app</div>")
        first, last = min(target_dates), max(target_dates)
        st.progress(in_app / max(len(target_dates), 1),
                    text=f"{pd.Timestamp(first):%b %Y} → {pd.Timestamp(last):%b %Y} · target {len(target_dates)} sessions")
        pending_merge = bool(work_dates - app_dates)
        app_months = len(set(pd.to_datetime(list(app_dates)).to_period("M"))) if app_dates else 0
        work_label = "not found"
        if REPLAY_WORK.exists():
            work_label = f"{work_sessions} / {len(target_dates)} sessions"
            if work_dates:
                work_label += f" · data through {pd.Timestamp(max(work_dates)):%d %b %Y}"
        ui.kv([("Replay coverage in app", f"{in_app} / {len(target_dates)} sessions · {app_months} months"),
               ("Temporary working copy", work_label),
               ("Merge into app", "pending — click MERGE V2 REPLAY" if pending_merge else "up to date")], cols=3)
        st.caption("Coverage uses stock_quality, so a session counts even if it produced no setup hits. The temporary copy can lag; the app database is the source used by SwingDesk.")
        if lines:
            st.code("\n".join(ln[:150] for ln in lines if "swingdesk.replay:" in ln or "rows:" in ln or "Error" in ln)[-1500:] or "…",
                    language=None)
        if state == "INCOMPLETE":
            st.caption("History is incomplete. Run V2 REPLAY HISTORY to resume the missing sessions, then merge if prompted.")


def render() -> None:
    ui.page_header('Review', 'Data & Settings', 'Data freshness, update runs and every threshold in one place.')
    demo = data.q("SELECT value FROM meta WHERE key = 'demo'")
    if not demo.empty and demo["value"].iloc[0] == "1":
        ui.html_block("<div class='sd-warn' style='font-size:13px'>DEMO DATA — this database holds synthetic prices from seed_demo.py. "
                      "Run <code>python backfill.py</code> to replace it with real NSE history (RUN UPDATE refuses to mix real days into demo data).</div>")
    c1, c2 = st.columns([1.15, 1])
    with c1, ui.panel("Freshness per dataset", "DATA FRSH"):
        lat = data.q("SELECT * FROM v_latest")
        ref = lat.loc[lat["tbl"] == "prices_raw", "last_date"].iloc[0] if not lat.empty else None
        bd = pd.bdate_range(pd.Timestamp(ref), pd.Timestamp.today()) if ref is not None and pd.notna(ref) else []
        lag = max(len(bd) - 1, 0) if len(bd) else None

        def status(r):
            if pd.isna(r["last_date"]):
                return "EMPTY"
            if r["tbl"] in DAILY and ref is not None and pd.Timestamp(r["last_date"]) < pd.Timestamp(ref):
                return "STALE"
            return "OK"
        lat["status"] = lat.apply(status, axis=1)
        ui.table(lat[["tbl", "last_date", "rows", "status"]].rename(columns={"tbl": "dataset"}),
                 fmts={"status": lambda v, r: ui.tag(v, {"OK": C["green"], "STALE": C["orange"], "EMPTY": C["grey"]}[v]),
                       "last_date": lambda v, r: ui.fmt(pd.Timestamp(v).strftime("%d-%b-%Y") if pd.notna(v) else None),
                       "rows": lambda v, r: ui.fmt(v, 0)}, numeric={"rows"})
        if lag:
            ui.html_block(f"<div class='sd-warn' style='margin-top:6px'>Latest prices are {lag} business day(s) old. "
                          "Run the update after ~7 PM IST.</div>")
        uni = data.q("SELECT count(*) n, count(*) FILTER (WHERE sector = 'Unmapped') unm, max(updated_at) upd FROM universe").iloc[0]
        ui.html_block(f"<div class='mut' style='font-size:11.5px;margin-top:6px'>universe {int(uni['n'])} symbols · "
                      f"{int(uni['unm'])} unmapped sector · refreshed {uni['upd']}</div>")
    with c2, ui.panel("Actions", "DATA RUN"):
        cols = st.columns(2)
        for i, (lab, task, help_) in enumerate(ACTIONS):
            cols[i % 2].button(lab, key=f"act_{task}", help=help_, on_click=_start, args=(task,), width="stretch",
                               type="primary" if task == "update" else "secondary", disabled=_running())
        js = jobs.banner("data_task", show_log=True)
        if js and js["state"] not in ("running", "starting") and st.button("CLEAR", key="act_clear"):
            bgjobs.clear("data_task")
            st.cache_data.clear()
            st.rerun()
        ui.html_block("<div class='mut' style='font-size:11px;margin-top:6px'>Command line equivalents: "
                      "<code>python update.py</code> · <code>python backfill.py</code> · <code>python -m swingdesk.tasks rebuild</code>. "
                      "Schedule update.bat in Windows Task Scheduler for 7:30 PM on weekdays.</div>")

    _replay_panel()

    with ui.panel("Update log (run_log, last 40 rows)", "DATA LOG"):
        rl = data.q("SELECT run_time, run_id, step, status, rows, seconds, message FROM run_log ORDER BY run_time DESC LIMIT 40")
        ui.table(rl, fmts={"status": lambda v, r: ui.tag(v, {"OK": C["green"], "SKIP": C["grey"], "WARN": C["orange"]}.get(v, C["red"])),
                           "run_time": lambda v, r: ui.esc(pd.Timestamp(v).strftime("%d-%b %H:%M:%S")),
                           "message": lambda v, r: f"<span class='mut'>{ui.esc(str(v)[:140])}</span>"},
                 numeric={"rows", "seconds"}, height=330)

    t1, t2, t3 = st.tabs(["SETTINGS (config.yaml)", "SECTOR OVERRIDES", "ADJUSTMENTS"])
    with t1:
        text = config.CONFIG_PATH.read_text(encoding="utf-8")
        new = st.text_area("config.yaml", text, height=460, key="cfg_text", label_visibility="collapsed")
        b = st.columns([1, 1, 5])
        if b[0].button("VALIDATE", key="cfg_val"):
            _validate(new)
        if b[1].button("SAVE", type="primary", key="cfg_save"):
            parsed = _validate(new)
            if parsed is not None:
                config.save_text(new)
                st.cache_data.clear()
                st.toast("config.yaml saved (previous version kept as config.yaml.bak). Screens re-run on the next update.")
    with t2:
        path = config.path("sector_overrides")
        cur = pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame(columns=["symbol", "sector"])
        ed = st.data_editor(cur, num_rows="dynamic", width="stretch", key="sec_ov")
        if st.button("SAVE OVERRIDES", key="sec_ov_save"):
            ed.dropna(subset=["symbol"]).to_csv(path, index=False)
            st.toast("saved — applied on the next universe refresh")
        ui.section("Unmapped stocks (liquid first)")
        um = data.q("""SELECT u.symbol, u.name, u.industry, i.turnover_sma20 / 1e7 AS turn_cr FROM universe u
                       LEFT JOIN indicators i ON i.symbol = u.symbol AND i.date = (SELECT max(date) FROM indicators)
                       WHERE u.sector = 'Unmapped' ORDER BY turn_cr DESC NULLS LAST LIMIT 200""")
        ui.table(um, height=260)
    with t3:
        ui.section("Detected events (auto) and manual overrides")
        af = data.q("SELECT symbol, date, round(factor, 4) factor, source, status FROM adj_factors ORDER BY date DESC LIMIT 300")
        ui.table(af, fmts={"status": lambda v, r: ui.tag(v, C["green"] if v == "active" else C["orange"])}, height=260)
        path = config.path("adj_overrides")
        cur = pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame(columns=["symbol", "date", "factor"])
        ed = st.data_editor(cur, num_rows="dynamic", width="stretch", key="adj_ov")
        if st.button("SAVE ADJ. OVERRIDES", key="adj_ov_save"):
            ed.dropna(subset=["symbol"]).to_csv(path, index=False)
            st.toast("saved — applied on the next update (or RE-RUN LAST DAY)")


def _validate(text: str) -> dict | None:
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as e:
        st.error(f"YAML error: {e}")
        return None
    problems = config.validate(parsed or {})
    if problems:
        st.error("; ".join(problems))
        return None
    st.success("config is valid")
    return parsed

