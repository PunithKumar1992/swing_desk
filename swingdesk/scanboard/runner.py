"""Scan Board runner: feed the 49 ported bullish scans from SwingDesk's NSE database and store each run.

Runs are saved in the user store (SQLite table scanboard_runs + a parquet file per run in data/scanboard), so the app
can start a re-scan in the background without touching the market database's write lock.
    python -m swingdesk.tasks scanboard [liquid|nifty500]
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..core import config, db
from ..engines import scoring
from .indicators import add_indicators, perf
from .patterns import trend_template
from .strategies import NEEDS_CTX, STRATEGIES, detect_all
from .tradeplan import build_plan

log = logging.getLogger("swingdesk.scanboard")
HISTORY_BARS = 780  # ~3 years: enough for the multi-year-high scan and the 200-day averages
UNIVERSES = {"liquid": "Liquid NSE stocks", "nifty500": "NIFTY 500"}


def folder() -> Path:
    p = config.ROOT / "data" / "scanboard"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _ensure_table() -> None:
    db.user_exec("""CREATE TABLE IF NOT EXISTS scanboard_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, run_at TEXT, asof TEXT,
                    universe TEXT, trigger TEXT, n_scanned INTEGER, n_hits INTEGER, seconds REAL, status TEXT, file TEXT)""")


def ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """prices_adj rows -> the Open/High/Low/Close/Volume frame the ported scans expect."""
    out = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
    out = out.set_index(pd.to_datetime(out["date"]))[["Open", "High", "Low", "Close", "Volume"]]
    out.index.name = None
    return out.astype(float)


def history(con: duckdb.DuckDBPyConnection, symbol: str, bars: int = HISTORY_BARS) -> pd.DataFrame:
    df = con.execute("SELECT date, o, h, l, c, v FROM prices_adj WHERE symbol = ? ORDER BY date DESC LIMIT ?", [symbol, bars]).df()
    return ohlcv(df.sort_values("date")) if not df.empty else pd.DataFrame()


def benchmark(con: duckdb.DuckDBPyConnection) -> pd.Series:
    b = con.execute("SELECT date, close FROM index_prices WHERE index_name = 'NIFTY 50' ORDER BY date").df()
    return pd.Series(b["close"].to_numpy(), index=pd.to_datetime(b["date"])) if not b.empty else pd.Series(dtype=float)


def _contexts(con: duckdb.DuckDBPyConnection, asof) -> tuple[dict, dict]:
    """F&O build-up over 5 sessions (futures price and OI change) and delivery spikes on the latest day."""
    fo = con.execute("""
        WITH f AS (SELECT symbol, date, fut_close, fut_oi, row_number() OVER (PARTITION BY symbol ORDER BY date DESC) rk
                   FROM fno_oi WHERE date <= ?)
        SELECT a.symbol, (a.fut_close / b.fut_close - 1) * 100 AS pchg, (a.fut_oi / b.fut_oi - 1) * 100 AS oichg
        FROM f a JOIN f b ON a.symbol = b.symbol AND a.rk = 1 AND b.rk = 5""", [asof]).df()
    fo_map = {}
    for r in fo.itertuples():
        kind = "Long Build-up" if r.pchg > 0 and r.oichg > 0 else "Short Covering" if r.pchg > 0 and r.oichg < 0 else \
            "Short Build-up" if r.pchg < 0 and r.oichg > 0 else "Long Unwinding"
        fo_map[r.symbol] = {"Build-up": kind, "Price Chg %": float(r.pchg), "OI Chg %": float(r.oichg), "Days": 5}
    dv = con.execute("""SELECT a.symbol, a.deliv_pct, a.deliv_qty / nullif(i.delivqty_sma20, 0) AS x
                        FROM prices_adj a JOIN indicators i USING (symbol, date)
                        WHERE a.date = ? AND a.c > a.prev_c AND a.deliv_qty >= 2 * i.delivqty_sma20""", [asof]).df()
    deliv_map = {r.symbol: {"Deliv %": float(r.deliv_pct or 0), "Deliv x Avg": float(r.x or 0)} for r in dv.itertuples()}
    return fo_map, deliv_map


def run_scan(universe: str = "liquid", strategies: list[str] | None = None, trigger: str = "manual", progress=None) -> dict:
    t0 = time.time()
    _ensure_table()
    include_vcp = not strategies or "VCP" in strategies
    scan_strategies = [s for s in (strategies or list(STRATEGIES)) if s != "VCP"]
    with db.market(read_only=True) as con:
        asof = con.execute("SELECT max(date) FROM indicators").fetchall()[0][0]
        if universe == "nifty500":
            syms = [r[0] for r in con.execute("SELECT DISTINCT symbol FROM index_members WHERE index_name = 'NIFTY 500'").fetchall()]
        else:
            syms = [r[0] for r in con.execute("SELECT symbol FROM indicators WHERE date = ? AND liquid ORDER BY symbol", [asof]).fetchall()]
        px = con.execute(f"""SELECT symbol, date, o, h, l, c, v FROM (
                               SELECT *, row_number() OVER (PARTITION BY symbol ORDER BY date DESC) rk FROM prices_adj
                               WHERE list_contains(?, symbol)) WHERE rk <= {HISTORY_BARS} ORDER BY symbol, date""", [syms]).df()
        meta = con.execute("""SELECT u.symbol, u.name, u.sector, r.rs_rating FROM universe u
                              LEFT JOIN rs_daily r ON r.symbol = u.symbol AND r.date = ?""", [asof]).df().set_index("symbol")
        screen_vcp = con.execute("""
            SELECT sr.symbol, sr.score, sr.pivot, sr.stop, sr.details_json,
                   a.c AS close, a.prev_c, i.atr14, i.rvol, i.turnover_sma20
            FROM screen_results sr
            JOIN prices_adj a USING (symbol, date)
            JOIN indicators i USING (symbol, date)
            WHERE sr.date = ? AND sr.screen_id = 'S5'
        """, [asof]).df() if include_vcp else pd.DataFrame()
        if include_vcp and not screen_vcp.empty:
            vcp_symbols = screen_vcp["symbol"].drop_duplicates().tolist()
            vcp_price_dates = con.execute("""
                SELECT symbol, date FROM (
                    SELECT symbol, date, row_number() OVER (PARTITION BY symbol ORDER BY date DESC) rk
                    FROM prices_adj WHERE list_contains(?, symbol) AND date <= ?
                ) WHERE rk <= ? ORDER BY symbol, date
            """, [vcp_symbols, asof, HISTORY_BARS]).df()
            vcp_date_lookup = {sym: list(pd.to_datetime(g["date"]))
                               for sym, g in vcp_price_dates.groupby("symbol", sort=False)}
        else:
            vcp_date_lookup = {}
        regime_rows = con.execute("SELECT state FROM regime WHERE date = ?", [asof]).fetchall()
        regime_state = regime_rows[0][0] if regime_rows else "GREEN"
        bench = benchmark(con)
        fo_map, deliv_map = _contexts(con, asof) if (not strategies or NEEDS_CTX.intersection(strategies)) else ({}, {})
    cap = float(config.get("risk.capital"))
    risk_pct = float(config.get("risk.base_risk_pct"))
    max_pos = float(config.get("risk.position_cap_pct"))
    rows, groups = [], px.groupby("symbol", sort=False)
    date_lookup = {sym: list(pd.to_datetime(g["date"])) for sym, g in groups}
    date_lookup.update(vcp_date_lookup)
    n = len(groups)
    for k, (sym, g) in enumerate(groups):
        if progress and k % 25 == 0:
            progress(k / max(n, 1), f"Analysing {sym} ({k}/{n})")
        if len(g) < 60:
            continue
        df = ohlcv(g)
        try:
            d = add_indicators(df, bench)
            rs = meta["rs_rating"].get(sym, np.nan) if sym in meta.index else np.nan
            rs = None if pd.isna(rs) else float(rs)
            hits = (detect_all(d, rs, scan_strategies, {"fo": fo_map.get(sym), "deliv": deliv_map.get(sym)})
                    if scan_strategies else [])
            if not hits:
                continue
            tt = trend_template(d, rs) if len(d) >= 220 else {"score": np.nan}
        except Exception as e:  # noqa: BLE001 - one bad series never stops the scan
            log.debug("scan %s failed: %s", sym, e)
            continue
        c = float(d["Close"].iloc[-1])
        turnover = float((d["Close"] * d["Volume"]).iloc[-20:].mean() / 1e7)
        for h in hits:
            plan = build_plan(h["entry"], h["stop"], d["ATR"].iloc[-1], h.get("target"), cap, risk_pct, max_pos)
            rows.append({
                "Symbol": sym, "Company": meta["name"].get(sym, sym) if sym in meta.index else sym,
                "Industry": meta["sector"].get(sym, "") if sym in meta.index else "", "Setup": h["setup"], "Category": h.get("category", ""),
                "Status": h["status"], "Score": round(float(h["score"]), 1), "Close": round(c, 2),
                "Chg %": round((c / d["Close"].iloc[-2] - 1) * 100, 2), "Entry": plan["Entry"], "Stop": plan["Stop"],
                "Risk %": plan["Risk %"], "T1": plan["T1 (2R)"], "T2": plan["T2 (3R)"], "T3": plan["T3 (Measured)"], "R:R": plan["R:R (T3)"],
                "Qty": plan["Qty"], "Dist to Entry %": round((plan["Entry"] / c - 1) * 100, 2), "RS Rating": rs, "TT Score": tt["score"],
                "RSI": round(float(d["RSI"].iloc[-1]), 1), "ATR %": round(float(d["ATR%"].iloc[-1]), 2),
                "Vol Ratio": round(float(d["VolRatio"].iloc[-1]), 2), "Turnover Cr": round(turnover, 1),
                "1M %": round(perf(d["Close"], 21), 1), "3M %": round(perf(d["Close"], 63), 1), "Notes": h["notes"],
                "Extra": json.dumps(h.get("extra") or {}, default=str),
            })
    if include_vcp and not screen_vcp.empty:
        # VCP is sourced from S5 so membership, score, pivot, stop and tier exactly match Screeners.
        # Apply the same default regime gate used by the Screeners page.
        from ..engines.screeners import BY_ID
        gate_frame = screen_vcp.rename(columns={"score": "score"}).copy()
        gate_frame["rs_rating"] = gate_frame["symbol"].map(meta["rs_rating"])
        gate_frame["setup"] = "VCP"
        visible = scoring.gate(
            gate_frame, regime_state,
            pd.Series(BY_ID["S5"].kind, index=gate_frame.index),
            pd.Series(BY_ID["S5"].side, index=gate_frame.index),
        )
        for r in screen_vcp.loc[visible].itertuples():
            sym = r.symbol
            if pd.isna(r.pivot) or pd.isna(r.stop) or pd.isna(r.close):
                continue
            details = json.loads(r.details_json or "{}")
            pivot, stop, close = float(r.pivot), float(r.stop), float(r.close)
            rs = meta["rs_rating"].get(sym, np.nan) if sym in meta.index else np.nan
            rs = None if pd.isna(rs) else float(rs)
            tier = details.get("tier", "WATCHING")
            depths = details.get("contractions", "")
            base_bars = int(details.get("base_bars") or 0)
            dates = date_lookup.get(sym, [])
            start_ix = max(0, len(dates) - 1 - base_bars)
            start_date = dates[start_ix].strftime("%Y-%m-%d") if dates else str(asof)
            asof_str = pd.Timestamp(asof).strftime("%Y-%m-%d")
            extra = {"lines": [{"label": "Screeners VCP pivot", "color": "#fbbf24", "dash": True,
                                "pts": [[start_date, pivot], [asof_str, pivot]]}]}
            notes = (f"Canonical Screeners VCP · contractions {depths or 'n/a'} · {tier} · "
                     f"base {base_bars} bars · dry-up {details.get('dryup', 'n/a')}×")
            risk_ps = pivot - stop
            plan = build_plan(pivot, stop, float(r.atr14) if pd.notna(r.atr14) else close * 0.03,
                              None, cap, risk_pct, max_pos)
            rows.append({
                "Symbol": sym, "Company": meta["name"].get(sym, sym) if sym in meta.index else sym,
                "Industry": meta["sector"].get(sym, "") if sym in meta.index else "", "Setup": "VCP",
                "Category": "Swing Strategies", "Status": tier, "Score": round(float(r.score), 1),
                "Close": round(close, 2), "Chg %": round((close / r.prev_c - 1) * 100, 2)
                if pd.notna(r.prev_c) and r.prev_c else np.nan,
                "Entry": pivot, "Stop": stop, "Risk %": (risk_ps / pivot * 100) if pivot > 0 else np.nan,
                "T1": plan["T1 (2R)"], "T2": plan["T2 (3R)"], "T3": plan["T3 (Measured)"],
                "R:R": plan["R:R (T3)"], "Qty": plan["Qty"],
                "Dist to Entry %": round((pivot / close - 1) * 100, 2), "RS Rating": rs,
                "TT Score": np.nan, "RSI": np.nan,
                "ATR %": round(float(r.atr14) / close * 100, 2) if pd.notna(r.atr14) and close else np.nan,
                "Vol Ratio": round(float(r.rvol), 2) if pd.notna(r.rvol) else np.nan,
                "Turnover Cr": round(float(r.turnover_sma20) / 1e7, 1) if pd.notna(r.turnover_sma20) else np.nan,
                "1M %": np.nan, "3M %": np.nan, "Notes": notes, "Extra": json.dumps(extra),
            })
    res = pd.DataFrame(rows)
    if not res.empty:
        res = res.sort_values(["Score", "RS Rating"], ascending=False).reset_index(drop=True)
    secs = time.time() - t0
    run_at = datetime.now().isoformat(timespec="seconds")
    rid = db.user_exec("INSERT INTO scanboard_runs (run_at, asof, universe, trigger, n_scanned, n_hits, seconds, status, file) "
                       "VALUES (?,?,?,?,?,?,?,?,?)", [run_at, str(asof), universe, trigger, n,
                                                       len(res), round(secs, 1), "OK", ""])
    f = folder() / f"run_{rid}.parquet"
    res.to_parquet(f, index=False)
    db.user_exec("UPDATE scanboard_runs SET file = ? WHERE id = ?", [f.name, rid])
    if trigger == "nightly":
        try:
            _save_to_market(res, run_at, str(asof), universe, n, round(secs, 1))
        except Exception:  # noqa: BLE001 - the user-store copy above is still there
            log.exception("could not copy the nightly scan into the market database")
    if progress:
        progress(1.0, f"Done: {len(res)} setups in {secs:.0f}s")
    return {"run_id": rid, "hits": len(res), "scanned": n, "seconds": round(secs, 1), "asof": str(asof)}


NIGHTLY_ID = 0  # run id of the nightly scan stored in the market database (user-store ids start at 1)


def _save_to_market(res: pd.DataFrame, run_at: str, asof: str, universe: str, n: int, secs: float) -> None:
    """Copy the nightly scan into the market database, so it travels with the data snapshot (Streamlit Cloud gets
    swing.duckdb from GitHub, but not the user store or data/scanboard)."""
    with db.market() as con:
        con.execute("""CREATE OR REPLACE TABLE scanboard_nightly_meta AS SELECT ?::VARCHAR AS run_at, ?::VARCHAR AS asof,
                       ?::VARCHAR AS universe, ?::INTEGER AS n_scanned, ?::INTEGER AS n_hits, ?::DOUBLE AS seconds""",
                    [run_at, asof, universe, n, len(res), secs])
        if res.empty:
            con.execute('CREATE OR REPLACE TABLE scanboard_nightly ("Symbol" VARCHAR, "Setup" VARCHAR)')
        else:
            con.register("_sb_res", res)
            con.execute("CREATE OR REPLACE TABLE scanboard_nightly AS SELECT * FROM _sb_res")
            con.unregister("_sb_res")


def _market_nightly() -> pd.DataFrame:
    """The nightly run saved in the market database as a scanboard_runs-shaped row (empty if none / busy)."""
    try:
        m = db.query("SELECT * FROM scanboard_nightly_meta")
    except Exception:  # noqa: BLE001 - table not there yet (older snapshot) or database busy
        return pd.DataFrame()
    if m.empty:
        return m
    m = m.assign(id=NIGHTLY_ID, trigger="nightly", status="OK", file="")
    return m[["id", "run_at", "asof", "universe", "trigger", "n_scanned", "n_hits", "seconds", "status", "file"]]


def runs(limit: int = 60) -> pd.DataFrame:
    """Scan runs, newest first: this computer's own runs plus the nightly run that came with the market data
    (shown when no own run has the same time, e.g. on Streamlit Cloud)."""
    _ensure_table()
    own = db.user_query("SELECT * FROM scanboard_runs WHERE status = 'OK' ORDER BY id DESC LIMIT ?", [limit])
    nightly = _market_nightly()
    if nightly.empty or (not own.empty and nightly["run_at"].iloc[0] in set(own["run_at"])):
        return own
    out = pd.concat([nightly, own], ignore_index=True) if not own.empty else nightly
    return out.sort_values("run_at", ascending=False, kind="stable").head(limit).reset_index(drop=True)


def results(run_id: int) -> pd.DataFrame:
    if run_id == NIGHTLY_ID:
        try:
            return db.query("SELECT * FROM scanboard_nightly")
        except Exception:  # noqa: BLE001
            return pd.DataFrame()
    r = db.user_query("SELECT file FROM scanboard_runs WHERE id = ?", [run_id])
    if r.empty or not r["file"].iloc[0]:
        return pd.DataFrame()
    p = folder() / r["file"].iloc[0]
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def analyse(symbol: str, setup: str | None, rs: float | None):
    """Full indicator frame + the hit for one setup (for the detail charts)."""
    from .indicators import add_weekly_trend_context
    with db.market(read_only=True) as con:
        d = history(con, symbol)
        bench = benchmark(con)
    if d.empty:
        return d, None
    d = add_weekly_trend_context(add_indicators(d, bench))
    hit = next(iter(detect_all(d, rs, [setup])), None) if setup in STRATEGIES else None
    return d, hit
