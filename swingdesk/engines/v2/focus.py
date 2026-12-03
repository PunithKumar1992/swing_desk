"""V2 focus list (Part 4.3): F1 persistent list, F2 weekly refresh with diff, F3 stopped-out memory, F4 themes.

The list lives in the SQLite user store. The nightly run never adds names; it only updates list_high, grades and
removals (mentor: do not re-scan daily). Adding happens in the weekly refresh, the Rebuild button or by hand.
"""
from __future__ import annotations

import json
from datetime import date, datetime

import duckdb
import pandas as pd

from ...core import config, db

ACTIVE = ("active", "stopped_out", "resetup")
GRADE_RANK = {"A": 3, "B": 2, "C": 1, "D": 0}


def F(k, d=None):
    return config.get_v2(f"focus.{k}", d)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _event(ucon, symbol: str, d, event: str, detail: str = "") -> None:
    ucon.execute("INSERT INTO focus_events (symbol, date, event, detail, updated_at) VALUES (?,?,?,?,?)",
                 (symbol, str(pd.Timestamp(d).date()), event, detail, _now()))


def themes(con: duckdb.DuckDBPyConnection) -> dict[str, str]:
    """Theme per symbol from data/themes.csv, falling back to the stock's sector."""
    from ...fetchers.events import themes_path
    sec = con.execute("SELECT symbol, sector FROM universe").df().set_index("symbol")["sector"].to_dict()
    try:
        th = pd.read_csv(themes_path()).dropna()
        sec.update({str(r.symbol).strip().upper(): str(r.theme).strip() for r in th.itertuples()})
    except (ValueError, KeyError, AttributeError):
        pass
    return sec


def candidates(con: duckdb.DuckDBPyConnection, asof=None) -> pd.DataFrame:
    """Weekly-scan candidates: S15 in the last 5 sessions or S16 today (S19 too when the gate is AMBER or RED)."""
    asof = asof or con.execute("SELECT max(date) FROM stock_quality").fetchall()[0][0]
    if asof is None:
        return pd.DataFrame()
    days = [r[0] for r in con.execute("SELECT DISTINCT date FROM screen_results WHERE date <= ? ORDER BY 1 DESC LIMIT 5",
                                      [asof]).fetchall()]
    gate = con.execute("SELECT final_state FROM market_gate WHERE date <= ? ORDER BY date DESC LIMIT 1", [asof]).fetchall()
    ids = ["S15", "S16"] + (["S19"] if gate and gate[0][0] in ("AMBER", "RED") else [])
    hits = con.execute("""SELECT symbol, screen_id, max(date) d FROM screen_results
                          WHERE list_contains(?, date) AND list_contains(?, screen_id) AND (screen_id <> 'S16' OR date = ?)
                          GROUP BY 1, 2""", [days, ids, asof]).df()
    if hits.empty:
        return hits
    src = hits.groupby("symbol")["screen_id"].agg(lambda s: "+".join(sorted(set(s)))).rename("source_scan").reset_index()
    q = con.execute("""SELECT symbol, fast_score, pullback_grade, trap_flags, quality_score FROM stock_quality WHERE date = ?""",
                    [asof]).df()
    c = src.merge(q, on="symbol", how="inner")
    hard = c["trap_flags"].fillna("").str.contains("ASM/GSM|T2T", regex=True)
    ok = (c["fast_score"] >= F("min_fast_score", 60)) & c["pullback_grade"].isin(["A", "B", "C"]) & ~hard
    return c[ok].sort_values("quality_score", ascending=False)


def refresh(con: duckdb.DuckDBPyConnection, asof=None, rebuild: bool = False) -> dict:
    """F2 weekly refresh (or F1 rebuild). Returns the diff: added, removed, upgraded, downgraded."""
    asof = asof or con.execute("SELECT max(date) FROM stock_quality").fetchall()[0][0]
    cand = candidates(con, asof)
    th = themes(con)
    ucon = db.user_conn()
    diff = {"added": [], "removed": [], "upgraded": [], "downgraded": [], "asof": str(asof), "rebuild": rebuild}
    try:
        if rebuild:
            for (sym,) in ucon.execute("SELECT symbol FROM focus_list WHERE status IN ('active','stopped_out','resetup')").fetchall():
                ucon.execute("UPDATE focus_list SET status='removed', removed_on=?, remove_reason=?, updated_at=? WHERE symbol=?",
                             (str(asof), "rebuild (archived)", _now(), sym))
                _event(ucon, sym, asof, "REMOVED", "rebuild")
                diff["removed"].append(sym)
        cur = pd.read_sql_query("SELECT * FROM focus_list", ucon).set_index("symbol")
        closes = con.execute("SELECT symbol, c FROM indicators WHERE date = ?", [asof]).df().set_index("symbol")["c"]
        for r in cand.itertuples():
            row = cur.loc[r.symbol] if r.symbol in cur.index else None
            if row is not None and row["status"] in ACTIVE:
                continue
            ucon.execute("""INSERT INTO focus_list (symbol, first_seen, source_scan, grade_at_add, status, list_high, theme,
                            stop_outs, last_checked, updated_at) VALUES (?,?,?,?,?,?,?,0,?,?)
                            ON CONFLICT(symbol) DO UPDATE SET first_seen=excluded.first_seen, source_scan=excluded.source_scan,
                            grade_at_add=excluded.grade_at_add, status='active', list_high=excluded.list_high, removed_on=NULL,
                            remove_reason=NULL, theme=excluded.theme, last_checked=excluded.last_checked, updated_at=excluded.updated_at""",
                         (r.symbol, str(asof), r.source_scan, r.pullback_grade, "active", float(closes.get(r.symbol, 0) or 0),
                          th.get(r.symbol), str(asof), _now()))
            _event(ucon, r.symbol, asof, "ADDED", f"{r.source_scan} grade {r.pullback_grade} fast {r.fast_score:.0f}")
            diff["added"].append(r.symbol)
        ucon.commit()
        d2 = update_daily(con, asof, ucon=ucon)
        diff["removed"] += d2["removed"]
        diff["upgraded"], diff["downgraded"] = d2["upgraded"], d2["downgraded"]
        _event(ucon, "*", asof, "REFRESH", json.dumps(diff))
        ucon.commit()
    finally:
        ucon.close()
    return diff


def update_daily(con: duckdb.DuckDBPyConnection, asof=None, ucon=None) -> dict:
    """Nightly maintenance (never adds): list_high, grade changes, removals, stopped-out memory."""
    asof = asof or con.execute("SELECT max(date) FROM stock_quality").fetchall()[0][0]
    own = ucon is None
    ucon = ucon or db.user_conn()
    out = {"removed": [], "upgraded": [], "downgraded": [], "stopped_out": []}
    try:
        fl = pd.read_sql_query(f"SELECT * FROM focus_list WHERE status IN {ACTIVE}", ucon)
        if fl.empty:
            return out
        syms = fl["symbol"].tolist()
        q = con.execute("""SELECT symbol, date, c, pullback_grade, trap_flags FROM stock_quality JOIN indicators USING (symbol, date)
                           WHERE date <= ? AND date >= ? - INTERVAL 20 DAY AND list_contains(?, symbol) ORDER BY symbol, date""",
                        [asof, asof, syms]).df()
        hi = con.execute("""SELECT f.symbol, max(a.c) mx FROM prices_adj a JOIN (SELECT unnest(?) symbol, unnest(?) since) f
                            ON a.symbol = f.symbol AND a.date >= CAST(f.since AS DATE) AND a.date <= ? GROUP BY 1""",
                         [syms, fl["first_seen"].tolist(), asof]).df().set_index("symbol")["mx"]
        drop = F("remove_drop_pct", 25) / 100
        gdays = int(F("grade_d_days", 5))
        for r in fl.itertuples():
            g = q[q["symbol"] == r.symbol]
            if g.empty:
                continue
            last = g.iloc[-1]
            list_high = max(float(hi.get(r.symbol, 0) or 0), float(r.list_high or 0))
            reason = None
            if last["c"] < list_high * (1 - drop):
                reason = f"fell more than {drop * 100:.0f}% from list high {list_high:,.2f}"
            elif len(g) >= gdays and (g["pullback_grade"].tail(gdays) == "D").all():
                reason = f"grade D for {gdays} sessions"
            elif any(t in str(last["trap_flags"] or "") for t in ("ASM/GSM", "T2T")):
                reason = f"hard trap flag: {last['trap_flags']}"
            prev_g = g["pullback_grade"].iloc[-2] if len(g) >= 2 else None
            now_g = last["pullback_grade"]
            if prev_g and now_g and GRADE_RANK.get(now_g, 0) > GRADE_RANK.get(prev_g, 0):
                out["upgraded"].append(f"{r.symbol} {prev_g}→{now_g}")
            elif prev_g and now_g and GRADE_RANK.get(now_g, 0) < GRADE_RANK.get(prev_g, 0):
                out["downgraded"].append(f"{r.symbol} {prev_g}→{now_g}")
            if reason:
                ucon.execute("UPDATE focus_list SET status='removed', removed_on=?, remove_reason=?, list_high=?, last_checked=?, "
                             "updated_at=? WHERE symbol=?", (str(asof), reason, list_high, str(asof), _now(), r.symbol))
                _event(ucon, r.symbol, asof, "REMOVED", reason)
                out["removed"].append(r.symbol)
            else:
                ucon.execute("UPDATE focus_list SET list_high=?, last_checked=?, updated_at=? WHERE symbol=?",
                             (list_high, str(asof), _now(), r.symbol))
        out["stopped_out"] = _stopped_out_memory(con, ucon, asof)
        ucon.commit()
    finally:
        if own:
            ucon.close()
    return out


def _stopped_out_memory(con: duckdb.DuckDBPyConnection, ucon, asof) -> list[str]:
    """F3: a trade closed at a loss by its stop keeps the stock on the list as stopped_out with a re-setup level."""
    tr = pd.read_sql_query("""SELECT id, symbol, exit_date, exit, entry, exit_reason FROM trades
                              WHERE exit_date IS NOT NULL AND exit_date <> '' AND exit < entry""", ucon)
    if tr.empty:
        return []
    tr = tr[tr["exit_reason"].fillna("stop").str.lower().str.contains("stop")]
    done = []
    for r in tr.itertuples():
        st = ucon.execute("SELECT status, removed_on FROM focus_list WHERE symbol = ?", (r.symbol,)).fetchone()
        if st is None or st[0] == "stopped_out":
            continue
        lvl = con.execute("""SELECT max(h) FROM prices_adj WHERE symbol = ? AND date <= ? AND date >= CAST(? AS DATE) - INTERVAL 30 DAY""",
                          [r.symbol, r.exit_date, r.exit_date]).fetchall()[0][0]
        ucon.execute("""UPDATE focus_list SET status='stopped_out', resetup_level=?, stop_outs=coalesce(stop_outs,0)+1, removed_on=NULL,
                        updated_at=? WHERE symbol=? AND (status <> 'stopped_out')""", (lvl, _now(), r.symbol))
        _event(ucon, r.symbol, asof, "STOPPED_OUT", f"trade {r.id} exit {r.exit} — stays on the list for re-entry")
        done.append(r.symbol)
    return done


def add_manual(symbol: str, reason: str, asof, theme: str | None = None) -> None:
    ucon = db.user_conn()
    try:
        ucon.execute("""INSERT INTO focus_list (symbol, first_seen, source_scan, grade_at_add, status, list_high, theme, stop_outs,
                        last_checked, note, updated_at) VALUES (?,?,?,?,?,0,?,0,?,?,?)
                        ON CONFLICT(symbol) DO UPDATE SET status='active', removed_on=NULL, remove_reason=NULL, note=excluded.note,
                        updated_at=excluded.updated_at""",
                     (symbol, str(asof), "MANUAL", None, "active", theme, str(asof), reason, _now()))
        _event(ucon, symbol, asof, "ADDED", f"by hand: {reason}")
        ucon.commit()
    finally:
        ucon.close()


def remove_manual(symbol: str, reason: str, asof) -> None:
    ucon = db.user_conn()
    try:
        ucon.execute("UPDATE focus_list SET status='removed', removed_on=?, remove_reason=?, updated_at=? WHERE symbol=?",
                     (str(asof), f"by hand: {reason}", _now(), symbol))
        _event(ucon, symbol, asof, "REMOVED", f"by hand: {reason}")
        ucon.commit()
    finally:
        ucon.close()


def nightly(con: duckdb.DuckDBPyConnection) -> int:
    """Pipeline step: weekly refresh when due (empty list or 7+ days since the last), else daily maintenance."""
    last = db.user_query("SELECT max(date) d FROM focus_events WHERE event = 'REFRESH'")["d"].iloc[0]
    n_active = db.user_query(f"SELECT count(*) n FROM focus_list WHERE status IN {ACTIVE}")["n"].iloc[0]
    if n_active == 0 or last is None or (date.today() - pd.Timestamp(last).date()).days >= 7:
        d = refresh(con)
        return len(d["added"])
    d = update_daily(con)
    return len(d["removed"])
