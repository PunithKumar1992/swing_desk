"""V2 discipline (Part 4.7): D1 streak controller, D2 pre-trade checklist gate, D3 journal v2 (process score, outcome grid),
D4 weekly review, D6 broker tradebook import (FIFO matching)."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import duckdb
import pandas as pd

from ...core import config, db

MISTAKES = ["early exit", "late exit", "chased entry", "no stop", "moved stop", "oversized", "revenge trade", "ignored market state", "other"]
GR = {"A": 3, "B": 2, "C": 1, "D": 0}


def D(k, d=None):
    return config.get_v2(f"discipline.{k}", d)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ------------------------------------------------------------------ D1 streak controller
def streak(closed: pd.DataFrame, asof: date) -> dict:
    """Walk closed trades by exit date. Loss = R < -scratch; scratch neither extends nor breaks a streak."""
    sc = float(D("scratch_r", 0.1))
    level, losses, wins, last_loss = 0, 0, 0, None  # level 0 normal, 1 halved, 2 paused
    for r in closed.sort_values("exit_date").itertuples():
        R = r.r_multiple
        if R is None or pd.isna(R) or abs(R) <= sc:
            continue
        if R < -sc:
            losses += 1
            wins = 0
            last_loss = pd.Timestamp(r.exit_date).date()
            if losses >= D("pause_after", 8):
                level = 2
            elif losses >= D("halve_after", 4):
                level = max(level, 1)
        else:
            wins += 1
            losses = 0
            if wins >= D("recover_wins", 2) and level > 0:
                level -= 1
                wins = 0
    pause_until = None
    paused = False
    if level == 2 and last_loss:
        pause_until = last_loss + timedelta(days=int(D("pause_sessions", 10) * 7 / 5) + 1)
        paused = asof <= pause_until
        if not paused:
            level = 1
    note = ""
    win_run = 0
    for r in closed.sort_values("exit_date", ascending=False).itertuples():
        if r.r_multiple is not None and not pd.isna(r.r_multiple) and r.r_multiple > sc:
            win_run += 1
        else:
            break
    if win_run >= D("warn_win_streak", 6):
        note = f"{win_run} winners in a row: do not raise size because of a win streak"
    return {"consec_losses": losses, "consec_wins": win_run, "size_mult": {0: 1.0, 1: 0.5, 2: 0.0}[level], "paused": paused,
            "pause_until": pause_until, "note": note}


def compute_streak(con: duckdb.DuckDBPyConnection) -> int:
    d = con.execute("SELECT max(date) FROM prices_adj").fetchall()[0][0]
    closed = db.user_query("SELECT exit_date, r_multiple FROM trades WHERE exit_date IS NOT NULL AND exit_date <> ''")
    s = streak(closed, d) if not closed.empty else {"consec_losses": 0, "consec_wins": 0, "size_mult": 1.0, "paused": False,
                                                       "pause_until": None, "note": ""}
    df = pd.DataFrame([{"date": pd.Timestamp(d), **s, "updated_at": datetime.now()}])
    db.replace_rows(con, "streak_state", df, ["date"])
    return 1


# ------------------------------------------------------------------ D2 checklist gate
def checklist(con: duckdb.DuckDBPyConnection, symbol: str, thesis: str = "") -> list[dict]:
    """Items: name, type (Hard/Soft), pass, detail."""
    d = con.execute("SELECT max(date) FROM market_gate").fetchall()[0][0]
    gate = con.execute("SELECT * FROM market_gate WHERE date = ?", [d]).df()
    g = gate.iloc[0] if not gate.empty else None
    fl = db.user_query("SELECT status FROM focus_list WHERE symbol = ?", [symbol])
    q = con.execute("SELECT pullback_grade, trap_flags FROM stock_quality WHERE symbol = ? AND date = ?", [symbol, d]).df()
    sig = con.execute("SELECT * FROM setup_signals WHERE symbol = ? AND date = ? AND valid", [symbol, d]).df()
    card = con.execute("SELECT * FROM entry_cards WHERE symbol = ? AND date = ?", [symbol, d]).df()
    st = con.execute("SELECT size_mult, paused FROM streak_state ORDER BY date DESC LIMIT 1").fetchall()
    grade = q["pullback_grade"].iloc[0] if not q.empty else None
    traps = (q["trap_flags"].iloc[0] or "") if not q.empty else ""
    trades_today = db.user_query("SELECT count(*) n FROM trades WHERE entry_date >= ?", [str(pd.Timestamp(d).date())])["n"].iloc[0]
    heat = db.user_query("SELECT coalesce(sum(max(entry - stop, 0) * qty), 0) h FROM trades WHERE exit_date IS NULL OR exit_date = ''")["h"].iloc[0]
    cap = float(config.get("risk.capital"))
    sector = con.execute("SELECT sector FROM universe WHERE symbol = ?", [symbol]).fetchall()
    sector = sector[0][0] if sector else None
    n_sec = db.user_query("SELECT count(*) n FROM trades WHERE (exit_date IS NULL OR exit_date = '') AND sector = ?", [sector])["n"].iloc[0]
    earn = con.execute("SELECT min(date) FROM earnings_calendar WHERE symbol = ? AND date >= ?", [symbol, d]).fetchall()[0][0]
    ev = con.execute("SELECT count(*) FROM event_calendar WHERE impact='High' AND date BETWEEN ? AND ? + INTERVAL 3 DAY", [d, d]).fetchall()[0][0]
    quad = con.execute("""SELECT s.quadrant FROM sector_daily s JOIN universe u ON u.sector = s.sector WHERE u.symbol = ? AND s.date = ?""",
                       [symbol, d]).fetchall()
    smax = config.get_v2("manage.stop_max_pct", 5.0)
    items = [
        ("Stock active on focus list", "Hard", not fl.empty and fl["status"].iloc[0] in ("active", "stopped_out", "resetup"),
         fl["status"].iloc[0] if not fl.empty else "not on the list"),
        (f"Pullback grade at least {g['min_grade'] if g is not None else 'B'}", "Hard",
         grade is not None and g is not None and GR.get(grade, 0) >= GR.get(g["min_grade"], 2), f"grade {grade or '–'}"),
        ("Valid setup (tightness ≥ 70, not LATE, rested)", "Hard", not sig.empty, ", ".join(sig["setup_type"]) if not sig.empty else "none today"),
        (f"Stop within {smax}%", "Hard", not card.empty and card["stop_pct"].iloc[0] <= smax,
         f"{card['stop_pct'].iloc[0]:.2f}%" if not card.empty else "no ticket"),
        ("Portfolio heat and sector limit within caps", "Hard",
         heat / cap * 100 <= float(config.get("risk.heat_limit_pct")) and n_sec < int(config.get("risk.max_per_sector", 3)),
         f"heat {heat / cap * 100:.1f}% · {n_sec} in {sector}"),
        ("Not paused by the streak controller", "Hard", not (st and st[0][1]), f"size ×{st[0][0]:g}" if st else "no history"),
        ("No ASM, GSM or T2T flag", "Hard", not any(x in traps for x in ("ASM/GSM", "T2T")), traps or "clean"),
        ("Entries today below the budget", "Hard", g is not None and trades_today < int(g["max_new_entries"]),
         f"{trades_today} of {int(g['max_new_entries']) if g is not None else '–'}"),
        ("Order ticket exists and the cap is respected", "Hard", not card.empty, "ticket found" if not card.empty else "no ticket tonight"),
        ("No results within 5 sessions", "Soft", earn is None or len(pd.bdate_range(pd.Timestamp(d), pd.Timestamp(earn))) - 1 > 5,
         str(earn) if earn else "none scheduled"),
        ("No high-impact event in the next days", "Soft", ev == 0, f"{ev} event(s)"),
        ("Theme / sector in a leading quadrant", "Soft", bool(quad) and quad[0][0] in ("Leading", "Improving"), quad[0][0] if quad else "–"),
        ("One-line thesis written", "Soft", len(thesis.strip()) >= 10, thesis[:60] if thesis else "empty"),
    ]
    return [{"item": a, "type": b, "pass": bool(c), "detail": str(e)} for a, b, c, e in items]


def save_checklist(symbol: str, items: list[dict], override: str = "", thesis: str = "") -> int:
    hard_fail = any(i["type"] == "Hard" and not i["pass"] for i in items)
    return db.user_exec("INSERT INTO checklist_runs (date, symbol, items_json, hard_fail, override_reason, thesis, updated_at) VALUES (?,?,?,?,?,?,?)",
                        [str(date.today()), symbol, json.dumps(items), int(hard_fail), override, thesis, _now()])


def process_score(items: list[dict], overrides: int = 0, rule_breaks: int = 0) -> float:
    hard = [i for i in items if i["type"] == "Hard"]
    soft = [i for i in items if i["type"] == "Soft"]
    den = len(hard) * 2 + len(soft)
    if den == 0:
        return 0.0
    num = sum(i["pass"] for i in hard) * 2 + sum(i["pass"] for i in soft)
    return round(max(0.0, 100 * num / den - D("override_penalty", 15) * overrides - D("rule_break_penalty", 10) * rule_breaks), 1)


def outcome_class(proc: float | None, r: float | None, good_process: float = 70) -> str | None:
    if proc is None or r is None or pd.isna(proc) or pd.isna(r):
        return None
    return ("GOOD" if proc >= good_process else "BAD") + "_" + ("GOOD" if r >= 0 else "BAD")


def record_trade(con: duckdb.DuckDBPyConnection, symbol: str, entry: float, stop: float, qty: float, entry_date: str, setup: str,
                 checklist_id: int, items: list[dict], override: str, thesis: str) -> int:
    """D3: create the trade with the journal-v2 snapshot, then the T1 plan."""
    d = con.execute("SELECT max(date) FROM market_gate").fetchall()[0][0]
    gate = con.execute("SELECT final_state FROM market_gate WHERE date = ?", [d]).fetchall()
    q = con.execute("SELECT pullback_grade, quality_score FROM stock_quality WHERE symbol = ? AND date = ?", [symbol, d]).fetchall()
    s = con.execute("SELECT max(tightness_score) FROM setup_signals WHERE symbol = ? AND date = ?", [symbol, d]).fetchall()
    u = con.execute("SELECT score FROM trade_scores WHERE symbol = ? AND date = ?", [symbol, d]).fetchall()
    uni = con.execute("SELECT sector, cap_bucket FROM universe WHERE symbol = ?", [symbol]).fetchall()
    th = db.user_query("SELECT theme FROM focus_list WHERE symbol = ?", [symbol])
    ps = process_score(items, overrides=1 if override else 0)
    tid = db.user_exec("""INSERT INTO trades (symbol, side, setup, entry_date, entry, stop, qty, fees, regime_at_entry, sector, cap_bucket,
                          notes, updated_at, setup_type, market_state_at_entry, grade_at_entry, tightness_at_entry, quality_at_entry,
                          unified_at_entry, theme, checklist_id, process_score, lot_count, thesis, card_date)
                          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       [symbol, "long", setup, entry_date, entry, stop, qty, 0, gate[0][0] if gate else None,
                        uni[0][0] if uni else None, uni[0][1] if uni else None, thesis, _now(), setup,
                        gate[0][0] if gate else None, q[0][0] if q else None, s[0][0] if s else None, q[0][1] if q else None,
                        u[0][0] if u else None, th["theme"].iloc[0] if not th.empty else None, checklist_id, ps, 1, thesis, str(d)])
    db.user_exec("UPDATE checklist_runs SET trade_id = ? WHERE id = ?", [tid, checklist_id])
    from .manage import build_plan
    build_plan(con, tid)
    return tid


def close_trade(trade_id: int, exit_price: float, exit_date: str, fees: float, reason: str, mistakes: list[str],
                rule_breaks: int = 0, screenshot: str | None = None) -> None:
    t = db.user_query("SELECT * FROM trades WHERE id = ?", [trade_id]).iloc[0]
    risk = float(t["entry"]) - float(t["stop"] or 0)
    r = (exit_price - float(t["entry"]) - fees / max(float(t["qty"]), 1)) / risk if risk > 0 else None
    ps = t.get("process_score")
    ps = None if ps is None or pd.isna(ps) else max(0.0, float(ps) - D("rule_break_penalty", 10) * rule_breaks)
    db.user_exec("""UPDATE trades SET exit=?, exit_date=?, fees=coalesce(fees,0)+?, r_multiple=?, exit_reason=?, mistakes=?, rule_breaks=?,
                    process_score=?, outcome_class=?, exit_screenshot_path=coalesce(?, exit_screenshot_path), updated_at=? WHERE id=?""",
                 [exit_price, exit_date, fees, r, reason, ",".join(mistakes), rule_breaks, ps, outcome_class(ps, r), screenshot, _now(), trade_id])


# ------------------------------------------------------------------ D4 weekly review
def weekly_review(days: int = 7) -> dict:
    since = str(date.today() - timedelta(days=days))
    tr = db.user_query("SELECT * FROM trades WHERE exit_date >= ?", [since])
    out = {"since": since, "closed": len(tr)}
    if tr.empty:
        return out
    r = tr["r_multiple"].dropna()
    out.update(win_rate=round((r > 0).mean() * 100, 1) if len(r) else None, avg_r=round(r.mean(), 2) if len(r) else None,
               expectancy_r=round(r.mean(), 3) if len(r) else None,
               hold_days=round((pd.to_datetime(tr["exit_date"]) - pd.to_datetime(tr["entry_date"])).dt.days.mean(), 1),
               process_avg=round(tr["process_score"].dropna().mean(), 1) if tr["process_score"].notna().any() else None,
               rule_breaks=int(tr["rule_breaks"].fillna(0).sum()))
    m = tr.assign(mistake=tr["mistakes"].fillna("").str.split(",")).explode("mistake")
    m = m[m["mistake"].str.len() > 0]
    out["mistakes"] = m.groupby("mistake")["r_multiple"].agg(["count", "sum"]).sort_values("sum").round(2).reset_index().to_dict("records")
    out["by_setup"] = tr.groupby(tr["setup_type"].fillna(tr["setup"]))["r_multiple"].agg(["count", "mean", "sum"]).round(2).reset_index().to_dict("records")
    out["by_state"] = tr.groupby(tr["market_state_at_entry"].fillna("–"))["r_multiple"].agg(["count", "mean", "sum"]).round(2).reset_index().to_dict("records")
    out["grid"] = tr.groupby(tr["outcome_class"].fillna("unscored"))["r_multiple"].agg(["count", "sum"]).round(2).reset_index().to_dict("records")
    return out


def save_weekly_review() -> str:
    rv = weekly_review()
    p = config.path("exports") / f"weekly_review_{date.today():%Y%m%d}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rv, indent=1, default=str), encoding="utf-8")
    from ...core import alerts
    alerts.send(f"SwingDesk weekly review: {rv.get('closed', 0)} closed, win {rv.get('win_rate')}%, avg {rv.get('avg_r')}R, "
                f"process {rv.get('process_avg')}")
    return str(p)


# ------------------------------------------------------------------ D6 broker import
def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename broker columns to symbol/date/qty/price/side/order_id using the aliases in config."""
    al = config.get_v2("import.aliases", {})
    low = {c.lower().strip(): c for c in df.columns}
    ren = {}
    for target, names in al.items():
        for n in names:
            if n.lower() in low:
                ren[low[n.lower()]] = target
                break
    out = df.rename(columns=ren)
    missing = [k for k in ("symbol", "date", "qty", "price", "side") if k not in out.columns]
    if missing:
        raise ValueError(f"could not find columns for {missing}; add aliases under v2.import.aliases. Columns: {list(df.columns)}")
    out["symbol"] = out["symbol"].astype(str).str.upper().str.replace("-EQ", "", regex=False).str.strip()
    out["date"] = pd.to_datetime(out["date"], dayfirst=True, errors="coerce").dt.date.astype(str)
    out["side"] = out["side"].astype(str).str.upper().str[0].map({"B": "BUY", "S": "SELL"})
    out["qty"] = pd.to_numeric(out["qty"], errors="coerce").abs()
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    if "order_id" not in out.columns:
        out["order_id"] = out["symbol"] + "|" + out["date"] + "|" + out["side"] + "|" + out["qty"].astype(str) + "|" + out["price"].astype(str)
    return out.dropna(subset=["qty", "price", "side"])


def fifo_match(fills: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match buys and sells first-in-first-out per symbol -> closed trades and open lots."""
    closed, open_lots = [], []
    for sym, g in fills.sort_values(["date"]).groupby("symbol"):
        q: list[list] = []  # [date, qty, price]
        for r in g.itertuples():
            if r.side == "BUY":
                q.append([r.date, float(r.qty), float(r.price)])
                continue
            left = float(r.qty)
            while left > 1e-9 and q:
                lot = q[0]
                take = min(left, lot[1])
                closed.append({"symbol": sym, "entry_date": lot[0], "entry": lot[2], "qty": take, "exit_date": r.date, "exit": float(r.price)})
                lot[1] -= take
                left -= take
                if lot[1] <= 1e-9:
                    q.pop(0)
        open_lots += [{"symbol": sym, "entry_date": a, "qty": b, "entry": c} for a, b, c in q]
    C = pd.DataFrame(closed)
    if not C.empty:  # merge partial fills of the same buy into one trade row
        C = C.groupby(["symbol", "entry_date", "entry", "exit_date"], as_index=False).agg(qty=("qty", "sum"), exit=("exit", "mean"))
    return C, pd.DataFrame(open_lots)


def import_fills(fills: pd.DataFrame) -> dict:
    """Save new fills (duplicates by order id ignored), then add matched closed trades and open positions to the journal."""
    ucon = db.user_conn()
    new = 0
    try:
        for r in fills.itertuples():
            cur = ucon.execute("INSERT OR IGNORE INTO imported_fills VALUES (?,?,?,?,?,?,?)",
                               (str(r.order_id), r.symbol, r.date, r.side, float(r.qty), float(r.price), _now()))
            new += cur.rowcount
        ucon.commit()
        allf = pd.read_sql_query("SELECT * FROM imported_fills", ucon)
    finally:
        ucon.close()
    C, O = fifo_match(allf)
    cost = float(config.get("risk.costs.delivery_pct", 0.25)) / 100
    added = 0
    for r in C.itertuples():
        if db.user_query("SELECT 1 FROM trades WHERE symbol=? AND entry_date=? AND exit_date=? AND notes LIKE 'import%'",
                         [r.symbol, r.entry_date, r.exit_date]).empty:
            db.user_exec("""INSERT INTO trades (symbol, side, setup, entry_date, entry, qty, exit_date, exit, fees, notes, updated_at, exit_reason)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                         [r.symbol, "long", "import", r.entry_date, r.entry, r.qty, r.exit_date, r.exit, round(r.entry * r.qty * cost, 2),
                          "import: broker tradebook", _now(), "import"])
            added += 1
    for r in O.itertuples():
        if db.user_query("SELECT 1 FROM trades WHERE symbol=? AND entry_date=? AND (exit_date IS NULL OR exit_date='')",
                         [r.symbol, r.entry_date]).empty:
            db.user_exec("INSERT INTO trades (symbol, side, setup, entry_date, entry, qty, notes, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                         [r.symbol, "long", "import", r.entry_date, r.entry, r.qty, "import: open position (set a stop)", _now()])
            added += 1
    return {"new_fills": new, "trades_added": added, "closed": len(C), "open": len(O)}


__all__ = ["MISTAKES", "streak", "compute_streak", "checklist", "save_checklist", "process_score", "outcome_class", "record_trade",
           "close_trade", "weekly_review", "save_weekly_review", "map_columns", "fifo_match", "import_fills"]
