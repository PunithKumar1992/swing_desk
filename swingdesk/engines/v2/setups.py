"""V2 setup engines (Part 4.4): SE1 tightness, SE2 Day-1 guard, SE3 rest rule, SE4 reclaim and retest, SE5 sequence tagger,
SE6 weak-market reversal, and screeners S17-S19 written to screen_results. Also the F3 re-setup hook for stopped-out stocks.

Nightly scope is the focus list. In history replay (no list existed then) the point-in-time stand-in is
"fast_score >= focus.min_fast_score and grade at least C" - an assumption noted in the Lab.
"""
from __future__ import annotations

import json
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from ...core import config, db
from .focus import ACTIVE, _event, _now
from .quality import load_frame

GR = {"A": 3, "B": 2, "C": 1, "D": 0}


def S(k, d=None):
    return config.get_v2(f"setup.{k}", d)


def tightness(r: dict) -> tuple[float, dict]:
    """SE1: six checks -> (score 0..100, checks)."""
    stop_pref = config.get_v2("manage.stop_pref_pct", 3.0)
    ck = {}
    ck["final_contraction_under_stop"] = (r["last_range_pct"] <= stop_pref, 25)
    rr = r["range_ratio"]
    ck["shrinking_vs_prior_bar"] = (rr is not None and rr <= S("contraction_ratio_max", 0.40), 20 if (rr is not None and rr <= S("contraction_ratio_max", 0.40))
                                    else (10 if rr is not None and rr <= 0.60 else 0))
    ck["volume_dry_up"] = (r["vol_ratio_last"] is not None and r["vol_ratio_last"] <= 0.8 and r["vol_below_prev"], 20)
    ck["higher_lows"] = (r["hl_count"] >= 2, 15)
    ck["contracting_sequence"] = (r["seq3"] or r["inside_bar"], 10)
    ck["upper_base_above_sma20"] = (r["upper_base"], 10)
    score = 0.0
    out = {}
    for k, (ok, pts) in ck.items():
        got = pts if (ok or (k == "shrinking_vs_prior_bar" and pts > 0)) else 0
        score += got
        out[k] = {"pass": bool(ok), "points": got}
    return score, out


def _per_symbol(g: pd.DataFrame, tgt: np.ndarray) -> list[dict]:
    o, h, l, c, v = (g[k].to_numpy(float) for k in ("o", "h", "l", "c", "v"))
    s10 = pd.Series(c).rolling(10).mean().to_numpy()
    s20 = pd.Series(c).rolling(20).mean().to_numpy()
    v20 = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    rng = (h - l) / c
    # V1 base pivot: highest high 15..65 bars ago with nothing higher in the last 14
    hs = pd.Series(h)
    piv = hs.rolling(51, min_periods=30).max().shift(15).to_numpy()
    recent = hs.rolling(14).max().shift(1).to_numpy()
    base_pivot = np.where(recent <= piv, piv, np.nan)
    rvol = v / v20
    brk = (c > base_pivot) & (rvol >= 1.4)
    out = []
    lw = int(S("late_window", 4))
    for i in tgt:
        if i < 90:
            continue
        lo10, hi10 = np.min(l[i - 9:i + 1]), np.max(h[i - 9:i + 1])
        upper = c[i] >= lo10 + 0.4 * (hi10 - lo10) and c[i] > s20[i]
        seq3 = rng[i] < rng[i - 1] < rng[i - 2]
        # SE2 Day-1 guard
        gain = c[i] / c[i - lw] - 1
        late = None
        look = range(max(lw, i - 25), i + 1)
        hot = [k for k in look if c[k] / c[k - lw] - 1 >= S("late_gain_pct", 12) / 100]
        if hot:
            k0 = hot[-1]
            mx = max(c[k] / c[k - lw] - 1 for k in hot)
            under = [k for k in range(k0, i + 1) if l[k] < s10[k]]
            cleared = bool(under) and any(c[k] > s10[k] for k in range(under[0] + 1, i + 1))
            if not cleared:
                late = "LATE_HARD" if mx >= S("late_gain_hard_pct", 15) / 100 else "LATE"
        # SE3 rest rule
        a = max(0, i - 83)
        k_lo = a + int(np.argmin(l[a:i + 1]))
        k_hi = k_lo + int(np.argmax(h[k_lo:i + 1]))
        leg = h[k_hi] / l[k_lo] - 1
        rest_ok, missing = True, 0
        if leg * 100 >= S("rest_leg_pct", 50):
            need = S("rest_days_big", 50) if leg * 100 >= S("rest_big_leg_pct", 100) else S("rest_days", 40)
            since = i - k_hi
            undercut = bool(np.any(l[k_hi + 1:i + 1] < s20[k_hi + 1:i + 1])) if i > k_hi else False
            rest_ok = since >= need and undercut
            missing = max(0, int(need - since))
        # SE4 reclaim 20
        below = np.sum(c[i - 15:i] < s20[i - 15:i])
        rng_d = h[i] - l[i]
        reclaim = (c[i] > s20[i] and c[i - 1] <= s20[i - 1] and below >= 3 and rvol[i] >= 1.2
                   and (rng_d == 0 or (c[i] - l[i]) / rng_d >= 0.5))
        # SE4 retest: a breakout in the last 15 sessions, then a quiet pullback to the pivot or SMA10/20
        retest = False
        bidx = [k for k in range(max(0, i - 15), i) if brk[k]]
        if bidx:
            P = base_pivot[bidx[-1]]
            near = abs(l[i] / P - 1) <= S("retest_pivot_tol_pct", 3) / 100 or l[i] <= s10[i] * 1.01 or l[i] <= s20[i] * 1.01
            retest = bool(near and v[i] <= 0.8 * v20[i] and c[i] >= P * 0.97)
        out.append({"i": i, "date": g["date"].iat[i], "upper_base": bool(upper), "seq3": bool(seq3), "late": late,
                    "gain4": gain * 100, "rest_ok": bool(rest_ok), "rest_missing": missing, "reclaim": bool(reclaim),
                    "retest": retest, "trigger": round(h[i] + config.get_v2("entry.tick", 0.05), 2), "proxy_stop": l[i],
                    "new_1m_high": bool(c[i] >= np.max(h[i - 21:i])), "ret_63": c[i] / c[i - 63] - 1})
    return out


def compute_dates(con: duckdb.DuckDBPyConnection, dates: list, focus_only: bool = True) -> int:
    if not dates:
        return 0
    dates = sorted(pd.to_datetime(dates))
    q = con.execute("""SELECT q.*, c.atr5_atr20, c.last_range_pct, c.range_ratio, c.vol_ratio_last, c.inside_bar, c.hl_count
                       FROM stock_quality q JOIN contraction_stats c USING (symbol, date) WHERE list_contains(?, q.date)""",
                    [[d.date() for d in dates]]).df()
    if q.empty:
        return 0
    if focus_only:
        fl = db.user_query(f"SELECT symbol, status FROM focus_list WHERE status IN {ACTIVE}")
        universe = set(fl["symbol"])
        status = fl.set_index("symbol")["status"].to_dict()
    else:  # replay stand-in for the list
        universe = set(q.loc[(q["fast_score"] >= config.get_v2("focus.min_fast_score", 60)) & q["pullback_grade"].isin(["A", "B", "C"]), "symbol"])
        status = {}
    gate = con.execute("SELECT date, final_state FROM market_gate").df().set_index("date")["final_state"]
    # S19 looks at every liquid stock (new 1-month high + 3M performance), so load all when the gate is weak
    weak_any = any(gate.get(d) in ("AMBER", "RED") for d in dates)
    load_syms = None if weak_any else sorted(universe)
    if load_syms is not None and not load_syms:
        return 0
    Fr = load_frame(con, dates[0], dates[-1], lookback=110, symbols=load_syms)
    rows, s19 = [], []
    qi = q.set_index(["symbol", "date"])
    dset = set(dates)
    for sym, g in Fr.groupby("symbol", sort=False):
        g = g.reset_index(drop=True)
        tgt = np.flatnonzero(g["date"].isin(dset).to_numpy())
        if len(tgt) == 0:
            continue
        for r in _per_symbol(g, tgt):
            key = (sym, r["date"])
            if key not in qi.index:
                continue
            qq = qi.loc[key]
            base = {**r, "last_range_pct": float(qq["last_range_pct"]), "range_ratio": None if pd.isna(qq["range_ratio"]) else float(qq["range_ratio"]),
                    "vol_ratio_last": None if pd.isna(qq["vol_ratio_last"]) else float(qq["vol_ratio_last"]),
                    "vol_below_prev": bool(g["v"].iat[r["i"]] < g["v"].iat[r["i"] - 1]),
                    "inside_bar": bool(qq["inside_bar"]), "hl_count": int(qq["hl_count"])}
            score, checks = tightness(base)
            grade = qq["pullback_grade"]
            stop_pct = (r["trigger"] - r["proxy_stop"]) / r["trigger"] * 100
            st_ = gate.get(r["date"], "AMBER")
            if sym in universe:
                locked = base["last_range_pct"] < 0.3  # circuit-locked bar (high ~ low): not a real tight day
                if locked:
                    checks["circuit_locked_bar"] = {"pass": False, "points": 0}
                    score = min(score, 40.0)
                valid = (score >= S("min_tightness", 70) and r["late"] is None and r["rest_ok"] and GR.get(grade, 0) >= 2
                         and not locked)
                common = {"symbol": sym, "date": r["date"], "late_flag": r["late"], "rest_ok": r["rest_ok"], "rest_missing": r["rest_missing"],
                          "grade": grade, "trigger": r["trigger"], "proxy_stop": r["proxy_stop"], "stop_pct": round(stop_pct, 2)}
                rows.append({**common, "setup_type": "TIGHT", "tightness_score": score, "checks_json": json.dumps(checks), "valid": bool(valid)})
                if r["reclaim"]:
                    rows.append({**common, "setup_type": "RECLAIM20", "tightness_score": score, "checks_json": json.dumps(checks),
                                 "valid": GR.get(grade, 0) >= 2})
                if r["retest"] and score >= 60:
                    rows.append({**common, "setup_type": "RETEST", "tightness_score": score, "checks_json": json.dumps(checks),
                                 "valid": GR.get(grade, 0) >= 2 and r["late"] is None})
            # S19 / SE6 weak-market reversal (any stock): new 1-month high and 3-month performance >= 30%
            if st_ in ("AMBER", "RED") and r["new_1m_high"] and r["ret_63"] >= 0.30:
                if config.get("screens.s19_mode", "improved") == "exact" or (GR.get(grade, 0) >= 2):
                    s19.append({"date": r["date"], "screen_id": "S19", "symbol": sym, "score": float(qq["quality_score"]),
                                "setup": "WEAK-MKT REVERSAL", "pivot": r["trigger"], "stop": r["proxy_stop"],
                                "details_json": json.dumps({"ret_63_pct": round(r["ret_63"] * 100, 1), "grade": grade, "tightness": score})})
    S_ = pd.DataFrame(rows)
    if not S_.empty:
        S_["updated_at"] = datetime.now()
        con.execute("DELETE FROM setup_signals WHERE list_contains(?, date)", [[d.date() for d in dates]])
        con.register("_ss", S_.drop(columns=[c for c in S_.columns if c not in
                                              ("symbol", "date", "setup_type", "tightness_score", "checks_json", "late_flag", "rest_ok",
                                               "rest_missing", "grade", "trigger", "proxy_stop", "stop_pct", "valid", "updated_at")]))
        con.execute("INSERT INTO setup_signals BY NAME SELECT * FROM _ss")
        con.unregister("_ss")
    _write_screens(con, dates, S_, pd.DataFrame(s19))
    if focus_only:
        _resetup_hook(con, dates[-1], S_, gate.get(dates[-1], "AMBER"), status)
    return len(S_)


def _write_screens(con, dates, S_: pd.DataFrame, s19: pd.DataFrame) -> None:
    """S17 Tight Setup, S18 Reclaim & Retest, S19 Weak-Market Reversal into screen_results (same table as V1)."""
    out = []
    if not S_.empty:
        q = con.execute("SELECT symbol, date, quality_score FROM stock_quality WHERE list_contains(?, date)",
                        [[d.date() for d in dates]]).df()
        X = S_.merge(q, on=["symbol", "date"], how="left")
        for sid, mask, label in (("S17", (X["setup_type"] == "TIGHT") & X["valid"], "TIGHT SETUP"),
                                 ("S18", X["setup_type"].isin(["RECLAIM20", "RETEST"]) & X["valid"], None)):
            for r in X[mask].itertuples():
                out.append({"date": r.date, "screen_id": sid, "symbol": r.symbol,
                            "score": round(0.5 * r.tightness_score + 0.5 * (r.quality_score or 0), 1),
                            "setup": label or r.setup_type, "pivot": r.trigger, "stop": r.proxy_stop,
                            "details_json": json.dumps({"tightness": r.tightness_score, "grade": r.grade, "stop_pct": r.stop_pct,
                                                        "late": r.late_flag, "rest_ok": r.rest_ok})})
    if not s19.empty:
        out += s19.to_dict("records")
    con.execute("DELETE FROM screen_results WHERE list_contains(?, screen_id) AND list_contains(?, date)",
                [["S17", "S18", "S19"], [d.date() for d in dates]])
    if out:
        df = pd.DataFrame(out)
        df["rank"] = df.groupby(["date", "screen_id"])["score"].rank(ascending=False, method="first").astype(int)
        con.register("_s", df)
        con.execute("INSERT INTO screen_results BY NAME SELECT * FROM _s")
        con.unregister("_s")


def _resetup_hook(con, d, S_: pd.DataFrame, state: str, status: dict) -> None:
    """F3/T4: a stopped-out stock that sets up again (tight grade >= B, or reclaim) becomes RESETUP; too many stop-outs drop it."""
    if S_.empty:
        return
    max_re = int(config.get_v2("manage.max_reentries", 2))
    ucon = db.user_conn()
    try:
        for sym, st_ in status.items():
            if st_ != "stopped_out":
                continue
            so = ucon.execute("SELECT stop_outs FROM focus_list WHERE symbol=?", (sym,)).fetchone()
            if so and (so[0] or 0) > max_re:
                ucon.execute("UPDATE focus_list SET status='removed', removed_on=?, remove_reason=?, updated_at=? WHERE symbol=?",
                             (str(pd.Timestamp(d).date()), f"{so[0]} stop-outs in this leg: the move is not working", _now(), sym))
                _event(ucon, sym, d, "REMOVED", "re-entry limit reached")
                continue
            s = S_[(S_["symbol"] == sym) & (S_["date"] == pd.Timestamp(d))]
            good = s[((s["setup_type"] == "TIGHT") & s["valid"]) | (s["setup_type"] == "RECLAIM20")]
            if good.empty:
                continue
            g = good.iloc[0]["grade"]
            if state != "RED" or g == "A":
                ucon.execute("UPDATE focus_list SET status='resetup', updated_at=? WHERE symbol=?", (_now(), sym))
                _event(ucon, sym, d, "RESETUP", good.iloc[0]["setup_type"])
        ucon.commit()
    finally:
        ucon.close()


def compute(con: duckdb.DuckDBPyConnection) -> int:
    d = con.execute("SELECT max(date) FROM stock_quality").fetchall()[0][0]
    return compute_dates(con, [d]) if d else 0


def sequence(con: duckdb.DuckDBPyConnection, symbol: str, sessions: int = 250) -> pd.DataFrame:
    """SE5: label BASE / BREAKOUT / FLAG / RECLAIM / FAILED events over the last 250 sessions, with the 10-session outcome."""
    g = con.execute("SELECT date, o, h, l, c, v FROM prices_adj WHERE symbol = ? ORDER BY date DESC LIMIT ?",
                    [symbol, sessions + 80]).df().sort_values("date").reset_index(drop=True)
    return tag_sequence(g, symbol)


def compute_sequences(con: duckdb.DuckDBPyConnection, symbols: list[str] | None = None, sessions: int = 250) -> int:
    """SE5 nightly: tag the sequence for every liquid stock (one bulk read) and replace their rows in setup_sequence."""
    d = con.execute("SELECT max(date) FROM indicators").fetchall()[0][0]
    if d is None:
        return 0
    if symbols is None:
        symbols = [r[0] for r in con.execute("SELECT symbol FROM indicators WHERE date = ? AND liquid", [d]).fetchall()]
    if not symbols:
        return 0
    px = con.execute(f"""SELECT symbol, date, o, h, l, c, v FROM (
                           SELECT *, row_number() OVER (PARTITION BY symbol ORDER BY date DESC) rk FROM prices_adj
                           WHERE list_contains(?, symbol)) WHERE rk <= {int(sessions) + 80} ORDER BY symbol, date""", [symbols]).df()
    parts = [tag_sequence(g.reset_index(drop=True), sym) for sym, g in px.groupby("symbol", sort=False)]
    out = pd.concat([x for x in parts if not x.empty], ignore_index=True) if parts else pd.DataFrame()
    con.execute("DELETE FROM setup_sequence WHERE list_contains(?, symbol)", [symbols])
    if out.empty:
        return 0
    out["updated_at"] = datetime.now()
    con.register("_seq", out)
    con.execute("INSERT INTO setup_sequence BY NAME SELECT * FROM _seq")
    con.unregister("_seq")
    return len(out)


def tag_sequence(g: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Pure SE5 tagger on one symbol's daily bars (columns date, h, l, c, v; oldest first)."""
    if len(g) < 100:
        return pd.DataFrame()
    h, l, c, v = (g[k].to_numpy(float) for k in ("h", "l", "c", "v"))
    s20 = pd.Series(c).rolling(20).mean().to_numpy()
    v20 = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    tr = pd.Series(h - l)
    atr_ratio = (tr.rolling(5).mean() / tr.rolling(20).mean()).to_numpy()
    piv = pd.Series(h).rolling(51, min_periods=30).max().shift(15).to_numpy()
    ev = []
    last_brk = None
    for i in range(80, len(g)):
        rv = v[i] / v20[i] if v20[i] > 0 else 0
        if c[i] > piv[i] and rv >= 1.4 and (last_brk is None or i - last_brk > 10):
            base = np.nanmin(atr_ratio[i - 10:i]) <= 0.6
            if base:
                ev.append(("BASE", i - 10, i - 1))
            ev.append(("BREAKOUT", i, i))
            last_brk = i
            fail = next((k for k in range(i + 1, min(i + 6, len(g))) if c[k] < piv[i]), None)
            if fail:
                ev.append(("FAILED", fail, fail))
        if last_brk is not None and 3 <= i - last_brk <= 15:
            dd = 1 - np.min(l[last_brk:i + 1]) / np.max(h[last_brk:i + 1])
            if dd <= 0.08 and atr_ratio[i] <= 0.7 and (not ev or ev[-1][0] != "FLAG"):
                ev.append(("FLAG", last_brk + 1, i))
        if c[i] > s20[i] and c[i - 1] <= s20[i - 1] and np.sum(c[i - 15:i] < s20[i - 15:i]) >= 3:
            ev.append(("RECLAIM", i, i))
    rows = []
    for n, (t, a, b) in enumerate(ev, 1):
        out = (c[min(b + 10, len(c) - 1)] / c[b] - 1) * 100 if b + 10 < len(c) else None
        rows.append({"symbol": symbol, "seq_no": n, "setup_type": t, "start_date": g["date"].iat[a], "end_date": g["date"].iat[b],
                     "outcome": None if out is None else round(out, 1)})
    return pd.DataFrame(rows)
