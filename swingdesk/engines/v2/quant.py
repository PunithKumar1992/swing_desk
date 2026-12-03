"""V2 quant layer (Part 4.8): X1 MAE/MFE analysis, X2 expected value + evidence sizing (edge_stats), X5 factor baseline,
X9 walk-forward with plateau check, X11 Monte Carlo of trade sequences. Every statistic carries its sample size."""
from __future__ import annotations

import json
import uuid
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from ...core import config, db
from .. import backtest

STATE_MAP = {"GREEN": "GREEN", "YELLOW": "AMBER", "ORANGE": "AMBER", "RED": "RED"}
EDGE_SETUPS = {"S17": "TIGHT", "S18": "RECLAIM/RETEST", "S19": "WEAK-MKT REVERSAL"}


def Q(k, d=None):
    return config.get_v2(f"quant.{k}", d)


# ------------------------------------------------------------------ X2 expected value and sizing
def edge_row(r: np.ndarray, rng: np.random.Generator | None = None) -> dict:
    """Win rate, payoff, expectancy with a 90% bootstrap CI, shrinkage toward the prior, Kelly cap, edge multiplier."""
    n = len(r)
    if n == 0:
        return {"n": 0}
    rng = rng or np.random.default_rng(7)
    w, lo = r[r > 0], r[r <= 0]
    p = len(w) / n
    W = w.mean() if len(w) else 0.0
    L = -lo.mean() if len(lo) else 0.0
    exp = p * W - (1 - p) * L
    B = int(Q("bootstrap_resamples", 2000))
    boots = rng.choice(r, size=(B, n), replace=True).mean(1) if n >= 5 else np.array([exp])
    ci_lo, ci_hi = np.percentile(boots, [5, 95])
    k = 30
    shrunk = (n * exp + k * Q("prior_expectancy_r", 0.0)) / (n + k)
    kelly = p - (1 - p) / (W / L) if W > 0 and L > 0 else None
    min_n = int(Q("min_n", 30))
    if n < min_n:
        mult = 1.0
    elif shrunk <= 0:
        mult = 0.0
    elif n >= 100 and ci_lo > 0:
        mult = min(float(Q("max_edge_mult", 1.25)), 1 + shrunk)
    else:
        mult = 1.0
    return {"n": n, "win_rate": round(p * 100, 1), "avg_win_r": round(W, 3), "avg_loss_r": round(L, 3), "expectancy_r": round(exp, 3),
            "ci_lo": round(float(ci_lo), 3), "ci_hi": round(float(ci_hi), 3), "shrunk_expectancy": round(shrunk, 3),
            "kelly_cap": None if kelly is None else round(Q("kelly_fraction", 0.25) * kelly, 3), "edge_mult": mult}


def setup_trades(con: duckdb.DuckDBPyConnection, screen_id: str, exit_mode: str = "ladder") -> pd.DataFrame:
    """Order-plan backtest of a V2 setup over its stored (replayed) history, tagged with the market gate state."""
    res = backtest.run(con, backtest.BTParams(screen_id=screen_id, entry="order_plan", exit_mode=exit_mode, trail="ema21",
                                              time_stop=0, r_target=0, max_open=100000, regime_gate=False))
    T = res["trades"]
    if T.empty:
        return T
    g = con.execute("SELECT date, final_state FROM market_gate").df()
    T["signal_date"] = pd.to_datetime(T["signal_date"])
    T = T.merge(g.rename(columns={"date": "signal_date", "final_state": "gate_state"}), on="signal_date", how="left")
    T["gate_state"] = T["gate_state"].fillna(T["regime"].map(STATE_MAP))
    return T


def compute_edge(con: duckdb.DuckDBPyConnection) -> int:
    rows = []
    rng = np.random.default_rng(11)
    asof = con.execute("SELECT max(date) FROM market_gate").fetchall()[0][0]
    for sid, name in EDGE_SETUPS.items():
        T = setup_trades(con, sid)
        if T.empty:
            continue
        for setup_key in ({"S17": ["TIGHT"], "S18": ["RECLAIM20", "RETEST"], "S19": ["WEAK-MKT REVERSAL"]}[sid]):
            # S18 holds two different setups: score each on its own trades (the screen row's `setup` names it)
            Ts = T[T["setup"] == setup_key] if sid == "S18" and "setup" in T else T
            if Ts.empty:
                continue
            for st, g in [("ALL", Ts)] + list(Ts.groupby("gate_state")):
                rows.append({"setup": setup_key, "market_state": st, **edge_row(g["r_multiple"].to_numpy(float), rng),
                             "asof": asof, "updated_at": datetime.now()})
    if not rows:
        return 0
    df = pd.DataFrame(rows)
    con.execute("DELETE FROM edge_stats")
    con.register("_e", df)
    con.execute("INSERT INTO edge_stats BY NAME SELECT * FROM _e")
    con.unregister("_e")
    return len(df)


# ------------------------------------------------------------------ X5 factor baseline
def factors_for(con: duckdb.DuckDBPyConnection, d) -> pd.DataFrame:
    """Cross-sectional factor z-scores among liquid stocks on date d (winsorised at ±3)."""
    px = con.execute("""
        SELECT a.symbol, a.date, a.c, a.v, a.prev_c, i.liquid, u.sector FROM prices_adj a JOIN indicators i USING (symbol, date)
        LEFT JOIN universe u USING (symbol)
        WHERE a.date <= ? AND a.date >= ? - INTERVAL 200 DAY
          AND a.symbol IN (SELECT symbol FROM indicators WHERE date = ? AND liquid) ORDER BY a.symbol, a.date""", [d, d, d]).df()
    if px.empty:
        return px
    idx = con.execute("SELECT date, close FROM index_prices WHERE index_name = ? AND date <= ? AND date >= ? - INTERVAL 200 DAY",
                      [config.get("benchmark", "NIFTY 500"), d, d]).df().set_index("date")["close"].pct_change()
    sec = con.execute("SELECT sector, ret_63d FROM sector_daily WHERE date = ?", [d]).df().set_index("sector")["ret_63d"]
    rows = []
    for sym, g in px.groupby("symbol", sort=False):
        if len(g) < 127:
            continue
        c = g["c"].to_numpy(float)
        r = g["c"].pct_change().to_numpy()
        mom = c[-22] / c[-127] - 1
        rr = pd.Series(r[-126:], index=g["date"].iloc[-126:])
        ix = idx.reindex(rr.index)
        ok = rr.notna() & ix.notna()
        resid = np.nan
        if ok.sum() > 60:
            b = np.polyfit(ix[ok], rr[ok], 1)
            resid = float((rr[ok] - (b[0] * ix[ok] + b[1])).sum())
        r63 = c[-1] / c[-64] - 1
        sd = np.nanstd(r[-63:]) * np.sqrt(63)
        up = g["v"].iloc[-50:][g["c"].diff().iloc[-50:] > 0].sum()
        dn = g["v"].iloc[-50:][g["c"].diff().iloc[-50:] < 0].sum()
        rows.append({"symbol": sym, "date": pd.Timestamp(d), "mom_6_1": mom, "resid_mom": resid, "ret_per_vol": r63 / sd if sd > 0 else np.nan,
                     "rs_sector": r63 * 100 - float(sec.get(g["sector"].iat[-1], np.nan)) if g["sector"].iat[-1] in sec else np.nan,
                     "accum": (up - dn) / (up + dn) if up + dn > 0 else np.nan})
    F = pd.DataFrame(rows)
    if F.empty:
        return F
    w = {"mom_6_1": 0.30, "resid_mom": 0.25, "ret_per_vol": 0.20, "rs_sector": 0.15, "accum": 0.10}
    z = sum(w[k] * ((F[k] - F[k].mean()) / F[k].std()).clip(-3, 3).fillna(0) for k in w)
    F["z_composite"] = z.round(3)
    F["decile"] = (10 - pd.qcut(F["z_composite"].rank(method="first"), 10, labels=False)).astype(int)
    return F


def compute_factors(con: duckdb.DuckDBPyConnection) -> int:
    d = con.execute("SELECT max(date) FROM indicators").fetchall()[0][0]
    F = factors_for(con, d)
    if F.empty:
        return 0
    F["updated_at"] = datetime.now()
    return db.replace_dates(con, "factor_scores", F)


def factor_baseline(con: duckdb.DuckDBPyConnection, sample_every: int = 10, sessions: int = 500, horizon: int = 20) -> pd.DataFrame:
    """Forward 20-session return and hit rate: mentor-valid setups vs top-decile factor stocks vs both vs all eligible."""
    dates = [r[0] for r in con.execute("SELECT DISTINCT date FROM indicators ORDER BY 1 DESC LIMIT ?", [sessions + horizon]).fetchall()]
    dates = sorted(dates[horizon:])[::sample_every]
    fwd = con.execute(f"""SELECT symbol, date, lead(c, {horizon}) OVER (PARTITION BY symbol ORDER BY date) / c - 1 AS fwd
                          FROM prices_adj WHERE date >= ?""", [dates[0]]).df() if dates else pd.DataFrame()
    mentor = con.execute("SELECT DISTINCT symbol, date FROM screen_results WHERE screen_id IN ('S17','S18') AND date >= ?", [dates[0]]).df() if dates else pd.DataFrame()
    groups = {"mentor setups": [], "top-decile factor": [], "both": [], "all eligible": []}
    for d in dates:
        F = factors_for(con, d)
        if F.empty:
            continue
        f = fwd[fwd["date"] == pd.Timestamp(d)].set_index("symbol")["fwd"]
        elig = F["symbol"]
        top = set(F.loc[F["decile"] == 1, "symbol"])
        men = set(mentor.loc[mentor["date"] == pd.Timestamp(d), "symbol"])
        groups["all eligible"] += f.reindex(elig).dropna().tolist()
        groups["top-decile factor"] += f.reindex(list(top)).dropna().tolist()
        groups["mentor setups"] += f.reindex(list(men)).dropna().tolist()
        groups["both"] += f.reindex(list(top & men)).dropna().tolist()
    rows = []
    for k, v in groups.items():
        a = np.array(v)
        rows.append({"group": k, "n": len(a), "avg_fwd_20d_pct": round(a.mean() * 100, 2) if len(a) else None,
                     "hit_rate_pct": round((a > 0).mean() * 100, 1) if len(a) else None})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ X1 MAE / MFE
def mae_mfe_analysis(T: pd.DataFrame) -> dict:
    """Stop-efficiency curve and exit-zone percentiles from backtest trades (needs mae_pct, mfe_pct, r_multiple, pnl_pct)."""
    if T.empty or "mae_pct" not in T:
        return {}
    win = T[T["r_multiple"] > 0]
    curve = []
    for s in np.arange(1.0, 6.01, 0.5):
        keep = (win["mae_pct"] > -s).mean() * 100 if len(win) else np.nan
        pnl = np.where(T["mae_pct"] <= -s, -s, T["pnl_pct"])
        curve.append({"stop_pct": s, "winners_kept_pct": round(keep, 1), "expectancy_pct": round(float(np.mean(pnl)), 3)})
    C = pd.DataFrame(curve)
    ok = C[C["winners_kept_pct"] >= Q("winner_keep", 0.8) * 100]
    rec = float(ok["stop_pct"].min()) if not ok.empty else None
    zones = {}
    if len(win):
        for key, g in [("all", win)] + list(win.groupby(win.get("gate_state", pd.Series("all", index=win.index)).fillna("all"))):
            zones[key] = {f"p{p}": round(float(np.percentile(g["mfe_pct"], p)), 1) for p in (25, 50, 75, 90)} | {"n": len(g)}
    return {"curve": C, "recommended_stop_pct": rec, "exit_zones": zones, "n": len(T)}


# ------------------------------------------------------------------ X9 walk-forward
def walk_forward(con: duckdb.DuckDBPyConnection, train_m: int | None = None, test_m: int | None = None) -> dict:
    """Simulate every tight-setup signal once (order plan + ladder), then pick (min_tightness, max stop %) on each training
    window and measure it on the next test window. ROBUST when >= 60% of windows test positive and the best cell is a plateau."""
    train_m = train_m or int(Q("wf_train_months", 12))
    test_m = test_m or int(Q("wf_test_months", 3))
    sig = con.execute("""SELECT symbol, date, tightness_score, stop_pct, grade, late_flag, rest_ok FROM setup_signals
                         WHERE setup_type = 'TIGHT' AND tightness_score >= 55 AND grade IN ('A','B')""").df()
    if len(sig) < 50:
        return {"verdict": "INSUFFICIENT", "n_signals": len(sig)}
    px = con.execute("""SELECT a.symbol, a.date, a.o, a.h, a.l, a.c, i.ema21, i.ema10, i.atr14 FROM prices_adj a JOIN indicators i USING (symbol, date)
                        WHERE list_contains(?, a.symbol) AND a.date >= ? ORDER BY a.symbol, a.date""",
                     [sorted(sig["symbol"].unique()), sig["date"].min()]).df()
    by = {s: g.reset_index(drop=True) for s, g in px.groupby("symbol", sort=False)}
    p = backtest.BTParams(entry="order_plan", exit_mode="ladder", max_open=10**6)
    out = []
    for r in sig.itertuples():
        g = by.get(r.symbol)
        if g is None:
            continue
        pos = np.searchsorted(g["date"].to_numpy(), np.datetime64(pd.Timestamp(r.date)))
        if pos >= len(g) or g["date"].iat[pos] != pd.Timestamp(r.date):
            continue
        t = backtest._simulate(g, int(pos), None, None, p, 0.002, g["atr14"].iat[pos])
        if t:
            out.append({"date": pd.Timestamp(r.date), "tight": r.tightness_score, "stop": r.stop_pct, "late": r.late_flag,
                        "rest": r.rest_ok, "r": t["r_multiple"]})
    S = pd.DataFrame(out)
    if len(S) < 50:
        return {"verdict": "INSUFFICIENT", "n_signals": len(S)}
    grid_t = config.get_v2("quant.wf_grid_tightness", [60, 65, 70, 75, 80, 85])
    grid_s = config.get_v2("quant.wf_grid_stop", [2.5, 3.0, 3.5, 4.0, 5.0])

    def ev(df, t_, s_):
        x = df[(df["tight"] >= t_) & (df["stop"] <= s_) & df["late"].isna() & df["rest"]]["r"]
        return len(x), (x.mean() if len(x) else np.nan)

    start, end = S["date"].min(), S["date"].max()
    windows, w0 = [], start
    while w0 + pd.DateOffset(months=train_m + test_m) <= end + pd.DateOffset(days=1):
        tr_end = w0 + pd.DateOffset(months=train_m)
        te_end = tr_end + pd.DateOffset(months=test_m)
        tr, te = S[(S["date"] >= w0) & (S["date"] < tr_end)], S[(S["date"] >= tr_end) & (S["date"] < te_end)]
        cells = {(a, b): ev(tr, a, b) for a in grid_t for b in grid_s}
        valid = {k: v for k, v in cells.items() if v[0] >= 10 and not np.isnan(v[1])}
        if valid:
            best = max(valid, key=lambda k: valid[k][1])
            n_te, e_te = ev(te, *best)
            ia, ib = grid_t.index(best[0]), grid_s.index(best[1])
            neigh = [cells[(grid_t[i], grid_s[j])][1] for i in (ia - 1, ia, ia + 1) for j in (ib - 1, ib, ib + 1)
                     if 0 <= i < len(grid_t) and 0 <= j < len(grid_s) and (i, j) != (ia, ib)]
            neigh = [x for x in neigh if not np.isnan(x)]
            plateau = (np.mean([x >= 0.8 * valid[best][1] for x in neigh]) if neigh and valid[best][1] > 0 else 0)
            windows.append({"window_id": len(windows) + 1, "train_start": w0.date(), "train_end": tr_end.date(), "test_start": tr_end.date(),
                            "test_end": te_end.date(), "params_json": json.dumps({"min_tightness": best[0], "stop_max_pct": best[1]}),
                            "n_train": valid[best][0], "n_test": n_te, "exp_train": round(valid[best][1], 3),
                            "exp_test": None if np.isnan(e_te) else round(e_te, 3), "plateau": round(plateau, 2)})
        w0 = w0 + pd.DateOffset(months=test_m)
    W = pd.DataFrame(windows)
    if W.empty:
        return {"verdict": "INSUFFICIENT", "n_signals": len(S)}
    pos_share = (W["exp_test"].fillna(-1) > 0).mean()
    plat = W["plateau"].median()
    verdict = "ROBUST" if pos_share >= 0.6 and plat >= 0.6 else "FRAGILE"
    heat = pd.DataFrame([[ev(S, a, b)[1] for b in grid_s] for a in grid_t], index=grid_t, columns=grid_s)
    run_id = f"wf-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    ucon = db.user_conn()
    try:
        for r in W.itertuples():
            ucon.execute("INSERT INTO wf_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                         (run_id, r.window_id, str(r.train_start), str(r.train_end), str(r.test_start), str(r.test_end), r.params_json,
                          int(r.n_train), int(r.n_test), r.exp_train, r.exp_test, datetime.now().isoformat()))
        ucon.commit()
    finally:
        ucon.close()
    return {"verdict": verdict, "windows": W, "share_positive": round(pos_share * 100, 1), "median_plateau": plat, "heatmap": heat,
            "n_signals": len(S), "run_id": run_id}


# ------------------------------------------------------------------ X11 Monte Carlo
def monte_carlo(r: np.ndarray, risk_pct: float | None = None, paths: int | None = None, trades: int | None = None,
                block: int | None = None, streak_rule: bool = False, seed: int = 3) -> dict:
    """Resample R-multiples into equity paths. Optionally apply the halve-after-4-losses rule."""
    r = np.asarray(r, float)
    r = r[~np.isnan(r)]
    if len(r) < 10:
        return {"n": len(r)}
    risk = (risk_pct if risk_pct is not None else float(config.get("risk.base_risk_pct"))) / 100
    P, N = paths or int(Q("mc_paths", 5000)), trades or int(Q("mc_trades", 100))
    b = max(1, block or int(Q("mc_block", 1)))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max(1, len(r) - b + 1), size=(P, int(np.ceil(N / b))))
    seq = np.concatenate([r[starts + k][:, :, None] for k in range(b)], axis=2).reshape(P, -1)[:, :N] if b > 1 else rng.choice(r, size=(P, N))
    eq = np.ones((P, N + 1))
    halve_after = int(config.get_v2("discipline.halve_after", 4))
    for i in range(N):
        mult = np.ones(P)
        if streak_rule and i >= halve_after:
            recent = seq[:, i - halve_after:i]
            mult = np.where((recent < -0.1).all(1), 0.5, 1.0)
        eq[:, i + 1] = eq[:, i] * (1 + seq[:, i] * risk * mult)
    peak = np.maximum.accumulate(eq, axis=1)
    dd = ((eq / peak) - 1).min(1) * 100
    losing = seq < 0
    longest = np.array([max((len(s) for s in "".join("1" if x else "0" for x in row).split("0")), default=0) for row in losing[:2000]])
    fin = eq[:, -1]
    return {"n": len(r), "paths": P, "trades": N, "final_p05": round(float(np.percentile(fin, 5)), 3),
            "final_p50": round(float(np.percentile(fin, 50)), 3), "final_p95": round(float(np.percentile(fin, 95)), 3),
            "dd_p50": round(float(np.percentile(dd, 50)), 1), "dd_p95": round(float(np.percentile(dd, 5)), 1),
            "prob_dd_over_20": round(float((dd <= -20).mean() * 100), 1), "ruin_prob": round(float((eq.min(1) < 0.5).mean() * 100), 2),
            "longest_loss_streak_p95": float(np.percentile(longest, 95)), "streak_rule": streak_rule,
            "sample_paths": eq[:50]}


def save_mc(source: str, res: dict) -> None:
    db.user_exec("INSERT INTO mc_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 [f"mc-{datetime.now():%Y%m%d-%H%M%S}", source, res.get("paths"), res.get("trades"), res.get("dd_p50"), res.get("dd_p95"),
                  res.get("ruin_prob"), res.get("final_p05"), res.get("final_p50"), res.get("final_p95"), res.get("longest_loss_streak_p95"),
                  int(res.get("streak_rule", False)), datetime.now().isoformat()])


# ------------------------------------------------------------------ validation run (persists X1, X9, X11)
VALIDATION_KEYS = {"S17": ["TIGHT"], "S18": ["RECLAIM20", "RETEST"], "S19": ["WEAK-MKT REVERSAL"]}


def run_validation(con: duckdb.DuckDBPyConnection, force: bool = True) -> int:
    """Back-test S17-S19 with the order plan + exit ladder and store everything the Lab shows: a backtest run per screen,
    MAE / MFE per trade (X1), Monte Carlo with and without the streak rule per setup (X11) and one walk-forward run (X9).
    Returns rows written. With force=False it runs only when the last run is older than v2.quant.validation_every_days."""
    every = int(Q("validation_every_days", 7))
    last = con.execute("SELECT value FROM meta WHERE key = 'validation_last'").fetchall()
    if not force and last and (datetime.now() - datetime.fromisoformat(last[0][0])).days < every:
        return 0
    rows = 0
    stamp = datetime.now().isoformat(timespec="seconds")
    for sid, keys in VALIDATION_KEYS.items():
        T = setup_trades(con, sid)
        if T.empty:
            continue
        if "setup" not in T or sid != "S18":
            T["setup"] = keys[0]
        stats = {"n": len(T), "win_rate": round(float((T["r_multiple"] > 0).mean() * 100), 1),
                 "expectancy_r": round(float(T["r_multiple"].mean()), 3), "source": "validation"}
        run_id = backtest.save({"params": {"screen_id": sid, "entry": "order_plan", "exit_mode": "ladder", "source": "validation"},
                                "stats": stats, "trades": T})
        risk = (T["entry"] - T["stop"]) / T["entry"] * 100
        M = pd.DataFrame({"run_id": run_id, "symbol": T["symbol"], "entry_date": T["entry_date"].astype(str),
                          "mae_pct": T["mae_pct"].round(3), "mfe_pct": T["mfe_pct"].round(3),
                          "mae_r": (T["mae_pct"] / risk.where(risk > 0)).round(3), "mfe_r": (T["mfe_pct"] / risk.where(risk > 0)).round(3),
                          "bars_to_mfe": None, "setup": T["setup"], "market_state": T.get("gate_state"), "updated_at": stamp})
        ucon = db.user_conn()
        try:
            ucon.executemany("INSERT INTO mae_mfe VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             [tuple(None if (not isinstance(v, str) and pd.isna(v)) else (v.item() if hasattr(v, "item") else v) for v in r)
                              for r in M.itertuples(index=False)])
            ucon.commit()
        finally:
            ucon.close()
        rows += 1 + len(T) * 2
        for key in keys:
            r = T.loc[T["setup"] == key, "r_multiple"].to_numpy(float)
            if len(r) < 10:
                continue
            for rule in (False, True):
                res = monte_carlo(r, streak_rule=rule)
                if "paths" in res:
                    save_mc(f"validation · {key}", res)
                    rows += 1
    wf = walk_forward(con)
    rows += len(wf.get("windows", [])) if isinstance(wf.get("windows"), pd.DataFrame) else 0
    con.execute("DELETE FROM meta WHERE key = 'validation_last'")
    con.execute("INSERT INTO meta VALUES ('validation_last', ?)", [stamp])
    return rows


def validation_weekly(con: duckdb.DuckDBPyConnection) -> int:
    return run_validation(con, force=False)
