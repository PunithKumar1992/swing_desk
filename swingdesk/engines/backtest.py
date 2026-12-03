"""Backtester (Part 7.3) over stored screen_results: point-in-time signals, next-day entries,
stop / trailing EMA / time stop / R-target exits, costs and cap-bucket slippage."""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime

import duckdb
import numpy as np
import pandas as pd

from ..core import config, db


@dataclass
class BTParams:
    screen_id: str = "S7"
    start: date | None = None
    end: date | None = None
    entry: str = "next_open"          # next_open | trigger
    trail: str = "ema21"              # none | ema10 | ema21
    time_stop: int = 15
    r_target: float = 3.0
    use_stop: bool = True
    max_open: int = 10
    regime_gate: bool = True
    min_score: float = 0.0
    slippage_mult: float = 1.0
    cost_pct: float | None = None     # round-trip %, default risk.costs.delivery_pct
    risk_per_trade_pct: float = 1.0
    haircut_r: float | None = None    # survivorship haircut per trade (V2 L1); None = config v2.backtest
    exit_mode: str = "v1"             # v1 | ladder (V2 T2)
    extra: dict = field(default_factory=dict)


def _simulate(sym_df: pd.DataFrame, i0: int, pivot: float, stop: float, p: BTParams, slip: float, atr: float) -> dict | None:
    """Walk one trade forward. sym_df rows are trading days for the symbol, i0 = signal row."""
    if i0 + 1 >= len(sym_df):
        return None
    o, h, l, c = (sym_df[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    trail = sym_df[p.trail].to_numpy(float) if p.trail in sym_df else None
    t = i0 + 1
    if p.entry == "order_plan":  # V2 E4: buy-stop above the signal-day high with a price cap; stop at the signal-day low
        trig = h[i0] + float(config.get("v2.entry.tick", 0.05))
        cap = trig * (1 + float(config.get("v2.entry.order_cap_pct", 1.0)) / 100)
        if o[t] > cap or h[t] < trig:
            return None
        entry = max(o[t], trig) * (1 + slip)
        stop = l[i0] - float(p.extra.get("stop_atr_buf", 0.0)) * (atr if atr and not np.isnan(atr) else 0.0)
    elif p.entry == "trigger":
        if not (pivot and h[t] >= pivot):
            return None
        entry = max(o[t], pivot) * (1 + slip)
    else:
        entry = o[t] * (1 + slip)
    if not stop or stop >= entry or np.isnan(stop):
        stop = entry - float(config.get("risk.atr_stop_mult", 1.5)) * (atr if atr and not np.isnan(atr) else entry * 0.05)
    R = entry - stop
    if R <= 0:
        return None
    if p.exit_mode == "ladder":
        return _ladder(sym_df, t, entry, stop, R, p, slip)
    target = entry + p.r_target * R if p.r_target else np.inf
    exit_px, reason, k = None, None, t
    for k in range(t, len(sym_df)):
        if p.use_stop and l[k] <= stop:
            exit_px, reason = min(o[k], stop) if k > t else stop, "stop"
            break
        if h[k] >= target:
            exit_px, reason = max(o[k], target) if k > t else target, "target"
            break
        if trail is not None and p.trail != "none" and k > t and c[k] < trail[k]:
            exit_px, reason = c[k], f"trail {p.trail}"
            break
        if p.time_stop and k - t + 1 >= p.time_stop:
            exit_px, reason = c[k], "time"
            break
    if exit_px is None:
        exit_px, reason = c[-1], "open (end of data)"
    exit_px *= (1 - slip)
    cost = (config.get("risk.costs.delivery_pct", 0.25) if p.cost_pct is None else p.cost_pct) / 100 * entry
    haircut = config.get("v2.backtest.survivorship_haircut_r", 0.0) if p.haircut_r is None else p.haircut_r
    r_mult = (exit_px - entry - cost) / R - float(haircut or 0.0)
    seg = sym_df.iloc[t:k + 1]
    return {"entry_date": sym_df["date"].iloc[t], "exit_date": sym_df["date"].iloc[k], "entry": entry,
            "exit": exit_px, "stop": stop, "r_multiple": r_mult, "pnl_pct": (exit_px - cost) / entry * 100 - 100,
            "exit_reason": reason, "bars": k - t + 1,
            "mae_pct": (seg["l"].min() / entry - 1) * 100, "mfe_pct": (seg["h"].max() / entry - 1) * 100}


def _ladder(sym_df: pd.DataFrame, t: int, entry: float, stop: float, R: float, p: BTParams, slip: float) -> dict:
    """V2 T2 exit ladder on daily bars: tighten to entry-day low, breakeven at +7.5%, trail SMA20 on closes,
    SMA10 when stretched, sell 60% at the exit zone, exit the rest at the cap. Stop is checked first (pessimistic)."""
    V = lambda k, d=None: config.get(f"v2.manage.{k}", d)  # noqa: E731
    o, h, l, c = (sym_df[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    s10 = pd.Series(c).rolling(int(V("trail_ma_stretched", 10))).mean().to_numpy()
    s20 = pd.Series(c).rolling(int(V("trail_ma", 20))).mean().to_numpy()
    be = entry * (1 + V("be_trigger_pct", 7.5) / 100)
    tm = float(p.extra.get("target_mult", 1.0))
    lo_z = float(p.extra.get("exit_lo_pct", V("exit_zone_default", [40, 50])[0])) * tm / 100
    cap_g = float(p.extra.get("cap_gain_pct", V("cap_gain_pct", 50))) * tm / 100
    buf = V("trail_buffer_pct", 0.5) / 100
    stretch_ext, stretch_gain = V("stretch_ext_pct", 20) / 100, V("stretch_gain_pct", 30) / 100
    part = V("partial_sell_pct", 60) / 100
    time_stop = int(p.extra.get("time_stop_days", V("time_stop_days", 0)) or 0)
    rung, sold, realised = 0, 0.0, 0.0
    exit_px, reason, k = None, None, t
    for k in range(t, len(sym_df)):
        if l[k] <= stop:  # stop first
            px = min(o[k], stop) if k > t else stop
            realised += (1 - sold) * px
            exit_px, reason = px, ("stop" if rung < 1 else "breakeven/trail stop")
            break
        if k == t and l[t] > stop and (entry - l[t]) / entry <= V("stop_max_pct", 5.0) / 100:
            stop = max(stop, l[t])  # TIGHTEN_TO_LOD after the entry day closes
        if rung < 1 and h[k] >= be:
            stop, rung = max(stop, entry), 1
        gain_h = h[k] / entry - 1
        if sold == 0 and gain_h >= lo_z:  # sell into strength
            realised += part * max(o[k], entry * (1 + lo_z))
            sold = part
        if gain_h >= cap_g:  # cap: exit the rest
            px = max(o[k], entry * (1 + cap_g))
            realised += (1 - sold) * px
            exit_px, reason = px, "cap reached"
            break
        if rung >= 1 and k > t:
            stretched = (c[k] / s20[k] - 1 >= stretch_ext) or (c[k] / entry - 1 >= stretch_gain) or sold > 0
            ma = s10[k] if stretched else s20[k]
            if not np.isnan(ma) and c[k] < ma * (1 - buf):
                realised += (1 - sold) * c[k]
                exit_px, reason = c[k], f"close below SMA{10 if stretched else 20}"
                break
        if time_stop and k - t + 1 >= time_stop and c[k] / entry - 1 < 0.05:
            realised += (1 - sold) * c[k]
            exit_px, reason = c[k], "time stop"
            break
    if exit_px is None:
        realised += (1 - sold) * c[-1]
        exit_px, reason = c[-1], "open (end of data)"
    avg_exit = realised * (1 - slip)
    cost = (config.get("risk.costs.delivery_pct", 0.25) if p.cost_pct is None else p.cost_pct) / 100 * entry
    haircut = config.get("v2.backtest.survivorship_haircut_r", 0.0) if p.haircut_r is None else p.haircut_r
    seg = sym_df.iloc[t:k + 1]
    return {"entry_date": sym_df["date"].iloc[t], "exit_date": sym_df["date"].iloc[k], "entry": entry, "exit": avg_exit,
            "stop": stop, "r_multiple": (avg_exit - entry - cost) / R - float(haircut or 0.0),
            "pnl_pct": (avg_exit - cost) / entry * 100 - 100, "exit_reason": reason, "bars": k - t + 1,
            "mae_pct": (seg["l"].min() / entry - 1) * 100, "mfe_pct": (seg["h"].max() / entry - 1) * 100}


def run(con: duckdb.DuckDBPyConnection, p: BTParams) -> dict:
    from .scoring import gate
    from .screeners import BY_ID

    sig = con.execute("""
        SELECT s.date, s.symbol, s.score, s.setup, s.pivot, s.stop, r.rs_rating, g.state AS regime,
               coalesce(u.sector, 'Unmapped') sector, coalesce(u.cap_bucket, 'micro') cap_bucket
        FROM screen_results s LEFT JOIN rs_daily r USING (symbol, date) LEFT JOIN regime g USING (date)
        LEFT JOIN universe u USING (symbol)
        WHERE s.screen_id = ? AND (? IS NULL OR s.date >= ?) AND (? IS NULL OR s.date <= ?) AND s.score >= ?
        ORDER BY s.date, s.score DESC""", [p.screen_id, p.start, p.start, p.end, p.end, p.min_score]).df()
    rng = con.execute("SELECT min(date), max(date) FROM screen_results WHERE screen_id = ?", [p.screen_id]).fetchall()[0]
    base = {"params": asdict(p), "range": [str(rng[0]), str(rng[1])], "trades": pd.DataFrame(), "stats": {},
            "equity": pd.DataFrame(), "breakdowns": {}, "calibration": {}}
    if sig.empty:
        return base
    sc = BY_ID[p.screen_id]
    if p.regime_gate:
        keep = pd.Series(False, index=sig.index)
        for st, idx in sig.groupby(sig["regime"].fillna("GREEN")).groups.items():
            sub = sig.loc[idx]
            keep.loc[idx] = gate(sub, st, pd.Series(sc.kind, index=sub.index), pd.Series(sc.side, index=sub.index))
        sig = sig[keep]
    if sig.empty:
        return base
    syms = sorted(sig["symbol"].unique())
    px = con.execute("""SELECT a.symbol, a.date, a.o, a.h, a.l, a.c, i.ema10, i.ema21, i.atr14
                        FROM prices_adj a JOIN indicators i USING (symbol, date)
                        WHERE list_contains(?, a.symbol) AND a.date >= ? ORDER BY a.symbol, a.date""",
                     [syms, sig["date"].min()]).df()
    by_sym = {s: g.reset_index(drop=True) for s, g in px.groupby("symbol", sort=False)}
    slip_tab = config.get("backtest.slippage_pct")
    cands = []
    for r in sig.itertuples():
        g = by_sym.get(r.symbol)
        if g is None:
            continue
        pos = np.searchsorted(g["date"].to_numpy(), np.datetime64(pd.Timestamp(r.date)))
        if pos >= len(g) or g["date"].iloc[pos] != pd.Timestamp(r.date):
            continue
        slip = slip_tab.get(r.cap_bucket, 0.3) / 100 * p.slippage_mult
        t = _simulate(g, int(pos), r.pivot, r.stop, p, slip, g["atr14"].iloc[pos])
        if t:
            t.update(symbol=r.symbol, signal_date=r.date, regime=r.regime, sector=r.sector, cap_bucket=r.cap_bucket, score=r.score,
                     setup=r.setup)
            cands.append(t)
    if not cands:
        return base
    C = pd.DataFrame(cands).sort_values(["entry_date", "score"], ascending=[True, False])
    taken, open_ = [], []
    for t in C.itertuples():
        open_ = [x for x in open_ if x[1] >= t.entry_date]  # a slot frees the day after its exit
        if len(open_) >= p.max_open or any(x[0] == t.symbol for x in open_):
            continue
        open_.append((t.symbol, t.exit_date))
        taken.append(t._asdict())
    T = pd.DataFrame(taken).drop(columns=["Index"], errors="ignore")
    stats, eq = _stats(T, p.risk_per_trade_pct)
    br = {k: _group_stats(T, k) for k in ("regime", "sector", "cap_bucket", "exit_reason")}
    # Calibrate on every simulated signal, not only those that fit max_open: the capacity filter keeps the top scores on busy days.
    base.update(trades=T, stats=stats, equity=eq, breakdowns=br, calibration=score_calibration(C))
    return base


def score_calibration(T: pd.DataFrame, bins: int = 5, min_trades: int = 50, n_boot: int = 1000) -> dict:
    """Does a higher setup score lead to better trades? Splits trades into equal-count score bands (lowest first)
    and reports expectancy with a 90% bootstrap CI per band, plus two Spearman rank correlations:
    trade-level (score vs R) and band-level (band order vs band expectancy).
    Verdict: PREDICTIVE when band expectancy rises with score (band rho >= 0.7, top band beats bottom) and the trade-level
    rho is significantly positive; INVERTED for the mirror case; NOT PREDICTIVE otherwise; INSUFFICIENT below `min_trades`
    or with too few distinct scores."""
    out = {"verdict": "INSUFFICIENT", "n": int(len(T)), "bins": bins, "table": pd.DataFrame(),
           "rho_trades": None, "rho_bands": None, "spread_r": None}
    if T.empty or "score" not in T or "r_multiple" not in T:
        return out
    D = T[["score", "r_multiple"]].dropna()
    out["n"] = int(len(D))
    if len(D) < min_trades or D["score"].nunique() < bins:
        return out
    # Rank first so tied scores still split into equal-count bands; band 1 = lowest scores.
    D = D.assign(band=pd.qcut(D["score"].rank(method="first"), bins, labels=False) + 1)
    rng = np.random.default_rng(0)
    rows = []
    for b, g in D.groupby("band"):
        r = g["r_multiple"].to_numpy(float)
        boot = rng.choice(r, size=(n_boot, len(r)), replace=True).mean(axis=1)
        rows.append({"band": int(b), "score_lo": round(g["score"].min(), 1), "score_hi": round(g["score"].max(), 1),
                     "trades": len(r), "win_rate": round((r > 0).mean() * 100, 1), "expectancy_r": round(r.mean(), 3),
                     "ci_lo": round(float(np.percentile(boot, 5)), 3), "ci_hi": round(float(np.percentile(boot, 95)), 3),
                     "total_r": round(r.sum(), 2)})
    tab = pd.DataFrame(rows)
    rho_t = D["score"].rank().corr(D["r_multiple"].rank())
    rho_b = tab["band"].corr(tab["expectancy_r"].rank())
    spread = tab["expectancy_r"].iloc[-1] - tab["expectancy_r"].iloc[0]
    # Large-sample test of Spearman rho = 0 (one-sided ~95%): |rho| * sqrt(n - 1) > 1.645.
    # Repeat signals on the same stock are not independent, so treat this as a floor, not proof.
    rho_crit = 1.645 / np.sqrt(len(D) - 1)
    if rho_b >= 0.7 and spread > 0 and rho_t > rho_crit:
        verdict = "PREDICTIVE"
    elif rho_b <= -0.7 and spread < 0 and rho_t < -rho_crit:
        verdict = "INVERTED"
    else:
        verdict = "NOT PREDICTIVE"

    def num(v):  # constant columns give a NaN correlation
        return None if pd.isna(v) else round(float(v), 3)

    out.update(verdict=verdict, table=tab, rho_trades=num(rho_t), rho_bands=num(rho_b), spread_r=num(spread),
               rho_crit=round(float(rho_crit), 3))
    return out


def _stats(T: pd.DataFrame, risk_pct: float) -> tuple[dict, pd.DataFrame]:
    r = T["r_multiple"]
    wins, losses = r[r > 0], r[r <= 0]
    T = T.sort_values("exit_date")
    eq = (1 + T["r_multiple"] * risk_pct / 100).cumprod()
    dd = (eq / eq.cummax() - 1).min() * 100
    days = max((pd.Timestamp(T["exit_date"].max()) - pd.Timestamp(T["entry_date"].min())).days, 1)
    cagr = (eq.iloc[-1] ** (365 / days) - 1) * 100 if len(eq) else 0
    stats = {"trades": int(len(r)), "win_rate": round(len(wins) / len(r) * 100, 1) if len(r) else 0,
             "avg_win_r": round(wins.mean(), 2) if len(wins) else 0, "avg_loss_r": round(losses.mean(), 2) if len(losses) else 0,
             "expectancy_r": round(r.mean(), 3), "profit_factor": round(wins.sum() / -losses.sum(), 2) if losses.sum() < 0 else None,
             "max_drawdown_pct": round(dd, 2), "cagr_pct": round(cagr, 2), "avg_bars": round(T["bars"].mean(), 1),
             "total_r": round(r.sum(), 2)}
    return stats, pd.DataFrame({"date": T["exit_date"].to_numpy(), "equity": eq.to_numpy()})


def _group_stats(T: pd.DataFrame, col: str) -> pd.DataFrame:
    g = T.groupby(col)["r_multiple"]
    out = pd.DataFrame({"trades": g.size(), "win_rate": g.apply(lambda x: (x > 0).mean() * 100).round(1),
                        "expectancy_r": g.mean().round(2), "total_r": g.sum().round(2)})
    return out.reset_index().sort_values("trades", ascending=False)


def save(result: dict, setup_type: str | None = None) -> str:
    """Store a backtest run and its trades. Column lists are explicit, so V2's extra columns (exit_mode, haircut, MAE/MFE,
    setup_type) are filled and older rows stay valid."""
    run_id = f"bt-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    prm = result["params"]
    haircut = prm.get("haircut_r")
    if haircut is None:
        haircut = config.get("v2.backtest.survivorship_haircut_r", 0.0)
    ucon = db.user_conn()
    try:
        ucon.execute("INSERT INTO backtest_runs (run_id, screen_id, params_json, started, stats_json, exit_mode, survivorship_haircut_r) "
                     "VALUES (?,?,?,?,?,?,?)",
                     (run_id, prm.get("screen_id"), json.dumps(prm, default=str), datetime.now().isoformat(timespec="seconds"),
                      json.dumps(result.get("stats", {}), default=str), prm.get("exit_mode", "v1"), float(haircut or 0.0)))
        T = result["trades"]
        if not T.empty:
            R = T.assign(run_id=run_id)
            for c in ("regime", "sector", "cap_bucket", "mae_pct", "mfe_pct", "speed_tag"):
                if c not in R:
                    R[c] = None
            R["setup_type"] = R["setup"] if "setup" in R else setup_type
            cols = ["run_id", "symbol", "entry_date", "exit_date", "entry", "exit", "stop", "r_multiple", "pnl_pct", "exit_reason",
                    "regime", "sector", "cap_bucket", "mae_pct", "mfe_pct", "setup_type", "speed_tag"]
            R = R.astype({"entry_date": str, "exit_date": str})

            def py(v):  # sqlite3 rejects numpy ints and pandas NA
                return None if v is None or (not isinstance(v, str) and pd.isna(v)) else (v.item() if hasattr(v, "item") else v)

            ucon.executemany(f"INSERT INTO backtest_trades ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                             [tuple(py(v) for v in row) for row in R[cols].itertuples(index=False)])
        ucon.commit()
    finally:
        ucon.close()
    return run_id
