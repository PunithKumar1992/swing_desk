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
    cost_pct: float | None = None     # flat round-trip %; None = charge-by-charge model (engines/costs.py)
    risk_per_trade_pct: float = 1.0
    haircut_r: float | None = None    # survivorship haircut per trade (V2 L1); None = config v2.backtest
    exit_mode: str = "v1"             # v1 | ladder (V2 T2)
    extra: dict = field(default_factory=dict)


def _cost_ps(p: BTParams, entry: float, exit_px: float, R: float) -> float:
    """Round-trip charges per share. Flat % when p.cost_pct is set; otherwise the charge model on a position sized at
    risk_per_trade_pct of risk.capital (so the flat DP charge weighs more on small positions)."""
    if p.cost_pct is not None:
        return p.cost_pct / 100 * entry
    from .costs import per_share
    qty = float(config.get("risk.capital", 1_000_000)) * p.risk_per_trade_pct / 100 / R if R > 0 else 0
    cap_qty = float(config.get("risk.capital", 1_000_000)) * float(config.get("risk.position_cap_pct", 20)) / 100 / entry
    return per_share(entry, exit_px, max(min(qty, cap_qty), 1.0))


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
        max_gap = float(p.extra.get("max_entry_gap_pct", config.get("backtest.max_entry_gap_pct", 1.0))) / 100
        if o[t] > pivot * (1 + max_gap):
            return None  # no fill when the next session gaps beyond the planned chase limit
        entry = max(o[t], pivot) * (1 + slip)
    else:
        max_gap = float(p.extra.get("max_entry_gap_pct", config.get("backtest.max_entry_gap_pct", 1.0))) / 100
        pivot_anchor = float(pivot) if pivot is not None and not np.isnan(pivot) else 0.0
        anchor = max(pivot_anchor, float(c[i0]))
        if anchor > 0 and o[t] > anchor * (1 + max_gap):
            return None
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
            # A stop-market order fills at the open when price gaps below the stop,
            # including on the entry day; otherwise assume the stop price.
            exit_px, reason = min(o[k], stop), "stop"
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
    cost = _cost_ps(p, entry, exit_px, R)
    haircut = config.get("v2.backtest.survivorship_haircut_r", 0.0) if p.haircut_r is None else p.haircut_r
    r_mult = (exit_px - entry - cost) / R - float(haircut or 0.0)
    seg = sym_df.iloc[t:k + 1]
    return {"entry_date": sym_df["date"].iloc[t], "exit_date": sym_df["date"].iloc[k], "entry": entry,
            "exit": exit_px, "stop": stop, "risk_ps": R, "r_multiple": r_mult, "pnl_pct": (exit_px - cost) / entry * 100 - 100,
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
    cost = _cost_ps(p, entry, avg_exit, R)
    haircut = config.get("v2.backtest.survivorship_haircut_r", 0.0) if p.haircut_r is None else p.haircut_r
    seg = sym_df.iloc[t:k + 1]
    return {"entry_date": sym_df["date"].iloc[t], "exit_date": sym_df["date"].iloc[k], "entry": entry, "exit": avg_exit,
            "stop": stop, "risk_ps": R, "r_multiple": (avg_exit - entry - cost) / R - float(haircut or 0.0),
            "pnl_pct": (avg_exit - cost) / entry * 100 - 100, "exit_reason": reason, "bars": k - t + 1,
            "mae_pct": (seg["l"].min() / entry - 1) * 100, "mfe_pct": (seg["h"].max() / entry - 1) * 100}


def run(con: duckdb.DuckDBPyConnection, p: BTParams, diagnostics: bool = True,
        calibrate: bool = True) -> dict:
    from .scoring import gate
    from .screeners import BY_ID

    # Historical turnover buckets use that date's available universe only. Do not
    # derive historical cutoffs from today's index membership or cap buckets.
    sig = con.execute("""
        WITH s AS (SELECT * FROM screen_results
                   WHERE screen_id = ? AND (? IS NULL OR date >= ?) AND (? IS NULL OR date <= ?) AND score >= ?),
        rk AS (SELECT symbol, date,
                      row_number() OVER (PARTITION BY date ORDER BY turnover_sma20 DESC NULLS LAST) AS n,
                      count(*) OVER (PARTITION BY date) AS total_n
               FROM indicators WHERE date IN (SELECT DISTINCT date FROM s))
        SELECT s.date, s.symbol, s.score, s.setup, s.pivot, s.stop, r.rs_rating, g.state AS regime,
               coalesce(u.sector, 'Unmapped') sector,
               CASE WHEN rk.n IS NULL THEN 'micro'
                    WHEN rk.n <= ceil(rk.total_n * 0.20) THEN 'large'
                    WHEN rk.n <= ceil(rk.total_n * 0.40) THEN 'mid'
                    WHEN rk.n <= ceil(rk.total_n * 0.70) THEN 'small' ELSE 'micro' END AS cap_bucket,
               coalesce(u.cap_bucket, 'micro') cap_bucket_now
        FROM s LEFT JOIN rs_daily r USING (symbol, date) LEFT JOIN regime g USING (date)
        LEFT JOIN universe u USING (symbol) LEFT JOIN rk USING (symbol, date)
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
            t.update(symbol=r.symbol, signal_date=r.date, regime=r.regime, sector=r.sector, cap_bucket=r.cap_bucket, cap_bucket_now=r.cap_bucket_now, score=r.score,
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
    stats, eq, br, calibration = {}, pd.DataFrame(), {}, {}
    if diagnostics:
        stats, eq = _stats(T, p.risk_per_trade_pct)
        eq_d = daily_equity(T, by_sym, p.risk_per_trade_pct)
        if not eq_d.empty:  # drawdown on daily marked equity: open trades that fall together show up as one deep dip
            sessions = con.execute("SELECT DISTINCT date FROM prices_raw WHERE date BETWEEN ? AND ? ORDER BY date",
                                   [T["entry_date"].min(), T["exit_date"].max()]).df()
            if not sessions.empty:
                eq_d = sessions.merge(eq_d, on="date", how="left").sort_values("date")
                eq_d["equity"] = eq_d["equity"].ffill().fillna(1.0)
            stats["max_drawdown_closed_pct"] = stats["max_drawdown_pct"]
            stats["max_drawdown_pct"] = round(float((eq_d["equity"] / eq_d["equity"].cummax() - 1).min() * 100), 2)
            daily_prev = np.r_[1.0, eq_d["equity"].to_numpy(float)[:-1]]
            daily_ret = eq_d["equity"].to_numpy(float) / daily_prev - 1
            if len(daily_ret) >= 2 and float(np.std(daily_ret, ddof=1)) > 0:
                stats["daily_sharpe"] = round(float(np.mean(daily_ret) / np.std(daily_ret, ddof=1) * np.sqrt(252)), 2)
            downside_dev = float(np.sqrt(np.mean(np.minimum(daily_ret, 0) ** 2)))
            if downside_dev > 0:
                stats["daily_sortino"] = round(float(np.mean(daily_ret) / downside_dev * np.sqrt(252)), 2)
            stats["portfolio_return_pct"] = round((float(eq_d["equity"].iloc[-1]) - 1) * 100, 2)
            eq = eq_d
        bench_name = str(config.get("benchmark", "NIFTY 500"))
        bench = con.execute("SELECT date, close FROM index_prices WHERE index_name = ? AND date BETWEEN ? AND ? ORDER BY date",
                            [bench_name, T["entry_date"].min(), T["exit_date"].max()]).df()
        if len(bench) >= 2 and float(bench["close"].iloc[0]) > 0:
            stats["benchmark_name"] = bench_name
            stats["benchmark_return_pct"] = round((float(bench["close"].iloc[-1]) / float(bench["close"].iloc[0]) - 1) * 100, 2)
            bench_ret = bench["close"].pct_change().dropna().to_numpy(float)
            if len(bench_ret) >= 2 and float(np.std(bench_ret, ddof=1)) > 0:
                stats["benchmark_daily_sharpe"] = round(float(np.mean(bench_ret) / np.std(bench_ret, ddof=1) * np.sqrt(252)), 2)
            if stats.get("portfolio_return_pct") is not None:
                stats["return_vs_benchmark_pp"] = round(stats["portfolio_return_pct"] - stats["benchmark_return_pct"], 2)
        br = {k: _group_stats(T, k) for k in ("regime", "sector", "cap_bucket", "exit_reason")}
        # Calibrate every signal only for the interactive full-report path.
        calibration = score_calibration(C) if calibrate else {}
    base.update(trades=T, stats=stats, equity=eq, breakdowns=br, calibration=calibration,
                data_limitations={"point_in_time_universe": False,
                                  "delisted_symbol_coverage": False,
                                  "historical_sector_mapping": "current universe mapping",
                                  "historical_size_buckets": "per-date turnover quantiles; proxy for liquidity, not market cap"})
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
    cal_cols = ["score", "r_multiple"] + (["symbol"] if "symbol" in T else [])
    D = T[cal_cols].dropna(subset=["score", "r_multiple"])
    out["n"] = int(len(D))
    if len(D) < min_trades or D["score"].nunique() < bins:
        return out
    # Rank first so tied scores still split into equal-count bands; band 1 = lowest scores.
    D = D.assign(band=pd.qcut(D["score"].rank(method="first"), bins, labels=False) + 1)
    rows = []
    for b, g in D.groupby("band"):
        r = g["r_multiple"].to_numpy(float)
        group = g["symbol"].astype(str).to_numpy() if "symbol" in g else np.arange(len(g)).astype(str)
        tmp = pd.DataFrame({"symbol": group, "r_multiple": r})
        _, _, boot = expectancy_ci(tmp, n_boot=n_boot, seed=0)
        ci_lo = round(float(np.percentile(boot, 5)), 3) if boot is not None else None
        ci_hi = round(float(np.percentile(boot, 95)), 3) if boot is not None else None
        rows.append({"band": int(b), "score_lo": round(g["score"].min(), 1), "score_hi": round(g["score"].max(), 1),
                     "trades": len(r), "win_rate": round((r > 0).mean() * 100, 1), "expectancy_r": round(r.mean(), 3),
                     "ci_lo": ci_lo, "ci_hi": ci_hi,
                     "total_r": round(r.sum(), 2)})
    tab = pd.DataFrame(rows)
    independent = (D.groupby("symbol", as_index=False).agg(score=("score", "mean"), r_multiple=("r_multiple", "mean"))
                   if "symbol" in D else D)
    rho_t = independent["score"].rank().corr(independent["r_multiple"].rank())
    rho_b = tab["band"].corr(tab["expectancy_r"].rank())
    spread = tab["expectancy_r"].iloc[-1] - tab["expectancy_r"].iloc[0]
    # Large-sample test of Spearman rho = 0 (one-sided ~95%): |rho| * sqrt(n - 1) > 1.645.
    # Repeat signals on the same stock are not independent, so treat this as a floor, not proof.
    rho_crit = 1.645 / np.sqrt(max(len(independent) - 1, 1))
    if rho_b >= 0.7 and spread > 0 and rho_t > rho_crit:
        verdict = "PREDICTIVE"
    elif rho_b <= -0.7 and spread < 0 and rho_t < -rho_crit:
        verdict = "INVERTED"
    else:
        verdict = "NOT PREDICTIVE"

    def num(v):  # constant columns give a NaN correlation
        return None if pd.isna(v) else round(float(v), 3)

    out.update(verdict=verdict, table=tab, rho_trades=num(rho_t), rho_bands=num(rho_b), spread_r=num(spread),
               independent_symbols=int(independent.shape[0]),
               rho_crit=round(float(rho_crit), 3))
    return out


def daily_equity(T: pd.DataFrame, by_sym: dict, risk_pct: float) -> pd.DataFrame:
    """Account value marked to market every session: each open trade is valued at the close in R, the exit day books its
    final R. Equity = 1 + sum(R) * risk % (not compounded)."""
    if T.empty or "risk_ps" not in T:
        return pd.DataFrame()
    parts = []
    for t in T.itertuples():
        g = by_sym.get(t.symbol)
        if g is None or not t.risk_ps or t.risk_ps <= 0:
            continue
        seg = g[(g["date"] >= pd.Timestamp(t.entry_date)) & (g["date"] <= pd.Timestamp(t.exit_date))]
        if seg.empty:
            continue
        mark = ((seg["c"] - t.entry) / t.risk_ps).to_numpy(float, copy=True)
        mark[-1] = t.r_multiple
        parts.append(pd.DataFrame({"date": seg["date"].to_numpy(), "d": np.diff(np.r_[0.0, mark])}))
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts).groupby("date")["d"].sum().sort_index()
    return pd.DataFrame({"date": d.index, "equity": 1 + d.cumsum().to_numpy() * risk_pct / 100})


def _stats(T: pd.DataFrame, risk_pct: float) -> tuple[dict, pd.DataFrame]:
    r = T["r_multiple"]
    wins, losses = r[r > 0], r[r <= 0]
    T = T.sort_values("exit_date")
    eq = (1 + T["r_multiple"] * risk_pct / 100).cumprod()
    dd = (eq / eq.cummax() - 1).min() * 100
    days = max((pd.Timestamp(T["exit_date"].max()) - pd.Timestamp(T["entry_date"].min())).days, 1)
    cagr = (eq.iloc[-1] ** (365 / days) - 1) * 100 if len(eq) else 0
    ci_lo, ci_hi, _ = expectancy_ci(T, n_boot=1000, seed=13)
    ordered_r = T.sort_values("entry_date")["r_multiple"].to_numpy(float)
    longest_loss_streak = streak = 0
    for value in ordered_r:
        streak = streak + 1 if value <= 0 else 0
        longest_loss_streak = max(longest_loss_streak, streak)
    stats = {"trades": int(len(r)), "win_rate": round(len(wins) / len(r) * 100, 1) if len(r) else 0,
             "avg_win_r": round(wins.mean(), 2) if len(wins) else 0, "avg_loss_r": round(losses.mean(), 2) if len(losses) else 0,
             "expectancy_r": round(r.mean(), 3), "profit_factor": round(wins.sum() / -losses.sum(), 2) if losses.sum() < 0 else None,
             "expectancy_ci90_cluster_lo": ci_lo, "expectancy_ci90_cluster_hi": ci_hi,
             "max_consecutive_losses": int(longest_loss_streak),
             "max_drawdown_pct": round(dd, 2), "cagr_pct": round(cagr, 2), "avg_bars": round(T["bars"].mean(), 1),
             "total_r": round(r.sum(), 2)}
    return stats, pd.DataFrame({"date": T["exit_date"].to_numpy(), "equity": eq.to_numpy()})


def holdout_test(con: duckdb.DuckDBPyConnection, p: BTParams, fraction: float = 0.20) -> dict:
    """Evaluate the fixed requested settings on the latest chronological slice only."""
    lo, hi = con.execute("SELECT min(date), max(date) FROM screen_results WHERE screen_id = ?", [p.screen_id]).fetchone()
    if lo is None or hi is None or pd.Timestamp(hi) <= pd.Timestamp(lo):
        return {"status": "INSUFFICIENT", "reason": "Not enough stored date history for a chronological holdout."}
    cut = pd.Timestamp(lo) + (pd.Timestamp(hi) - pd.Timestamp(lo)) * (1 - float(fraction))
    holdout_start = cut.date()
    hp = BTParams(**{**asdict(p), "start": holdout_start, "end": hi})
    result = run(con, hp)
    stats = result.get("stats", {})
    n = int(stats.get("trades", 0))
    lo_ci = stats.get("expectancy_ci90_cluster_lo")
    status = "ROBUST" if n >= 20 and stats.get("expectancy_r", 0) > 0 and lo_ci is not None and lo_ci > 0 else (
        "NOT ROBUST" if n >= 20 and stats.get("expectancy_ci90_cluster_hi") is not None
        and stats["expectancy_ci90_cluster_hi"] < 0 else "INSUFFICIENT")
    return {"status": status, "start": str(holdout_start), "end": str(hi), "stats": stats,
            "data_limitations": result.get("data_limitations", {})}


def expectancy_ci(T: pd.DataFrame, n_boot: int = 1000, seed: int = 13) -> tuple[float | None, float | None, np.ndarray | None]:
    """90% bootstrap interval resampling whole symbols, preserving repeated trades per symbol."""
    if T is None or T.empty or "r_multiple" not in T:
        return None, None, None
    cols = ["r_multiple"] + (["symbol"] if "symbol" in T else [])
    D = T[cols].dropna(subset=["r_multiple"])
    if len(D) < 5:
        return None, None, None
    if "symbol" not in D:
        values = D["r_multiple"].to_numpy(float)
        clusters = [np.asarray([v]) for v in values]
    else:
        clusters = [g["r_multiple"].to_numpy(float) for _, g in D.groupby("symbol", sort=False)]
    if len(clusters) < 5:
        return None, None, None
    rng = np.random.default_rng(seed)
    boot = np.empty(int(n_boot), dtype=float)
    n = len(clusters)
    for i in range(int(n_boot)):
        picks = rng.integers(0, n, size=n)
        sample = np.concatenate([clusters[j] for j in picks])
        boot[i] = sample.mean()
    lo, hi = np.percentile(boot, [5, 95])
    return round(float(lo), 3), round(float(hi), 3), boot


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


# ------------------------------------------------------------------ walk-forward for any screener
WF_GRID = [  # (label, BTParams overrides): the exit / entry choices a user can pick in the Lab
    ("Next open · EMA21 trail · 3R", dict(entry="next_open", trail="ema21", r_target=3.0, time_stop=15)),
    ("Next open · EMA10 trail · 3R", dict(entry="next_open", trail="ema10", r_target=3.0, time_stop=15)),
    ("Next open · no trail · 2R", dict(entry="next_open", trail="none", r_target=2.0, time_stop=15)),
    ("Next open · EMA21 trail · no target · 30d", dict(entry="next_open", trail="ema21", r_target=0.0, time_stop=30)),
    ("Trigger above pivot · EMA21 · 3R", dict(entry="trigger", trail="ema21", r_target=3.0, time_stop=15)),
    ("Next open · V2 exit ladder", dict(entry="next_open", exit_mode="ladder")),
]


def walk_forward_screen(con: duckdb.DuckDBPyConnection, screen_id: str, train_m: int = 6, test_m: int = 2,
                        min_train: int = 10, base: BTParams | None = None,
                        grid: list[tuple[str, dict]] | None = None) -> dict:
    """Out-of-sample test of the exit/entry choice for one screener. Every grid setting is simulated once on all signals
    using the configured position limit. For each rolling window the setting with the best training expectancy is picked and judged on
    the following test window only. ROBUST requires positive clustered OOS expectancy and >= 60% positive test windows."""
    base = base or BTParams(screen_id=screen_id)
    runs = {}
    for label, kw in (grid or WF_GRID):
        prm = BTParams(**{**asdict(base), **kw, "screen_id": screen_id, "min_score": 0.0, "start": None, "end": None})
        T = run(con, prm, diagnostics=False)["trades"]
        if not T.empty:
            runs[label] = T.assign(entry_date=pd.to_datetime(T["entry_date"]))[["entry_date", "symbol", "r_multiple"]]
    if not runs:
        return {"verdict": "INSUFFICIENT", "windows": pd.DataFrame(), "grid": pd.DataFrame(), "reason": "no signals"}
    start = min(T["entry_date"].min() for T in runs.values())
    end = max(T["entry_date"].max() for T in runs.values())
    rows, oos = [], []
    w0 = start
    while w0 + pd.DateOffset(months=train_m + test_m) <= end + pd.DateOffset(days=1):
        tr_end = w0 + pd.DateOffset(months=train_m)
        te_end = tr_end + pd.DateOffset(months=test_m)
        best, best_e, n_tr = None, -np.inf, 0
        for label, T in runs.items():
            x = T[(T["entry_date"] >= w0) & (T["entry_date"] < tr_end)]["r_multiple"]
            if len(x) >= min_train and x.mean() > best_e:
                best, best_e, n_tr = label, x.mean(), len(x)
        if best is not None and best_e <= 0:  # nothing made money in training: a disciplined trader stays out
            rows.append({"train": f"{w0:%b %Y} → {tr_end - pd.Timedelta(days=1):%b %Y}",
                         "test": f"{tr_end:%b %Y} → {te_end - pd.Timedelta(days=1):%b %Y}", "picked": "Stay out (no edge in training)",
                         "train_trades": n_tr, "train_exp_r": round(best_e, 3), "test_trades": 0, "test_exp_r": None})
        elif best is not None:
            T = runs[best]
            te = T[(T["entry_date"] >= tr_end) & (T["entry_date"] < te_end)]
            oos.append(te[["symbol", "r_multiple"]])
            rows.append({"train": f"{w0:%b %Y} → {tr_end - pd.Timedelta(days=1):%b %Y}",
                         "test": f"{tr_end:%b %Y} → {te_end - pd.Timedelta(days=1):%b %Y}", "picked": best, "train_trades": n_tr,
                         "train_exp_r": round(best_e, 3), "test_trades": len(te), "test_exp_r": round(te["r_multiple"].mean(), 3) if len(te) else None})
        w0 = w0 + pd.DateOffset(months=test_m)
    W = pd.DataFrame(rows)
    grid = pd.DataFrame([{"setting": k, "trades": len(T), "expectancy_r": round(T["r_multiple"].mean(), 3),
                          "win_rate": round((T["r_multiple"] > 0).mean() * 100, 1)} for k, T in runs.items()])
    allo = pd.concat(oos, ignore_index=True) if oos else pd.DataFrame(columns=["symbol", "r_multiple"])
    traded = W[W["test_trades"] > 0] if not W.empty else W
    ci_lo, ci_hi, _ = expectancy_ci(allo, n_boot=1000, seed=23)
    if len(W) < 3:
        verdict = "INSUFFICIENT"
    elif len(allo) < 20 or ci_lo is None:
        verdict = "NOT ROBUST" if len(traded) < len(W) / 2 else "INSUFFICIENT"  # mostly 'stay out' = no edge found
    else:
        pos = (traded["test_exp_r"].fillna(-1) > 0).mean()
        verdict = "ROBUST" if allo["r_multiple"].mean() > 0 and ci_lo > 0 and pos >= 0.6 else "NOT ROBUST"
    return {"verdict": verdict, "windows": W, "grid": grid, "oos_trades": int(len(allo)),
            "oos_exp_r": round(float(allo["r_multiple"].mean()), 3) if len(allo) else None,
            "oos_ci90_cluster_lo": ci_lo, "oos_ci90_cluster_hi": ci_hi,
            "pos_windows": round(float((traded["test_exp_r"].fillna(-1) > 0).mean() * 100), 0) if len(traded) else None,
            "stay_out": int((W["test_trades"] == 0).sum()) if len(W) else 0,
            "train_m": train_m, "test_m": test_m}
