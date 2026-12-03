"""V2 stock quality (Part 4.2): Q1 purple dots, Q2 fast-mover score, Q3 pullback grade, Q5 speed tag, Q6 trap guard,
X6 trend-quality metrics, X7 contraction math, and the 0-100 quality score.

All windows end at the scored date (no look-ahead). Work is vectorised per symbol with numpy sliding windows.
"""
from __future__ import annotations

from datetime import datetime

import duckdb
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv

from ...core import config, db

LOOKBACK = 140  # sessions of history loaded before the first scored date


def M(k, d=None):
    return config.get_v2(f"mentor.{k}", d)


def load_frame(con: duckdb.DuckDBPyConnection, start, end, lookback: int = LOOKBACK, symbols: list[str] | None = None) -> pd.DataFrame:
    cal = [r[0] for r in con.execute("SELECT DISTINCT date FROM prices_adj WHERE date <= ? ORDER BY 1", [end]).fetchall()]
    if not cal:
        return pd.DataFrame()
    i0 = max(0, int(np.searchsorted(np.array(cal, dtype="datetime64[ns]"), np.datetime64(pd.Timestamp(start)))) - lookback)
    lo = cal[i0]
    symf = "" if symbols is None else "AND list_contains(?, a.symbol)"
    args = [lo, end] + ([symbols] if symbols is not None else [])
    return con.execute(f"""
        SELECT a.symbol, a.date, a.o, a.h, a.l, a.c, a.v, a.turnover, a.prev_c, i.atr14, i.atr_pct, i.ema20, i.liquid,
               i.turnover_sma20, coalesce(u.cap_bucket, 'micro') cap_bucket, coalesce(u.is_fno, FALSE) is_fno,
               coalesce(u.is_surveillance, FALSE) is_surveillance, r.series
        FROM prices_adj a JOIN indicators i USING (symbol, date) LEFT JOIN universe u USING (symbol)
        LEFT JOIN prices_raw r USING (symbol, date)
        WHERE a.date BETWEEN ? AND ? {symf} ORDER BY a.symbol, a.date""", args).df()


def _rolling_reg(y: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Slope and R² of y vs time over trailing windows of n (NaN before n bars)."""
    out_s = np.full(len(y), np.nan)
    out_r = np.full(len(y), np.nan)
    if len(y) < n:
        return out_s, out_r
    W = swv(y, n)
    x = np.arange(n) - (n - 1) / 2
    ym = W.mean(1)
    sxy = (W * x).sum(1) - 0  # x has zero mean
    sxx = (x ** 2).sum()
    slope = sxy / sxx
    ss_tot = ((W - ym[:, None]) ** 2).sum(1)
    ss_res = ss_tot - slope ** 2 * sxx
    r2 = np.where(ss_tot > 0, 1 - ss_res / ss_tot, np.nan)
    out_s[n - 1:] = slope
    out_r[n - 1:] = r2
    return out_s, out_r


def _hurst(r: np.ndarray) -> float:
    """Rescaled-range Hurst estimate on log returns (experimental)."""
    r = r[~np.isnan(r)]
    if len(r) < 64:
        return np.nan
    sizes, rs = [], []
    for k in (8, 16, 32, 63):
        if k > len(r) // 2:
            break
        chunks = r[: len(r) // k * k].reshape(-1, k)
        dev = np.cumsum(chunks - chunks.mean(1, keepdims=True), axis=1)
        R = dev.max(1) - dev.min(1)
        S = chunks.std(1)
        ok = S > 0
        if ok.any():
            sizes.append(k)
            rs.append(np.mean(R[ok] / S[ok]))
    if len(sizes) < 3:
        return np.nan
    return float(np.polyfit(np.log(sizes), np.log(rs), 1)[0])


def _symbol_metrics(g: pd.DataFrame, target: np.ndarray, profile: dict | None) -> list[dict]:
    """All Q / X metrics for one symbol on the target positions (indices into g)."""
    o, h, l, c, v = (g[k].to_numpy(float) for k in ("o", "h", "l", "c", "v"))
    to = g["turnover"].to_numpy(float)
    n = len(c)
    prev = np.r_[np.nan, c[:-1]]
    ret = c / prev - 1
    dot = (ret * 100 >= M("dot_move_pct")) & ((v >= M("dot_min_volume")) | (to >= M("dot_turnover_cr") * 1e7))
    red = (ret * 100 <= -M("red_dot_move_pct")) & (v >= M("red_dot_min_volume"))
    cs_dot = np.r_[0, np.cumsum(dot)]

    def cnt(i, k):  # dots in the last k sessions ending at i
        return cs_dot[i + 1] - cs_dot[max(0, i + 1 - k)]

    sma = lambda a, k: pd.Series(a).rolling(k, min_periods=k).mean().to_numpy()  # noqa: E731
    s10, s20, v20, v30 = sma(c, 10), sma(c, 20), sma(v, 20), sma(v, 30)
    tr = np.maximum.reduce([h - l, np.abs(h - prev), np.abs(l - prev)])
    atr5, atr20 = sma(tr, 5), sma(tr, 20)
    rng_pct = (h - l) / c
    slope, r2 = _rolling_reg(np.log(np.where(c > 0, c, np.nan)), int(config.get_v2("quality.trend_window", 90)))
    bb_std = pd.Series(c).rolling(20, min_periods=20).std().to_numpy()
    bbw = np.where(s20 > 0, 4 * bb_std / s20, np.nan)
    # 5-bar pivot highs, known 5 bars later
    piv_hi = np.zeros(n, bool)
    if n >= 11:
        Wh = swv(h, 11)
        piv_hi[5:n - 5] = Wh.argmax(1) == 5
    # 3-bar pivot lows, known 1 bar later
    piv_lo = np.zeros(n, bool)
    piv_lo[1:-1] = (l[1:-1] < l[:-2]) & (l[1:-1] < l[2:])
    low_lb = int(M("low_lookback_days", 84))
    sw = int(M("swing_lookback", 40))
    lock = (h == l).astype(int)
    cs_lock = np.r_[0, np.cumsum(lock)]
    fno, surv = bool(g["is_fno"].iat[-1]), bool(g["is_surveillance"].iat[-1])
    cap = g["cap_bucket"].iat[-1]
    rows = []
    for i in target:
        if i < 60:
            continue
        # Q1 dots
        n30, n60, n90 = cnt(i, 30), cnt(i, 60), cnt(i, 90)
        dot_raw = 1.0 * n30 + 0.7 * (n60 - n30) + 0.5 * (n90 - n60)
        dot_score = min(dot_raw / 4.0, 1.0) * 100
        # Q2 up from low
        a = max(0, i - low_lb + 1)
        k_lo = a + int(np.nanargmin(l[a:i + 1]))
        low = l[k_lo]
        up = (c[i] / low - 1) * 100 if low > 0 else np.nan
        fmin, ffull = M("fast_min_up_from_low_pct"), M("fast_full_up_from_low_pct")
        up_pts = 0.0 if not up >= fmin else (30.0 if up >= ffull else 15 + 15 * (up - fmin) / max(ffull - fmin, 1e-9))
        s10u = i >= 5 and s10[i] > s10[i - 5]
        s20u = i >= 5 and s20[i] > s20[i - 5]
        ph = np.flatnonzero(piv_hi[: max(0, i - 4)])  # pivots confirmed by i
        hh = len(ph) >= 2 and h[ph[-1]] > h[ph[-2]]
        tq = 0.0 if np.isnan(r2[i]) else float(np.clip((r2[i] - 0.5) / 0.4, 0, 1)) * 10
        fast = up_pts + dot_score / 100 * 25 + 7.5 * s10u + 7.5 * s20u + 15 * hh + 5 * (c[i] > s20[i]) + tq
        # Q3 pullback since the swing high of the last `sw` sessions
        b = max(0, i - sw + 1)
        k_hi = b + int(np.nanargmax(h[b:i + 1]))
        swing_high = h[k_hi]
        low_since = np.nanmin(l[k_hi:i + 1])
        depth_max = (swing_high - low_since) / swing_high * 100
        depth_now = (swing_high - c[i]) / swing_high * 100
        red_n = int(red[k_hi + 1:i + 1].sum())
        seg = slice(k_hi + 1, i + 1)
        upd = ret[seg] > 0
        dnd = ret[seg] < 0
        ratio = (v[seg][upd].mean() / v[seg][dnd].mean()) if upd.sum() >= 1 and dnd.sum() >= 3 and v[seg][dnd].mean() > 0 else np.nan
        a2 = max(0, k_hi - low_lb + 1)
        leg_low = np.nanmin(l[a2:k_hi + 1])
        retr50 = low_since >= leg_low + 0.5 * (swing_high - leg_low)
        rA, rB = M("updown_ratio_a", 1.2), M("updown_ratio_b", 1.0)
        ratio_ok_a = np.isnan(ratio) or ratio >= rA
        ratio_ok_b = np.isnan(ratio) or ratio >= rB
        if depth_max <= M("pullback_a") and red_n == 0 and ratio_ok_a and retr50:
            grade = "A"
        elif depth_max <= M("pullback_b") and red_n <= 1 and ratio_ok_b:
            grade = "B"
        elif depth_max <= M("pullback_c"):
            grade = "C"
        else:
            grade = "D"
        # X6
        sl = slope[i]
        slope_ann = float(np.exp(252 * sl) - 1) * 100 if not np.isnan(sl) else np.nan
        er_den = np.nansum(np.abs(np.diff(c[max(0, i - 20):i + 1])))
        er = abs(c[i] - c[max(0, i - 20)]) / er_den if er_den > 0 else np.nan
        hurst = _hurst(np.diff(np.log(c[max(0, i - 126):i + 1]))) if i == target[-1] else np.nan
        # X7
        w120 = rng_pct[max(0, i - 119):i + 1]
        rp = float((w120[:-1] < rng_pct[i]).mean() * 100) if len(w120) > 20 else np.nan
        wb = bbw[max(0, i - 125):i + 1]
        wb = wb[~np.isnan(wb)]
        bp = float((wb[:-1] < bbw[i]).mean() * 100) if len(wb) > 20 and not np.isnan(bbw[i]) else np.nan
        pl = np.flatnonzero(piv_lo[: i])  # confirmed by i
        hl = 0
        for j in range(len(pl) - 1, 0, -1):
            if l[pl[j]] > l[pl[j - 1]]:
                hl += 1
            else:
                break
        # Q6 traps
        traps = []
        if surv:
            traps.append("ASM/GSM")
        if str(g["series"].iat[i]) == "BE":
            traps.append("T2T")
        if cs_lock[i + 1] - cs_lock[max(0, i - 19)] > config.get("liquidity.max_circuit_days_20", 3):
            traps.append("CIRCUIT")
        if c[i] < M("min_price"):
            traps.append("PRICE<30")
        if not (v30[i] >= M("min_avg_vol_30d")):
            traps.append("LOW VOLUME")
        hard = any(t in ("ASM/GSM", "T2T") for t in traps)
        # Q5 speed tag (uses the stock's swing profile when available)
        med_gain = (profile or {}).get("med_gain_pct")
        if (med_gain is not None and med_gain >= config.get_v2("quality.fast_min_speed_gain_pct", 25) and cap in ("small", "mid")) or n90 >= 3:
            speed = "Fast"
        elif cap == "large" or (fno and med_gain is not None and med_gain < config.get_v2("quality.slow_gain_pct", 20)):
            speed = "Slow"
        else:
            speed = "Medium"
        rows.append({
            "date": g["date"].iat[i], "dots_60": int(n60), "dots_90": int(n90), "dot_score": round(dot_score, 1),
            "up_from_low_pct": round(up, 2) if not np.isnan(up) else None, "low_date": g["date"].iat[k_lo],
            "sma10_up": bool(s10u), "sma20_up": bool(s20u), "hh_flag": bool(hh), "fast_score": round(fast, 1),
            "swing_high": swing_high, "pullback_depth_pct": round(depth_now, 2), "pullback_max_pct": round(depth_max, 2),
            "red_dots": red_n, "updown_vol_ratio": None if np.isnan(ratio) else round(float(ratio), 2), "retr50_held": bool(retr50),
            "pullback_grade": grade, "trend_slope_ann": None if np.isnan(slope_ann) else round(slope_ann, 1),
            "trend_r2": None if np.isnan(r2[i]) else round(float(r2[i]), 3), "eff_ratio": None if np.isnan(er) else round(er, 3),
            "hurst": None if np.isnan(hurst) else round(hurst, 3), "speed_tag": speed, "trap_flags": ",".join(traps),
            "hard_trap": hard,
            # contraction stats
            "atr5_atr20": atr5[i] / atr20[i] if atr20[i] > 0 else None, "range_pctile_120": rp, "bbw_pctile_126": bp,
            "last_range_pct": rng_pct[i] * 100, "prev_range_pct": rng_pct[i - 1] * 100,
            "range_ratio": rng_pct[i] / rng_pct[i - 1] if rng_pct[i - 1] > 0 else None,
            "vol_ratio_last": v[i] / v20[i] if v20[i] > 0 else None, "inside_bar": bool(h[i] <= h[i - 1] and l[i] >= l[i - 1]),
            "hl_count": hl, "vol_below_prev": bool(v[i] < v[i - 1]), "close": c[i], "sma10": s10[i], "sma20": s20[i],
        })
    return rows


def compute_dates(con: duckdb.DuckDBPyConnection, dates: list, frame: pd.DataFrame | None = None) -> int:
    """Compute stock_quality and contraction_stats for the given dates (idempotent)."""
    if not dates:
        return 0
    dates = sorted(pd.to_datetime(dates))
    F = frame if frame is not None else load_frame(con, dates[0], dates[-1])
    if F.empty:
        return 0
    profiles = con.execute('SELECT symbol, med_gain_pct FROM swing_profile').df().set_index("symbol")["med_gain_pct"].to_dict()
    dset = set(dates)
    rows = []
    for sym, g in F.groupby("symbol", sort=False):
        g = g.reset_index(drop=True)
        tgt = np.flatnonzero(g["date"].isin(dset).to_numpy())
        if len(tgt) == 0 or len(g) < 61:
            continue
        for r in _symbol_metrics(g, tgt, {"med_gain_pct": profiles.get(sym)}):
            r["symbol"] = sym
            rows.append(r)
    if not rows:
        return 0
    R = pd.DataFrame(rows)
    liq = F.set_index(["symbol", "date"])["turnover_sma20"]
    R["liq_pct"] = R.set_index(["symbol", "date"]).index.map(liq).to_numpy()
    R["liq_pct"] = R.groupby("date")["liq_pct"].rank(pct=True) * 100
    gp = R["pullback_grade"].map({"A": 100, "B": 75, "C": 40, "D": 0})
    tq = (R["trend_r2"].fillna(0).clip(0.5, 0.9) - 0.5) / 0.4 * 100 * (R["trend_slope_ann"].fillna(0) > 0)
    q = 0.35 * R["fast_score"] + 0.30 * gp + 0.15 * R["dot_score"] + 0.10 * tq + 0.10 * R["liq_pct"].fillna(0)
    R["quality_score"] = np.where((R["pullback_grade"] == "D") | R["hard_trap"], 0, q).round(1)
    R["updated_at"] = datetime.now()
    sq_cols = ["symbol", "date", "dots_60", "dots_90", "dot_score", "up_from_low_pct", "low_date", "sma10_up", "sma20_up", "hh_flag",
               "fast_score", "swing_high", "pullback_depth_pct", "red_dots", "updown_vol_ratio", "retr50_held", "pullback_grade",
               "trend_slope_ann", "trend_r2", "eff_ratio", "hurst", "speed_tag", "trap_flags", "quality_score", "updated_at"]
    cs_cols = ["symbol", "date", "atr5_atr20", "range_pctile_120", "bbw_pctile_126", "last_range_pct", "prev_range_pct", "range_ratio",
               "vol_ratio_last", "inside_bar", "hl_count", "updated_at"]
    db.replace_dates(con, "stock_quality", R[sq_cols])
    db.replace_dates(con, "contraction_stats", R[cs_cols])
    return len(R)


def compute(con: duckdb.DuckDBPyConnection) -> int:
    """Nightly: dates after the last stored one (first run: the latest date only; replay fills history)."""
    last = con.execute("SELECT max(date) FROM stock_quality").fetchall()[0][0]
    if last is None:
        d = con.execute("SELECT max(date) FROM indicators").fetchall()[0][0]
        return compute_dates(con, [d]) if d else 0
    dates = [r[0] for r in con.execute("SELECT DISTINCT date FROM indicators WHERE date > ? ORDER BY 1", [last]).fetchall()]
    return compute_dates(con, dates)
