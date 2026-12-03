"""Chart-pattern & swing-setup detectors.

Every detector takes an indicator frame (see indicators.add_indicators) and returns
None or a dict with: setup, score (0-100), entry, stop, status, notes, optional
target (measured move) and extra. extra["lines"] holds the pattern drawing
(trendlines, necklines, arcs, boxes) as [{"pts": [[date, price], ...], "color", "dash", "label"}]
so the UI can draw the pattern on a plain price chart.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

LINE = "#7dd3fc"      # pattern trendlines (light blue, like classic pattern diagrams)
LINE2 = "#a5f3fc"
ARC = "#bef264"
NECK = "#f8fafc"


@dataclass
class Pivot:
    i: int          # positional index within the analysed window
    price: float
    kind: str       # 'H' or 'L'


def zigzag(high: np.ndarray, low: np.ndarray, pct: float) -> list[Pivot]:
    """Swing pivots: a new pivot is confirmed after a reversal of at least `pct`.
    The final pivot is the still-running extreme (unconfirmed)."""
    n = len(high)
    if n < 3:
        return []
    piv: list[Pivot] = []
    trend = 0
    hi_i, hi = 0, high[0]
    lo_i, lo = 0, low[0]
    for i in range(1, n):
        if trend == 0:
            if high[i] > hi:
                hi_i, hi = i, high[i]
            if low[i] < lo:
                lo_i, lo = i, low[i]
            if hi >= lo * (1 + pct) and lo_i < hi_i:
                piv.append(Pivot(lo_i, lo, "L"))
                trend = 1
            elif lo <= hi * (1 - pct) and hi_i < lo_i:
                piv.append(Pivot(hi_i, hi, "H"))
                trend = -1
        elif trend == 1:
            if high[i] > hi:
                hi_i, hi = i, high[i]
            elif low[i] <= hi * (1 - pct):
                piv.append(Pivot(hi_i, hi, "H"))
                trend, lo_i, lo = -1, i, low[i]
        else:
            if low[i] < lo:
                lo_i, lo = i, low[i]
            elif high[i] >= lo * (1 + pct):
                piv.append(Pivot(lo_i, lo, "L"))
                trend, hi_i, hi = 1, i, high[i]
    if trend == 1:
        piv.append(Pivot(hi_i, hi, "H"))
    elif trend == -1:
        piv.append(Pivot(lo_i, lo, "L"))
    return piv


def _last(d, col):
    v = d[col].iloc[-1]
    return float(v) if pd.notna(v) else np.nan


# ------------------------------------------------------------------ drawing helpers
def _dt(d, i):
    """Positional index (negative allowed) -> ISO date string."""
    return str(d.index[i].date())


def _seg(pts, color=LINE, dash=False, label=""):
    return {"pts": [[a, round(float(b), 2)] for a, b in pts], "color": color, "dash": dash, "label": label}


def _hline(d, i0, price, color=NECK, dash=True, label=""):
    """Horizontal line from bar i0 to the last bar."""
    return _seg([(_dt(d, i0), price), (_dt(d, -1), price)], color, dash, label)


def _fit_line(xs, ys):
    m, b = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)
    return float(m), float(b)


def _line_pts(d, off, x0, x1, m, b):
    return [(_dt(d, x0 + off), m * x0 + b), (_dt(d, x1 + off), m * x1 + b)]


def _arc(d, off, A, B, C, n=28):
    """Rounded cup bottom from rim A through low B to rim C (two half-parabolas)."""
    pts = []
    for x in np.linspace(A.i, C.i, n):
        rim, span = (A.price, max(B.i - A.i, 1)) if x <= B.i else (C.price, max(C.i - B.i, 1))
        t = (x - B.i) / span
        pts.append((_dt(d, int(round(x)) + off), B.price + (rim - B.price) * t * t))
    return pts


# ------------------------------------------------------------------ trend template
def trend_template(d: pd.DataFrame, rs_rating: float | None = None) -> dict:
    """Mark Minervini's 8-point Stage-2 trend template."""
    c = _last(d, "Close")
    s50, s150, s200 = _last(d, "SMA50"), _last(d, "SMA150"), _last(d, "SMA200")
    s200_prev = d["SMA200"].iloc[-22] if len(d) > 222 else np.nan
    hi52, lo52 = _last(d, "Hi52"), _last(d, "Lo52")
    if rs_rating is not None and not np.isnan(rs_rating):
        rs_ok, rs_label = rs_rating >= 70, f"RS rating ≥ 70 (now {rs_rating:.0f})"
    else:
        m = d["MansfieldRS"].iloc[-1] if "MansfieldRS" in d else np.nan
        rs_ok, rs_label = bool(pd.notna(m) and m > 0), "Relative strength vs NIFTY positive"
    checks = {
        "Price above 150 & 200 SMA": c > s150 and c > s200,
        "150 SMA above 200 SMA": s150 > s200,
        "200 SMA rising ≥ 1 month": s200 > s200_prev,
        "50 SMA above 150 & 200 SMA": s50 > s150 and s50 > s200,
        "Price above 50 SMA": c > s50,
        "Price ≥ 30% above 52W low": c >= 1.30 * lo52,
        "Price within 25% of 52W high": c >= 0.75 * hi52,
        rs_label: rs_ok,
    }
    checks = {k: bool(v) for k, v in checks.items()}
    return {"checks": checks, "score": sum(checks.values()), "pass": all(checks.values())}


def _base(setup, score, entry, stop, status, notes, target=None, extra=None):
    return {"setup": setup, "score": float(np.clip(score, 0, 100)), "entry": float(entry), "stop": float(stop),
            "status": status, "notes": notes, "target": None if target is None else float(target),
            "extra": extra or {}}


def _status(close, entry, vol_ratio, near=2.0):
    if close > entry:
        return "Breakout" if vol_ratio >= 1.3 else "Above pivot"
    dist = (entry - close) / entry * 100
    return "At pivot" if dist <= near else "Setting up"


# ================================================================== swing strategies
def detect_vcp(d: pd.DataFrame, rs_rating=None, lookback=160):
    """Volatility Contraction Pattern: 2-6 successively tighter pullbacks with volume dry-up."""
    if len(d) < 220:
        return None
    tt = trend_template(d, rs_rating)
    if tt["score"] < 5:
        return None
    w = d.iloc[-lookback:]
    off = len(d) - len(w)
    piv = zigzag(w["High"].values, w["Low"].values, 0.035)
    if len(piv) < 4:
        return None
    completed_h = [p for p in piv[:-1] if p.kind == "H"]
    if not completed_h:
        return None
    top = max(completed_h, key=lambda p: p.price)
    seq = [p for p in piv if p.i >= top.i]
    contr = [{"hi_i": a.i, "hi": a.price, "lo_i": b.i, "lo": b.price, "depth": (a.price - b.price) / a.price * 100}
             for a, b in zip(seq, seq[1:]) if a.kind == "H" and b.kind == "L"]
    if len(contr) < 2 or len(contr) > 6:
        return None
    base_len = len(w) - top.i
    if base_len < 15:
        return None
    depths = [c["depth"] for c in contr]
    tightening = sum(depths[k] <= depths[k - 1] * 1.1 for k in range(1, len(depths)))
    if tightening < len(depths) - 1 and not (depths[-1] == min(depths) and depths[-1] <= depths[0] * 0.5):
        return None
    if depths[0] > 45 or depths[-1] > 15:
        return None
    last = contr[-1]
    close = _last(d, "Close")
    pivot = last["hi"]
    if close < last["lo"]:
        return None
    dist = (pivot - close) / pivot * 100
    if dist > 8 or close > pivot * 1.05:
        return None
    vol50 = _last(d, "VolSMA50")
    v_last = w["Volume"].iloc[last["hi_i"]:].mean() / vol50 if vol50 else 1
    lows_rising = all(contr[k]["lo"] >= contr[k - 1]["lo"] * 0.98 for k in range(1, len(contr)))
    score = (40 + min(len(contr), 4) * 5 + max(0, 15 - depths[-1]) + (10 if v_last < 0.8 else 4 if v_last < 1 else 0)
             + (5 if lows_rising else 0) + tt["score"] * 2 + max(0, 6 - dist))
    entry = pivot * 1.001
    notes = (f"{len(contr)}T contraction: " + " → ".join(f"{x:.1f}%" for x in depths)
             + f" | base {base_len} bars | vol in last leg {v_last:.2f}× avg | TT {tt['score']}/8")
    lines = [_seg([(_dt(d, p.i + off), p.price) for p in seq], LINE, label="Contractions"),
             _seg([(_dt(d, top.i + off), top.price), (_dt(d, -1), top.price)], LINE2, True, "Base high"),
             _hline(d, last["hi_i"] + off, pivot, NECK, True, "Pivot")]
    extra = {"contractions": [{"hi_date": _dt(d, c["hi_i"] + off), "hi": c["hi"], "lo_date": _dt(d, c["lo_i"] + off),
                               "lo": c["lo"], "depth": round(c["depth"], 2)} for c in contr],
             "base_start": _dt(d, top.i + off), "lines": lines}
    return _base("VCP", score, entry, last["lo"] * 0.995, _status(close, entry, _last(d, "VolRatio")), notes,
                 target=pivot * (1 + depths[0] / 100), extra=extra)


def detect_trend_template(d, rs_rating=None):
    if len(d) < 220:
        return None
    tt = trend_template(d, rs_rating)
    if not tt["pass"]:
        return None
    close, a = _last(d, "Close"), _last(d, "ATR")
    swing_lo = d["Low"].iloc[-10:].min()
    stop = max(swing_lo, close - 2 * a)
    near_hi = close / _last(d, "Hi52")
    score = 60 + near_hi * 20 + (10 if _last(d, "EMA21") < close else 0) + min(10, max(0, _last(d, "MansfieldRS")) / 2)
    return _base("Minervini Trend Template", score, close, stop, "In Stage 2",
                 f"All 8 criteria pass | {near_hi * 100:.0f}% of 52W high")


def detect_pocket_pivot(d, rs_rating=None):
    if len(d) < 220:
        return None
    c, pc = d["Close"].iloc[-1], d["Close"].iloc[-2]
    if not (c > pc and _last(d, "SMA50") > _last(d, "SMA200") and c > _last(d, "SMA50")):
        return None
    last10 = d.iloc[-11:-1]
    down_vol = last10.loc[last10["Close"] < last10["Close"].shift(1).fillna(last10["Close"]), "Volume"]
    if down_vol.empty or d["Volume"].iloc[-1] <= down_vol.max():
        return None
    if c > _last(d, "SMA10") * 1.05:  # extended pocket pivots are low quality
        return None
    stop = max(d["Low"].iloc[-5:].min(), c - 1.5 * _last(d, "ATR"))
    score = 60 + min(20, (d["Volume"].iloc[-1] / down_vol.max() - 1) * 20) + (10 if c > _last(d, "EMA21") else 0)
    return _base("Pocket Pivot", score, c, stop, "Triggered today",
                 f"Up-volume {d['Volume'].iloc[-1] / down_vol.max():.1f}× largest down-volume of 10 days")


def detect_52w_breakout(d, rs_rating=None):
    if len(d) < 260:
        return None
    c = _last(d, "Close")
    prior = d["High"].iloc[-253:-1]
    prior_hi = prior.max()
    vr = _last(d, "VolRatio")
    if c <= prior_hi or vr < 1.5:
        return None
    stop = max(c - 2 * _last(d, "ATR"), d["Low"].iloc[-5:].min())
    i0 = -253 + int(prior.values.argmax())
    return _base("52W High Breakout", 60 + min(25, vr * 6) + (10 if c > _last(d, "SMA50") else 0), c, stop,
                 "Breakout", f"New 52W high on {vr:.1f}× volume",
                 extra={"lines": [_hline(d, i0, prior_hi, NECK, True, "52W high")]})


def detect_bb_squeeze(d, rs_rating=None):
    if len(d) < 150 or _last(d, "Close") < _last(d, "SMA50"):
        return None
    bbw = d["BBW"].iloc[-120:]
    if bbw.iloc[-1] > bbw.min() * 1.1:
        return None
    c = _last(d, "Close")
    hi20 = d["High"].iloc[-20:].max()
    entry = hi20 * 1.001
    lines = [_seg(list(zip([_dt(d, i) for i in range(-30, 0)], d["BBU"].iloc[-30:])), LINE, False, "BB upper"),
             _seg(list(zip([_dt(d, i) for i in range(-30, 0)], d["BBL"].iloc[-30:])), LINE, False, "BB lower")]
    return _base("Bollinger Squeeze", 60 + (10 if _last(d, "SMA50") > _last(d, "SMA200") else 0), entry,
                 _last(d, "BBL"), _status(c, entry, _last(d, "VolRatio"), near=3),
                 f"Band width {bbw.iloc[-1] * 100:.1f}% = 120-bar low", extra={"lines": lines})


def detect_ema_pullback(d, rs_rating=None):
    if len(d) < 220:
        return None
    c, e21, s50, s200 = _last(d, "Close"), _last(d, "EMA21"), _last(d, "SMA50"), _last(d, "SMA200")
    if not (e21 > s50 > s200 and d["SMA50"].iloc[-1] > d["SMA50"].iloc[-10]):
        return None
    touched = (d["Low"].iloc[-3:] <= d["EMA21"].iloc[-3:] * 1.015).any()
    r = _last(d, "RSI")
    if not (touched and c > e21 and 40 <= r <= 62):
        return None
    entry = d["High"].iloc[-1] * 1.001
    stop = min(d["Low"].iloc[-5:].min(), e21 - _last(d, "ATR"))
    lines = [_seg(list(zip([_dt(d, i) for i in range(-60, 0)], d["EMA21"].iloc[-60:])), LINE, False, "21 EMA")]
    return _base("21 EMA Pullback", 62 + (60 - abs(r - 50)) / 4, entry, stop, "Buy above today's high",
                 f"Pulled back to rising 21 EMA, RSI {r:.0f}", extra={"lines": lines})


def detect_weekly_trend_pullback(d, rs_rating=None):
    """Daily pullback/reclaim setup gated by a completed, rising 30-week trend."""
    if len(d) < 200 or not {"W Trend Up", "W SMA30", "W SMA30 Rising"}.issubset(d.columns):
        return None
    c, e21, s50 = _last(d, "Close"), _last(d, "EMA21"), _last(d, "SMA50")
    if not bool(d["W Trend Up"].iloc[-1]) or not (pd.notna(s50) and c > s50):
        return None
    if rs_rating is not None and pd.notna(rs_rating):
        relative_strength_ok = rs_rating >= 65
    else:
        relative_strength_ok = "MansfieldRS" in d and pd.notna(d["MansfieldRS"].iloc[-1]) and d["MansfieldRS"].iloc[-1] > 0
    if not relative_strength_ok:
        return None
    lookback = d.iloc[-21:-1]
    pullback = d.iloc[-8:]
    prior_high = float(lookback["High"].max())
    pullback_low = float(pullback["Low"].min())
    depth = (prior_high - pullback_low) / prior_high * 100 if prior_high else 0
    touched_average = ((pullback["Low"] <= pullback["EMA21"] * 1.015) |
                       (pullback["Low"] <= pullback["SMA50"] * 1.01)).any()
    reclaimed = c > d["High"].iloc[-2] and c > e21
    if not (2 <= depth <= 12 and touched_average and reclaimed):
        return None
    entry = d["High"].iloc[-1] * 1.001
    atr_now = _last(d, "ATR")
    stop = pullback_low - 0.2 * atr_now
    score = 65 + min(12, max(0, (rs_rating - 65) / 2)) if rs_rating is not None and pd.notna(rs_rating) else 70
    start = -8
    lines = [
        _seg(list(zip([_dt(d, i) for i in range(-60, 0)], d["EMA21"].iloc[-60:])), LINE, False, "Daily 21 EMA"),
        _hline(d, start, prior_high, NECK, True, "Prior swing high"),
        _hline(d, start, pullback_low, ARC, True, "Pullback support"),
    ]
    return _base("Weekly Trend / Daily Pullback", score, entry, stop, "Buy above reclaim candle high",
                 f"Completed 30-week uptrend; {depth:.1f}% pullback reclaimed the daily 21 EMA; "
                 "relative strength is positive", extra={"lines": lines,
                 "points": [(_dt(d, pullback["Low"].values.argmin() - 8), pullback_low)]})


def detect_inside_nr7(d, rs_rating=None):
    if len(d) < 60 or _last(d, "Close") < _last(d, "SMA50"):
        return None
    h, l = d["High"], d["Low"]
    inside = h.iloc[-1] < h.iloc[-2] and l.iloc[-1] > l.iloc[-2]
    rng = (h - l).iloc[-7:]
    nr7 = rng.iloc[-1] == rng.min()
    if not (inside or nr7):
        return None
    label = "Inside Bar + NR7" if inside and nr7 else "Inside Bar" if inside else "NR7"
    lines = [_seg([(_dt(d, -2), h.iloc[-2]), (_dt(d, -1), h.iloc[-2])], LINE, True, "Mother high"),
             _seg([(_dt(d, -2), l.iloc[-2]), (_dt(d, -1), l.iloc[-2])], LINE, True, "Mother low")]
    return _base("Inside Bar / NR7", 58 + (12 if inside and nr7 else 0), h.iloc[-1] * 1.001, l.iloc[-1] * 0.999,
                 "Buy above high", f"{label} in uptrend", extra={"lines": lines})


def detect_stage2(d, rs_rating=None):
    if len(d) < 220:
        return None
    c = d["Close"]
    s150 = d["SMA150"]
    crossed = (c.iloc[-1] > s150.iloc[-1]) and (c.iloc[-15:-5] < s150.iloc[-15:-5]).any()
    slope_ok = s150.iloc[-1] >= s150.iloc[-20]
    vol_ok = d["VolRatio"].iloc[-5:].max() >= 1.5
    if not (crossed and slope_ok and vol_ok):
        return None
    stop = max(s150.iloc[-1] * 0.97, d["Low"].iloc[-10:].min())
    lines = [_seg(list(zip([_dt(d, i) for i in range(-120, 0)], s150.iloc[-120:])), LINE, False, "30-week MA")]
    return _base("Stage 2 Breakout", 65, c.iloc[-1], stop, "Fresh Stage 2",
                 "Crossed above rising 30-week MA on volume", extra={"lines": lines})


def detect_golden_cross(d, rs_rating=None):
    if len(d) < 220:
        return None
    diff = d["SMA50"] - d["SMA200"]
    if not (diff.iloc[-1] > 0 and (diff.iloc[-10:-1] <= 0).any()):
        return None
    c = _last(d, "Close")
    dates = [_dt(d, i) for i in range(-80, 0)]
    lines = [_seg(list(zip(dates, d["SMA50"].iloc[-80:])), LINE, False, "50 SMA"),
             _seg(list(zip(dates, d["SMA200"].iloc[-80:])), "#f59e0b", False, "200 SMA")]
    return _base("Golden Cross", 60, c, max(c - 2 * _last(d, "ATR"), d["Low"].iloc[-10:].min()), "Triggered",
                 "50 SMA crossed above 200 SMA in last 10 sessions", extra={"lines": lines})


def detect_supertrend(d, rs_rating=None):
    if len(d) < 60:
        return None
    flip = (d["STdir"].iloc[-1] == 1) and (d["STdir"].iloc[-4:-1] == -1).any()
    if not (flip and _last(d, "Close") > _last(d, "SMA50")):
        return None
    c = _last(d, "Close")
    return _base("Supertrend Buy", 58 + min(20, _last(d, "ADX") / 2), c, _last(d, "ST"), "Triggered",
                 f"Supertrend(10,3) flipped bullish, ADX {_last(d, 'ADX'):.0f}")


# ================================================================== classic chart patterns
def detect_cup_handle(d, rs_rating=None):
    if len(d) < 120:
        return None
    w = d.iloc[-260:]
    off = len(d) - len(w)
    piv = zigzag(w["High"].values, w["Low"].values, 0.06)
    close = _last(d, "Close")
    for k in range(len(piv) - 4, max(-1, len(piv) - 7), -1):
        if k < 0:
            break
        A, B, C, D = piv[k:k + 4]
        if [p.kind for p in (A, B, C, D)] != ["H", "L", "H", "L"]:
            continue
        depth = (A.price - B.price) / A.price
        cup_len = C.i - A.i
        handle_depth = (C.price - D.price) / C.price
        handle_len = len(w) - C.i
        if not (0.12 <= depth <= 0.40 and cup_len >= 30 and C.price >= A.price * 0.95):
            continue
        if not (handle_depth <= 0.12 and D.price > B.price + (A.price - B.price) / 2 and 5 <= handle_len <= 30):
            continue
        if close < D.price or close > C.price * 1.05:
            continue
        entry = C.price * 1.001
        dist = max(0, (entry - close) / entry * 100)
        score = 55 + (40 - depth * 100) / 2 + (12 - handle_depth * 100) + max(0, 6 - dist)
        lines = [_seg(_arc(d, off, A, B, C), ARC, False, "Cup"),
                 _seg([(_dt(d, C.i + off), C.price), (_dt(d, D.i + off), D.price), (_dt(d, -1), close)],
                      ARC, False, "Handle"),
                 _seg([(_dt(d, A.i + off), A.price), (_dt(d, -1), A.price)], NECK, False, "Rim / resistance")]
        return _base("Cup & Handle", score, entry, D.price * 0.995, _status(close, entry, _last(d, "VolRatio")),
                     f"Cup depth {depth * 100:.1f}% over {cup_len} bars | handle {handle_depth * 100:.1f}%",
                     target=C.price + (A.price - B.price),
                     extra={"points": [(_dt(d, p.i + off), p.price) for p in (A, B, C, D)], "lines": lines})
    return None


def detect_flat_base(d, rs_rating=None):
    if len(d) < 220 or not (_last(d, "Close") > _last(d, "SMA200")):
        return None
    close = _last(d, "Close")
    for n in (25, 35, 50):
        base = d.iloc[-n:]
        hi, lo = base["High"].max(), base["Low"].min()
        rng = (hi - lo) / hi
        if rng > 0.15:
            continue
        prior_low = d["Low"].iloc[-n - 80:-n].min()
        if base["Close"].iloc[0] < prior_low * 1.2:
            continue
        if close < hi * 0.95:
            continue
        stop = max(lo, d["Low"].iloc[-10:].min())
        entry = hi * 1.001
        score = 55 + (15 - rng * 100) * 2 + n / 5
        lines = [_hline(d, -n, hi, LINE, False, "Base top"), _hline(d, -n, lo, LINE, False, "Base bottom")]
        return _base("Flat Base", score, entry, stop * 0.995, _status(close, entry, _last(d, "VolRatio")),
                     f"{n}-bar base, range {rng * 100:.1f}%", target=entry * (1 + max(rng, 0.10) * 2),
                     extra={"lines": lines})
    return None


def _pole_and_flag(d, fl, min_gain=0.15):
    """Pole = strong advance in the 20 bars before a `fl`-bar consolidation."""
    flag = d.iloc[-fl:]
    pre = d.iloc[-fl - 20:-fl]
    pole_hi_pos = int(pre["High"].values.argmax())
    pole_hi = pre["High"].iloc[pole_hi_pos]
    pole_lo_pos = int(pre["Low"].iloc[:pole_hi_pos + 1].values.argmin())
    pole_lo = pre["Low"].iloc[pole_lo_pos]
    gain = pole_hi / pole_lo - 1
    if gain < min_gain or flag["High"].max() > pole_hi * 1.02:
        return None
    base = len(d) - fl - 20
    return {"flag": flag, "pole_hi": pole_hi, "pole_lo": pole_lo, "gain": gain,
            "pole_lo_i": base + pole_lo_pos, "pole_hi_i": base + pole_hi_pos}


def detect_bull_flag(d, rs_rating=None):
    """Flag: sharp pole, then a tight parallel / slightly down-sloping channel."""
    if len(d) < 80 or _last(d, "Close") < _last(d, "SMA50"):
        return None
    close = _last(d, "Close")
    best = None
    for fl in range(5, 16):
        p = _pole_and_flag(d, fl)
        if not p:
            continue
        flag = p["flag"]
        f_hi, f_lo = flag["High"].max(), flag["Low"].min()
        rng = (f_hi - f_lo) / f_hi
        retr = (p["pole_hi"] - f_lo) / (p["pole_hi"] - p["pole_lo"])
        if rng > 0.12 or retr > 0.5:
            continue
        x = np.arange(fl)
        mh, _ = _fit_line(x, flag["High"])
        ml, _ = _fit_line(x, flag["Low"])
        if mh > 0.002 * f_hi or abs(mh - ml) > 0.004 * f_hi:   # must be flat/down and roughly parallel
            continue
        vol_dry = flag["Volume"].mean() < d["Volume"].iloc[-fl - 20:-fl].mean()
        score = 55 + p["gain"] * 60 + (12 - rng * 100) * 1.5 + (8 if vol_dry else 0)
        if best is None or score > best[0]:
            best = (score, fl, p, rng)
    if not best:
        return None
    score, fl, p, rng = best
    flag = p["flag"]
    x = np.arange(fl)
    mh, bh = _fit_line(x, flag["High"])
    ml, bl = _fit_line(x, flag["Low"])
    off = len(d) - fl
    upper_now = mh * (fl - 1) + bh
    entry = max(upper_now, flag["High"].iloc[-3:].max()) * 1.001
    lines = [_seg([(_dt(d, p["pole_lo_i"]), p["pole_lo"]), (_dt(d, p["pole_hi_i"]), p["pole_hi"])], LINE2, False,
                  "Pole"),
             _seg(_line_pts(d, off, 0, fl - 1, mh, bh), LINE, False, "Flag top"),
             _seg(_line_pts(d, off, 0, fl - 1, ml, bl), LINE, False, "Flag bottom")]
    return _base("Bull Flag", score, entry, flag["Low"].min() * 0.995, _status(close, entry, _last(d, "VolRatio")),
                 f"Pole +{p['gain'] * 100:.0f}% | {fl}-bar flag, range {rng * 100:.1f}%",
                 target=flag["Low"].min() + (p["pole_hi"] - p["pole_lo"]), extra={"lines": lines})


def detect_pennant(d, rs_rating=None):
    """Pennant: sharp pole, then a small symmetrical triangle (lower highs + higher lows)."""
    if len(d) < 80 or _last(d, "Close") < _last(d, "SMA50"):
        return None
    close = _last(d, "Close")
    for fl in range(6, 21):
        p = _pole_and_flag(d, fl)
        if not p:
            continue
        flag = p["flag"]
        x = np.arange(fl)
        mh, bh = _fit_line(x, flag["High"])
        ml, bl = _fit_line(x, flag["Low"])
        width0, width1 = bh - bl, (mh - ml) * (fl - 1) + (bh - bl)
        if not (mh < 0 and ml > 0 and width1 < width0 * 0.6):
            continue
        if (p["pole_hi"] - flag["Low"].min()) / (p["pole_hi"] - p["pole_lo"]) > 0.5:
            continue
        off = len(d) - fl
        upper_now = mh * (fl - 1) + bh
        entry = max(upper_now, close) * 1.002 if close <= upper_now * 1.03 else None
        if entry is None:
            continue
        lines = [_seg([(_dt(d, p["pole_lo_i"]), p["pole_lo"]), (_dt(d, p["pole_hi_i"]), p["pole_hi"])], LINE2,
                      False, "Pole"),
                 _seg(_line_pts(d, off, 0, fl - 1, mh, bh), LINE, False, "Pennant top"),
                 _seg(_line_pts(d, off, 0, fl - 1, ml, bl), LINE, False, "Pennant bottom")]
        score = 60 + p["gain"] * 60 + (1 - width1 / width0) * 15
        return _base("Bull Pennant", score, entry, (ml * (fl - 1) + bl) * 0.995,
                     _status(close, entry, _last(d, "VolRatio")),
                     f"Pole +{p['gain'] * 100:.0f}% | {fl}-bar pennant, converging {(1 - width1 / width0) * 100:.0f}%",
                     target=entry + (p["pole_hi"] - p["pole_lo"]), extra={"lines": lines})
    return None


def detect_falling_wedge(d, rs_rating=None):
    """Falling wedge: two down-sloping, converging trendlines; bullish on a break of the upper line."""
    if len(d) < 220:
        return None
    close = _last(d, "Close")
    # bullish context: long-term trend still up (wedge = pullback) or price back above the 200 SMA
    if not (close > _last(d, "SMA200") * 0.97 or d["SMA200"].iloc[-1] > d["SMA200"].iloc[-40]):
        return None
    for win in (40, 60, 90):
        w = d.iloc[-win:]
        off = len(d) - win
        piv = zigzag(w["High"].values, w["Low"].values, 0.035)[:-1]
        hs = [p for p in piv if p.kind == "H"]
        ls = [p for p in piv if p.kind == "L"]
        if len(hs) < 2 or len(ls) < 2 or len(hs) + len(ls) < 5:
            continue
        mh, bh = _fit_line([p.i for p in hs], [p.price for p in hs])
        ml, bl = _fit_line([p.i for p in ls], [p.price for p in ls])
        if not (mh < 0 and ml < 0 and mh < ml):            # both falling, upper falls faster => converging
            continue
        # every touch must sit close to its trendline (clean, well-defined wedge)
        if max(abs(p.price - (mh * p.i + bh)) / p.price for p in hs) > 0.025:
            continue
        if max(abs(p.price - (ml * p.i + bl)) / p.price for p in ls) > 0.025:
            continue
        x0 = min(hs[0].i, ls[0].i)
        x1 = win - 1
        if x1 - x0 < win * 0.6:
            continue
        width0, width1 = (mh * x0 + bh) - (ml * x0 + bl), (mh * x1 + bh) - (ml * x1 + bl)
        if width1 <= 0 or width1 > width0 * 0.65:           # must converge meaningfully, not crossed
            continue
        decline = (hs[0].price - min(p.price for p in ls)) / hs[0].price
        if decline < 0.08:
            continue
        upper_now = mh * x1 + bh
        if not (upper_now * 0.97 <= close <= upper_now * 1.04):
            continue
        entry = upper_now * 1.005 if close <= upper_now else d["High"].iloc[-1] * 1.001
        lines = [_seg(_line_pts(d, off, x0, x1, mh, bh), LINE, False, "Wedge top"),
                 _seg(_line_pts(d, off, x0, x1, ml, bl), LINE, False, "Wedge bottom")]
        score = 60 + min(15, decline * 60) + (10 if close > upper_now else 0) + (5 if close > _last(d, "EMA21") else 0)
        return _base("Falling Wedge", score, entry, ls[-1].price * 0.995, _status(close, entry, _last(d, "VolRatio")),
                     f"{win}-bar falling wedge, {len(hs)} highs / {len(ls)} lows, {decline * 100:.0f}% decline",
                     target=hs[0].price, extra={"lines": lines})
    return None


def detect_double_bottom(d, rs_rating=None):
    if len(d) < 100:
        return None
    w = d.iloc[-150:]
    off = len(d) - len(w)
    piv = zigzag(w["High"].values, w["Low"].values, 0.05)
    close = _last(d, "Close")
    for k in range(len(piv) - 3, max(-1, len(piv) - 5), -1):
        if k < 0:
            break
        L1, H, L2 = piv[k:k + 3]
        if [p.kind for p in (L1, H, L2)] != ["L", "H", "L"]:
            continue
        if not (L1.price * 0.97 <= L2.price <= L1.price * 1.04 and L2.i - L1.i >= 15 and H.price >= L1.price * 1.10):
            continue
        if close < L2.price or close > H.price * 1.05 or close < H.price * 0.92:
            continue
        entry = H.price * 1.001
        score = 55 + (H.price / L1.price - 1) * 100 + (10 if L2.price >= L1.price else 0)
        start = max(0, L1.i - 10)
        lines = [_seg([(_dt(d, start + off), w["High"].iloc[start])] + [(_dt(d, p.i + off), p.price) for p in (L1, H, L2)]
                      + [(_dt(d, -1), close)], LINE, False, "W"),
                 _hline(d, H.i + off, H.price, NECK, True, "Neckline")]
        return _base("Double Bottom", score, entry, L2.price * 0.995, _status(close, entry, _last(d, "VolRatio")),
                     f"W bottom: lows {L1.price:.1f} / {L2.price:.1f}, neckline {H.price:.1f}",
                     target=H.price + (H.price - L1.price), extra={"lines": lines})
    return None


def detect_triple_bottom(d, rs_rating=None):
    """Three comparable lows separated by recoveries, with a defined neckline breakout level."""
    if len(d) < 120:
        return None
    w = d.iloc[-180:]
    off = len(d) - len(w)
    piv = zigzag(w["High"].values, w["Low"].values, 0.045)
    close = _last(d, "Close")
    # Search recent confirmed L-H-L-H-L sequences; the last swing can still be developing.
    first = max(0, len(piv) - 12)
    for i in range(len(piv) - 5, first - 1, -1):
        seq = piv[i:i + 5]
        if len(seq) != 5 or [p.kind for p in seq] != ["L", "H", "L", "H", "L"]:
            continue
        L1, H1, L2, H2, L3 = seq
        lows = [L1.price, L2.price, L3.price]
        support = float(np.median(lows))
        low_spread = (max(lows) - min(lows)) / support
        neckline = max(H1.price, H2.price)
        peak_spread = abs(H1.price - H2.price) / neckline
        depth = (neckline - support) / support
        if low_spread > 0.05 or peak_spread > 0.07 or depth < 0.08:
            continue
        if min(L2.i - L1.i, L3.i - L2.i) < 10 or L3.i - L1.i > 150:
            continue
        # Reject a breakdown below support or a move already extended far above resistance.
        if close < min(lows) * 0.985 or close < neckline * 0.90 or close > neckline * 1.06:
            continue

        entry = neckline * 1.001
        stop = min(lows) * 0.99
        near_bonus = max(0.0, 7.0 - max(0.0, (neckline - close) / neckline * 100))
        score = (57 + min(15.0, depth * 70) + max(0.0, 8.0 - low_spread * 120)
                 + max(0.0, 5.0 - peak_spread * 60) + near_bonus
                 + (5 if close > neckline else 0))
        points = [(p.i + off, p.price) for p in seq]
        lines = [
            _seg([(_dt(d, idx), price) for idx, price in points], LINE, False, "Triple-bottom swings"),
            _hline(d, L1.i + off, support, ARC, True, "Support zone"),
            _hline(d, H1.i + off, neckline, NECK, True, "Neckline"),
        ]
        notes = (f"Three lows near {support:.2f} (spread {low_spread * 100:.1f}%), "
                 f"neckline {neckline:.2f}; breakout level is above neckline")
        target = neckline + (neckline - support)
        return _base("Triple Bottom", score, entry, stop,
                     _status(close, entry, _last(d, "VolRatio")), notes,
                     target=target, extra={"lines": lines})
    return None


def detect_ascending_triangle(d, rs_rating=None):
    if len(d) < 100:
        return None
    w = d.iloc[-90:]
    off = len(d) - len(w)
    piv = zigzag(w["High"].values, w["Low"].values, 0.03)[:-1]
    hs = [p for p in piv if p.kind == "H"][-3:]
    ls = [p for p in piv if p.kind == "L"][-3:]
    if len(hs) < 2 or len(ls) < 2:
        return None
    res = max(p.price for p in hs)
    if min(p.price for p in hs) < res * 0.975:
        return None
    if not all(ls[k].price > ls[k - 1].price for k in range(1, len(ls))):
        return None
    close = _last(d, "Close")
    if close < res * 0.96 or close > res * 1.04:
        return None
    entry = res * 1.001
    height = res - ls[0].price
    ml, bl = _fit_line([p.i for p in ls], [p.price for p in ls])
    x1 = len(w) - 1
    lines = [_seg([(_dt(d, hs[0].i + off), res), (_dt(d, -1), res)], NECK, False, "Flat resistance"),
             _seg(_line_pts(d, off, ls[0].i, x1, ml, bl), LINE, False, "Rising support")]
    score = 60 + len(hs) * 5 + len(ls) * 5
    return _base("Ascending Triangle", score, entry, ls[-1].price * 0.995, _status(close, entry, _last(d, "VolRatio")),
                 f"Flat resistance {res:.1f} touched {len(hs)}×, {len(ls)} rising lows", target=res + height,
                 extra={"lines": lines})


def detect_inverse_hs(d, rs_rating=None):
    """Inverse head & shoulders: three troughs, middle lowest, shoulders roughly equal; buy the neckline break."""
    if len(d) < 100:
        return None
    w = d.iloc[-180:]
    off = len(d) - len(w)
    piv = zigzag(w["High"].values, w["Low"].values, 0.04)
    close = _last(d, "Close")
    for k in range(len(piv) - 5, max(-1, len(piv) - 8), -1):
        if k < 0:
            break
        LS, H1, HD, H2, RS = piv[k:k + 5]
        if [p.kind for p in (LS, H1, HD, H2, RS)] != ["L", "H", "L", "H", "L"]:
            continue
        if not (HD.price < LS.price * 0.97 and HD.price < RS.price * 0.97):
            continue
        if abs(LS.price - RS.price) / LS.price > 0.10:
            continue
        if not (0.5 <= (HD.i - LS.i) / max(RS.i - HD.i, 1) <= 2.0):   # rough symmetry
            continue
        m = (H2.price - H1.price) / (H2.i - H1.i)
        b = H1.price - m * H1.i
        x1 = len(w) - 1
        neck_now = m * x1 + b
        if abs(m * (H2.i - H1.i)) / H1.price > 0.12:                  # neckline not too steep
            continue
        if not (neck_now * 0.93 <= close <= neck_now * 1.05) or close < RS.price:
            continue
        entry = neck_now * 1.003
        depth = neck_now - HD.price
        start = max(0, LS.i - 8)
        lines = [_seg([(_dt(d, start + off), w["High"].iloc[start])] + [(_dt(d, p.i + off), p.price)
                                                                        for p in (LS, H1, HD, H2, RS)]
                      + [(_dt(d, -1), close)], LINE, False, "Inverse H&S"),
                 _seg([(_dt(d, H1.i + off), H1.price), (_dt(d, -1), neck_now)], NECK, True, "Neckline")]
        score = 62 + min(18, depth / neck_now * 80) + (10 if close > neck_now else 0)
        return _base("Inverse Head & Shoulders", score, entry, RS.price * 0.995,
                     _status(close, entry, _last(d, "VolRatio")),
                     f"Head {HD.price:.1f}, shoulders {LS.price:.1f}/{RS.price:.1f}, neckline {neck_now:.1f}",
                     target=neck_now + depth, extra={"lines": lines})
    return None


def detect_htf(d, rs_rating=None):
    if len(d) < 80:
        return None
    for cons in range(10, 26, 3):
        run = d.iloc[-cons - 40:-cons]
        flag = d.iloc[-cons:]
        lo, hi = run["Low"].min(), run["High"].max()
        lo_i, hi_i = int(run["Low"].values.argmin()), int(run["High"].values.argmax())
        if lo_i > hi_i or hi / lo < 1.9:
            continue
        pull = (hi - flag["Low"].min()) / hi
        if pull > 0.25 or flag["High"].max() > hi * 1.03:
            continue
        c = _last(d, "Close")
        entry = max(hi, flag["High"].max()) * 1.001
        base = len(d) - cons - 40
        lines = [_seg([(_dt(d, base + lo_i), lo), (_dt(d, base + hi_i), hi)], LINE2, False, "Pole"),
                 _hline(d, -cons, flag["High"].max(), LINE, False, "Flag top"),
                 _hline(d, -cons, flag["Low"].min(), LINE, False, "Flag bottom")]
        return _base("High Tight Flag", 80, entry, flag["Low"].min() * 0.995, _status(c, entry, _last(d, "VolRatio")),
                     f"+{(hi / lo - 1) * 100:.0f}% run, {pull * 100:.0f}% pullback over {cons} bars",
                     extra={"lines": lines})
    return None


PATTERNS = {
    "Bull Flag": (detect_bull_flag, "Flag: 15%+ pole, then a tight parallel channel; buy the break of the flag top"),
    "Bull Pennant": (detect_pennant, "Pennant: 15%+ pole, then a small converging triangle"),
    "Falling Wedge": (detect_falling_wedge, "Wedge: two falling, converging trendlines; buy the upper-line break"),
    "Ascending Triangle": (detect_ascending_triangle, "Flat resistance with rising lows"),
    "Cup & Handle": (detect_cup_handle, "O'Neil cup (12-40% deep) with a shallow upper-half handle"),
    "Inverse Head & Shoulders": (detect_inverse_hs, "Three troughs, lowest in the middle; buy the neckline break"),
    "Double Bottom": (detect_double_bottom, "W pattern with matching lows; buy at neckline"),
    "Triple Bottom": (detect_triple_bottom, "Three comparable support tests; breakout above the neckline confirms"),
    "Flat Base": (detect_flat_base, "≤15% sideways base after a 20%+ advance"),
    "High Tight Flag": (detect_htf, "90%+ run in ≤8 weeks, ≤25% tight pullback"),
}

SWING = {
    "VCP": (detect_vcp, "Mark Minervini volatility contraction: tighter pullbacks + volume dry-up near pivot"),
    "Minervini Trend Template": (detect_trend_template, "All 8 Stage-2 trend template criteria"),
    "Pocket Pivot": (detect_pocket_pivot, "Up-day volume above the largest down-volume of 10 days"),
    "52W High Breakout": (detect_52w_breakout, "New 52-week high on 1.5×+ volume"),
    "Bollinger Squeeze": (detect_bb_squeeze, "Band width at 120-bar low in an uptrend"),
    "21 EMA Pullback": (detect_ema_pullback, "Low-risk pullback to rising 21 EMA"),
    "Weekly Trend / Daily Pullback": (detect_weekly_trend_pullback,
                                      "Rising completed 30-week trend, RS leadership, daily pullback and reclaim"),
    "Inside Bar / NR7": (detect_inside_nr7, "Volatility compression bar in uptrend"),
    "Stage 2 Breakout": (detect_stage2, "Weinstein: crosses above rising 30-week MA on volume"),
    "Golden Cross": (detect_golden_cross, "50 SMA crossing above 200 SMA"),
    "Supertrend Buy": (detect_supertrend, "Supertrend(10,3) bullish flip above 50 SMA"),
}
