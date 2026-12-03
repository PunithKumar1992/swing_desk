"""Trendline and resistance breakout scans (bullish, fresh breakouts only).

Every scan fires only when TODAY's close breaks the line or level and YESTERDAY's close was still inside it, with
volume at least 1.2x its 50-day average. Lines and levels are built from completed zig-zag swing points, and a line is
discarded if price poked through it earlier (a line price already crossed is not resistance). Same hit shape as the
other scans: setup, score, entry (breakout close), stop, status, notes, optional measured-move target, drawing lines.
"""
from __future__ import annotations

import numpy as np

from .patterns import LINE, LINE2, NECK, _base, _dt, _fit_line, _hline, _last, _line_pts, _seg, zigzag

MIN_VOL_RATIO = 1.2
BREAK_BUFFER = 0.002      # close must clear the line by 0.2%
LINE_TOLERANCE = 0.015    # a swing high within 1.5% of a line / level counts as a touch


def _swings(d, lookback: int, pct: float):
    """Window, its offset into d, and the COMPLETED swing points (the last, still-running extreme is dropped)."""
    w = d.iloc[-lookback:]
    off = len(d) - len(w)
    piv = zigzag(w["High"].values, w["Low"].values, pct)
    return w, off, piv[:-1]


def _volume_ok(d) -> float | None:
    vr = d["VolRatio"].iloc[-1] if "VolRatio" in d else np.nan
    return float(vr) if vr == vr and vr >= MIN_VOL_RATIO else None


def _stop(d, level: float) -> float:
    """Just under the breakout line/level or today's low (whichever is lower), but never wider than 2.5 ATR."""
    atr = _last(d, "ATR")
    c, l = _last(d, "Close"), _last(d, "Low")
    return max(min(l, level) - 0.5 * atr, c - 2.5 * atr)


def _score(touches: int, vr: float, rs_rating) -> float:
    return 58 + min(12, touches * 4) + min(14, (vr - 1) * 8) + (6 if rs_rating is not None and rs_rating >= 80 else 0)


def _fresh(c, c_prev, level, level_prev) -> bool:
    return c > level * (1 + BREAK_BUFFER) and c_prev <= level_prev * 1.001


# ------------------------------------------------------------------ falling trendline (shared by two scans)
def _falling_line(d, lookback=130, pct=0.04):
    """Best descending line through two swing highs: nothing between them (or since) may poke above it."""
    if len(d) < 90:
        return None
    w, off, piv = _swings(d, lookback, pct)
    H = [p for p in piv if p.kind == "H"]
    if len(H) < 2:
        return None
    hi, cl, n = w["High"].values, w["Close"].values, len(w)
    best = None
    for i in range(len(H) - 1):
        for j in range(i + 1, len(H)):
            a, b = H[i], H[j]
            if b.i - a.i < 8 or b.price >= a.price:
                continue
            m = (b.price - a.price) / (b.i - a.i)
            bb = a.price - m * a.i
            xs = np.arange(a.i, n - 1)
            if (hi[a.i:n - 1] > (m * xs + bb) * 1.01).any():
                continue  # price already pushed through this line
            if abs(m * (n - 1 - a.i)) / a.price > 0.5:
                continue  # unrealistically steep
            touches = sum(1 for p in H if abs(p.price - (m * p.i + bb)) / (m * p.i + bb) <= LINE_TOLERANCE)
            key = (touches, b.i)
            if best is None or key > best["key"]:
                best = {"key": key, "m": m, "b": bb, "a": a, "bp": b, "touches": touches, "w": w, "off": off, "cl": cl, "n": n}
    return best


def downtrend_trendline_breakout(d, rs_rating=None):
    ln = _falling_line(d)
    vr = _volume_ok(d)
    if not ln or vr is None:
        return None
    n, m, b, cl = ln["n"], ln["m"], ln["b"], ln["cl"]
    today, prev = m * (n - 1) + b, m * (n - 2) + b
    if not _fresh(cl[-1], cl[-2], today, prev) or cl[-1] > today * 1.06:
        return None
    c = cl[-1]
    lines = [_seg(_line_pts(d, ln["off"], ln["a"].i, n - 1, m, b), LINE, False, "Downtrend line")]
    return _base("Downtrend Trendline Breakout", _score(ln["touches"], vr, rs_rating), c, _stop(d, today), "Breakout",
                 f"Closed above a falling trendline ({ln['touches']} swing-high touches over {n - 1 - ln['a'].i} bars) "
                 f"at {today:.2f} on {vr:.1f}x volume",
                 extra={"lines": lines})


def descending_channel_breakout(d, rs_rating=None):
    """Falling trendline plus a roughly parallel falling lower line: a channel, broken on the upside."""
    ln = _falling_line(d, lookback=110, pct=0.035)
    vr = _volume_ok(d)
    if not ln or vr is None:
        return None
    n, m, b, cl, w, off = ln["n"], ln["m"], ln["b"], ln["cl"], ln["w"], ln["off"]
    piv = zigzag(w["High"].values, w["Low"].values, 0.035)[:-1]
    lows = [p for p in piv if p.kind == "L" and p.i >= ln["a"].i]
    if len(lows) < 2:
        return None
    p1, p2 = lows[-2], lows[-1]
    if p2.i - p1.i < 6 or p2.price >= p1.price:
        return None
    m2 = (p2.price - p1.price) / (p2.i - p1.i)
    if m >= 0 or m2 >= 0 or not 0.5 <= m2 / m <= 1.6:
        return None  # lines must both fall at a similar rate
    b2 = p1.price - m2 * p1.i
    today, prev = m * (n - 1) + b, m * (n - 2) + b
    if not _fresh(cl[-1], cl[-2], today, prev) or cl[-1] > today * 1.06:
        return None
    width = (today - (m2 * (n - 1) + b2)) / today
    if not 0.04 <= width <= 0.30:
        return None
    c = cl[-1]
    lines = [_seg(_line_pts(d, off, ln["a"].i, n - 1, m, b), LINE, False, "Channel top"),
             _seg(_line_pts(d, off, p1.i, n - 1, m2, b2), LINE2, True, "Channel bottom")]
    return _base("Descending Channel Breakout", _score(ln["touches"] + 1, vr, rs_rating), c, _stop(d, today), "Breakout",
                 f"Closed above the top of a falling channel ({width * 100:.0f}% wide) at {today:.2f} on {vr:.1f}x volume",
                 target=c + (today - (m2 * (n - 1) + b2)), extra={"lines": lines})


# ------------------------------------------------------------------ horizontal resistance
def resistance_breakout(d, rs_rating=None):
    """A price level rejected at least twice (swing highs within 1.5%), then cleared on volume."""
    if len(d) < 120:
        return None
    vr = _volume_ok(d)
    if vr is None:
        return None
    w, off, piv = _swings(d, 200, 0.04)
    H = [p for p in piv if p.kind == "H"]
    if len(H) < 2:
        return None
    hi, cl, lo, n = w["High"].values, w["Close"].values, w["Low"].values, len(w)
    best = None
    for p in H:
        members = [q for q in H if abs(q.price - p.price) / p.price <= LINE_TOLERANCE]
        if len(members) < 2:
            continue
        first, last = min(q.i for q in members), max(q.i for q in members)
        if last - first < 5:
            continue
        level = max(q.price for q in members)
        if hi[first:n - 1].max() > level * 1.012:
            continue  # price already traded clearly above: not resistance any more
        if not _fresh(cl[-1], cl[-2], level, level) or cl[-1] > level * 1.06:
            continue
        key = (len(members), last)
        if best is None or key > best[0]:
            best = (key, level, first, len(members))
    if best is None:
        return None
    _, level, first, touches = best
    c = cl[-1]
    base_low = lo[first:].min()
    lines = [_hline(d, first + off - len(d), level, NECK, True, f"Resistance {level:.2f}")]
    return _base("Resistance Breakout", _score(touches, vr, rs_rating), c, _stop(d, level), "Breakout",
                 f"Closed above resistance at {level:.2f}, rejected {touches}x over {n - 1 - first} bars, on {vr:.1f}x volume",
                 target=c + (level - base_low), extra={"lines": lines})


def range_breakout(d, rs_rating=None):
    """Sideways rectangle (top and bottom each tested twice) broken upward. Tries 25-80 bar ranges."""
    if len(d) < 120:
        return None
    vr = _volume_ok(d)
    if vr is None:
        return None
    hi, lo, cl = d["High"].values, d["Low"].values, d["Close"].values
    if cl[-1] <= _last(d, "SMA50"):
        return None  # only ranges in stocks that are not in a downtrend
    for N in (25, 40, 60, 80):
        top, bot = hi[-N - 1:-1].max(), lo[-N - 1:-1].min()
        height = (top - bot) / bot
        if height > 0.18 or height < 0.04:
            continue
        top_hits = np.flatnonzero(hi[-N - 1:-1] >= top * 0.985)
        bot_hits = np.flatnonzero(lo[-N - 1:-1] <= bot * 1.015)
        # two separate tests of each side (not just consecutive bars of the same test)
        if len(top_hits) < 2 or top_hits[-1] - top_hits[0] < 4 or len(bot_hits) < 2 or bot_hits[-1] - bot_hits[0] < 4:
            continue
        if not _fresh(cl[-1], cl[-2], top, top) or cl[-1] > top * 1.06:
            continue
        lines = [_hline(d, -N - 1, top, NECK, True, "Range top"), _hline(d, -N - 1, bot, LINE2, True, "Range bottom")]
        return _base("Range Breakout", _score(2, vr, rs_rating), cl[-1], _stop(d, top), "Breakout",
                     f"Closed above a {N}-bar sideways range ({height * 100:.0f}% tall, top {top:.2f}) on {vr:.1f}x volume",
                     target=cl[-1] + (top - bot), extra={"lines": lines})
    return None


def symmetrical_triangle_breakout(d, rs_rating=None):
    """Lower highs and higher lows squeezing into an apex, broken above the falling upper line."""
    if len(d) < 120:
        return None
    vr = _volume_ok(d)
    if vr is None:
        return None
    w, off, piv = _swings(d, 90, 0.03)
    H, L = [p for p in piv if p.kind == "H"], [p for p in piv if p.kind == "L"]
    if len(H) < 2 or len(L) < 2:
        return None
    h1, h2, l1, l2 = H[-2], H[-1], L[-2], L[-1]
    if not (h2.price < h1.price and l2.price > l1.price) or min(h2.i - h1.i, l2.i - l1.i) < 5:
        return None
    mu, bu = _fit_line([h1.i, h2.i], [h1.price, h2.price])
    ml, bl = _fit_line([l1.i, l2.i], [l1.price, l2.price])
    n, cl, hi = len(w), w["Close"].values, w["High"].values
    start = min(h1.i, l1.i)
    width0 = (mu * start + bu) - (ml * start + bl)
    width_now = (mu * (n - 1) + bu) - (ml * (n - 1) + bl)
    if width0 <= 0 or n - 1 - start < 15 or not 0.15 * width0 <= width_now <= 0.7 * width0:
        return None  # not squeezing enough, or already at the apex (breakouts there are unreliable)
    upper_today, upper_prev = mu * (n - 1) + bu, mu * (n - 2) + bu
    if (hi[h2.i + 1:n - 1] > (mu * np.arange(h2.i + 1, n - 1) + bu) * 1.01).any():
        return None
    if not _fresh(cl[-1], cl[-2], upper_today, upper_prev) or cl[-1] > upper_today * 1.06:
        return None
    lines = [_seg(_line_pts(d, off, start, n - 1, mu, bu), LINE, False, "Triangle top"),
             _seg(_line_pts(d, off, start, n - 1, ml, bl), LINE2, False, "Triangle bottom")]
    return _base("Symmetrical Triangle Breakout", _score(2, vr, rs_rating), cl[-1], _stop(d, upper_today), "Breakout",
                 f"Closed above the upper line of a symmetrical triangle ({width_now / width0 * 100:.0f}% of its original "
                 f"width) at {upper_today:.2f} on {vr:.1f}x volume",
                 target=cl[-1] + width0, extra={"lines": lines})


TRENDLINE = {
    "Downtrend Trendline Breakout": (downtrend_trendline_breakout, "Close above a falling trendline through 2+ swing highs, on volume"),
    "Resistance Breakout": (resistance_breakout, "Close above a level rejected 2+ times, on volume"),
    "Range Breakout": (range_breakout, "Close above a 25-80 bar sideways rectangle, on volume"),
    "Symmetrical Triangle Breakout": (symmetrical_triangle_breakout, "Upside break of converging lower highs / higher lows"),
    "Descending Channel Breakout": (descending_channel_breakout, "Close above the top of a falling parallel channel"),
}
