"""Bullish scanner-app style scans: candlesticks, momentum, moving averages, price/volume,
breakouts, and F&O / delivery based scans (these use NSE data passed in via `ctx`)."""

from .patterns import LINE, NECK, _base, _dt, _hline, _last, _seg


def _o(d, i=-1):
    r = d.iloc[i]
    return float(r.Open), float(r.High), float(r.Low), float(r.Close)


def _body(o, c):
    return abs(c - o)


def _downtrend(d, n=5):
    """Short-term decline into the signal bar (reversal patterns need something to reverse)."""
    return d["Close"].iloc[-n - 1] > d["Close"].iloc[-2] or d["Close"].iloc[-2] < _last(d, "SMA20")


def _candle_plan(d, name, notes, score, low=None):
    o, h, l, c = _o(d)
    low = l if low is None else low
    stop = max(low * 0.997, c - 2.5 * _last(d, "ATR"))
    lines = [_seg([(_dt(d, -3), h), (_dt(d, -1), h)], LINE, True, "Signal high")]
    return _base(name, score, h * 1.001, stop, "Buy above signal high", notes, extra={"lines": lines})


# ------------------------------------------------------------------ candlesticks
def bullish_engulfing(d, rs_rating=None):
    if len(d) < 30:
        return None
    po, ph, pl, pc = _o(d, -2)
    o, h, l, c = _o(d)
    if pc < po and c > o and o <= pc and c >= po and _body(o, c) > _body(po, pc) * 1.1 and _downtrend(d):
        hit = _candle_plan(d, "Bullish Engulfing", "Green body engulfs prior red body after a pullback",
                           62 + min(15, _body(o, c) / _last(d, "ATR") * 8), min(l, pl))
        hit["extra"]["boxes"] = [{"from": _dt(d, -2), "to": _dt(d, -1), "low": min(pl, l),
                                   "high": max(ph, h), "color": "#fbbf24"}]
        return hit
    return None


def hammer(d, rs_rating=None):
    if len(d) < 30:
        return None
    o, h, l, c = _o(d)
    rng = h - l
    if rng <= 0:
        return None
    lower = min(o, c) - l
    upper = h - max(o, c)
    if lower >= 2 * _body(o, c) and upper <= 0.25 * rng and _body(o, c) > 0.05 * rng and _downtrend(d):
        return _candle_plan(d, "Hammer", f"Long lower wick ({lower / rng * 100:.0f}% of range) after decline",
                            60 + (8 if c > o else 0))
    return None


def morning_star(d, rs_rating=None):
    if len(d) < 30:
        return None
    o1, h1, l1, c1 = _o(d, -3)
    o2, h2, l2, c2 = _o(d, -2)
    o3, h3, l3, c3 = _o(d, -1)
    a = _last(d, "ATR")
    if (c1 < o1 and _body(o1, c1) > 0.6 * a and _body(o2, c2) < 0.4 * _body(o1, c1) and max(o2, c2) < c1 * 1.005
            and c3 > o3 and c3 > (o1 + c1) / 2):
        return _candle_plan(d, "Morning Star", "3-bar reversal: big red, small star, strong green", 68, min(l1, l2, l3))
    return None


def piercing_line(d, rs_rating=None):
    if len(d) < 30:
        return None
    po, ph, pl, pc = _o(d, -2)
    o, h, l, c = _o(d)
    if pc < po and c > o and o < pc and (po + pc) / 2 < c < po and _downtrend(d):
        return _candle_plan(d, "Piercing Line", "Gap-down open closes above midpoint of prior red candle", 60,
                            min(l, pl))
    return None


def bullish_harami(d, rs_rating=None):
    if len(d) < 30:
        return None
    po, ph, pl, pc = _o(d, -2)
    o, h, l, c = _o(d)
    if pc < po and c > o and o > pc and c < po and _body(po, pc) > _last(d, "ATR") * 0.6 and _downtrend(d):
        return _candle_plan(d, "Bullish Harami", "Small green candle inside a large red body", 56, min(l, pl))
    return None


def bullish_marubozu(d, rs_rating=None):
    if len(d) < 30:
        return None
    o, h, l, c = _o(d)
    rng = h - l
    if c > o and rng > 0 and _body(o, c) >= 0.9 * rng and _body(o, c) > 1.2 * _last(d, "ATR"):
        return _candle_plan(d, "Bullish Marubozu", "Full-bodied green candle, no wicks — strong buying", 64)
    return None


def three_white_soldiers(d, rs_rating=None):
    if len(d) < 30:
        return None
    bars = [_o(d, i) for i in (-3, -2, -1)]
    ok = all(c > o and _body(o, c) > 0.5 * _last(d, "ATR") and (h - c) < 0.3 * (h - l) for o, h, l, c in bars)
    rising = bars[0][3] < bars[1][3] < bars[2][3] and bars[0][0] < bars[1][0] < bars[2][0]
    if ok and rising:
        return _candle_plan(d, "Three White Soldiers", "Three strong green candles closing near highs", 66, bars[0][2])
    return None


def dragonfly_doji(d, rs_rating=None):
    if len(d) < 30:
        return None
    o, h, l, c = _o(d)
    rng = h - l
    if rng > 0 and _body(o, c) <= 0.1 * rng and (h - max(o, c)) <= 0.1 * rng and _downtrend(d):
        return _candle_plan(d, "Dragonfly Doji", "Sellers pushed down, buyers closed at the high", 55)
    return None


# ------------------------------------------------------------------ momentum
def rsi_bullish(d, rs_rating=None):
    r = d["RSI"]
    if len(d) < 60 or not (r.iloc[-2] < 60 <= r.iloc[-1]) or _last(d, "Close") < _last(d, "SMA50"):
        return None
    c = _last(d, "Close")
    return _base("RSI Crossed 60", 62, d["High"].iloc[-1] * 1.001, max(d["Low"].iloc[-5:].min(), c - 2 * _last(d, "ATR")),
                 "Momentum entry", f"RSI(14) crossed above 60 → bullish momentum zone (now {r.iloc[-1]:.0f})")


def rsi_oversold_reversal(d, rs_rating=None):
    r = d["RSI"]
    if len(d) < 60 or not (r.iloc[-6:-1].min() < 30 and r.iloc[-1] > 30 and r.iloc[-1] > r.iloc[-2]):
        return None
    return _candle_plan(d, "RSI Oversold Reversal", f"RSI recovered from oversold (<30) to {r.iloc[-1]:.0f}", 55,
                        d["Low"].iloc[-6:].min())


def macd_bullish(d, rs_rating=None):
    m, s = d["MACD"], d["MACDsig"]
    if len(d) < 60 or not (m.iloc[-2] <= s.iloc[-2] and m.iloc[-1] > s.iloc[-1]):
        return None
    c = _last(d, "Close")
    above = m.iloc[-1] > 0
    return _base("MACD Bullish Crossover", 60 + (10 if above else 0), d["High"].iloc[-1] * 1.001,
                 max(d["Low"].iloc[-5:].min(), c - 2 * _last(d, "ATR")), "Triggered",
                 f"MACD crossed above signal {'above' if above else 'below'} zero line")


def macd_zero_cross(d, rs_rating=None):
    m = d["MACD"]
    if len(d) < 60 or not (m.iloc[-2] <= 0 < m.iloc[-1]):
        return None
    c = _last(d, "Close")
    return _base("MACD Zero-Line Cross", 63, c, max(d["Low"].iloc[-10:].min(), c - 2 * _last(d, "ATR")), "Triggered",
                 "MACD crossed above zero → trend turned up")


def stochastic_bullish(d, rs_rating=None):
    if len(d) < 40:
        return None
    lo, hi = d["Low"].rolling(14).min(), d["High"].rolling(14).max()
    k = (100 * (d["Close"] - lo) / (hi - lo)).rolling(3).mean()
    dd = k.rolling(3).mean()
    if k.iloc[-2] <= dd.iloc[-2] and k.iloc[-1] > dd.iloc[-1] and k.iloc[-2] < 25:
        return _candle_plan(d, "Stochastic Bullish Cross", f"%K crossed %D from oversold ({k.iloc[-2]:.0f})", 56,
                            d["Low"].iloc[-5:].min())
    return None


def adx_trend(d, rs_rating=None):
    a = d["ADX"]
    if len(d) < 60 or not (a.iloc[-2] < 25 <= a.iloc[-1] and d["+DI"].iloc[-1] > d["-DI"].iloc[-1]):
        return None
    c = _last(d, "Close")
    return _base("ADX Trend Strength", 60, c, max(d["Low"].iloc[-10:].min(), c - 2 * _last(d, "ATR")), "Triggered",
                 "ADX crossed 25 with +DI > -DI — new uptrend gaining strength")


# ------------------------------------------------------------------ moving averages
def _ma_cross(d, col, label, n_label):
    if len(d) < 210 or col not in d:
        return None
    c, ma = d["Close"], d[col]
    if not (c.iloc[-2] <= ma.iloc[-2] and c.iloc[-1] > ma.iloc[-1]):
        return None
    lines = [_seg(list(zip([_dt(d, i) for i in range(-60, 0)], ma.iloc[-60:])), LINE, False, n_label)]
    return _base(label, 58 + (8 if d["VolRatio"].iloc[-1] > 1.3 else 0), d["High"].iloc[-1] * 1.001,
                 min(d["Low"].iloc[-3:].min(), ma.iloc[-1] * 0.98), "Triggered",
                 f"Closed above {n_label} today" + (" on above-average volume" if d["VolRatio"].iloc[-1] > 1.3 else ""),
                 extra={"lines": lines})


def cross_20dma(d, rs_rating=None):
    return _ma_cross(d, "SMA20", "Price Crossed 20 DMA", "20 DMA")


def cross_50dma(d, rs_rating=None):
    return _ma_cross(d, "SMA50", "Price Crossed 50 DMA", "50 DMA")


def cross_200dma(d, rs_rating=None):
    return _ma_cross(d, "SMA200", "Price Crossed 200 DMA", "200 DMA")


def ema_9_21(d, rs_rating=None):
    if len(d) < 40:
        return None
    a, b = d["EMA9"], d["EMA21"]
    if not (a.iloc[-2] <= b.iloc[-2] and a.iloc[-1] > b.iloc[-1]):
        return None
    c = _last(d, "Close")
    return _base("EMA 9/21 Crossover", 58, d["High"].iloc[-1] * 1.001, max(d["Low"].iloc[-5:].min(),
                 c - 2 * _last(d, "ATR")), "Triggered", "9 EMA crossed above 21 EMA")


# ------------------------------------------------------------------ price & volume
def volume_shocker(d, rs_rating=None):
    if len(d) < 30:
        return None
    v20 = d["Volume"].iloc[-21:-1].mean()
    vr = d["Volume"].iloc[-1] / v20 if v20 else 0
    if vr < 3 or d["Close"].iloc[-1] <= d["Close"].iloc[-2]:
        return None
    o, h, l, c = _o(d)
    return _base("Volume Shocker", 60 + min(25, vr * 3), c, max(l * 0.997, c - 2 * _last(d, "ATR")), "Triggered",
                 f"Volume {vr:.1f}× 20-day average with price up {(c / d['Close'].iloc[-2] - 1) * 100:.1f}%")


def price_volume_breakout(d, rs_rating=None):
    if len(d) < 30:
        return None
    hh = d["High"].iloc[-21:-1].max()
    c = _last(d, "Close")
    vr = d["Volume"].iloc[-1] / d["Volume"].iloc[-21:-1].mean()
    if c <= hh or vr < 2:
        return None
    return _base("Price-Volume Breakout", 62 + min(20, vr * 4), c, max(d["Low"].iloc[-5:].min(),
                 c - 2 * _last(d, "ATR")), "Breakout", f"Closed above 20-day high on {vr:.1f}× volume",
                 extra={"lines": [_hline(d, -21, hh, NECK, True, "20-day high")]})


def gap_up(d, rs_rating=None):
    if len(d) < 30:
        return None
    o, h, l, c = _o(d)
    ph = d["High"].iloc[-2]
    if o < ph * 1.01 or l <= ph or c < o:
        return None
    return _base("Gap Up", 60 + min(15, (o / ph - 1) * 300), h * 1.001, ph * 0.997, "Gap held",
                 f"Gapped up {(o / ph - 1) * 100:.1f}% above prior high and held the gap",
                 extra={"lines": [_seg([(_dt(d, -2), ph), (_dt(d, -1), ph)], NECK, True, "Gap")]})


def open_equals_low(d, rs_rating=None):
    if len(d) < 30:
        return None
    o, h, l, c = _o(d)
    if abs(o - l) > 0.001 * o or c <= o or c < _last(d, "SMA20"):
        return None
    return _base("Open = Low", 55, h * 1.001, l * 0.997, "Buy above high",
                 "Opened at the day's low and closed higher — buyers in control from the open")


def higher_highs_lows(d, rs_rating=None):
    if len(d) < 30:
        return None
    h, l = d["High"].iloc[-4:].values, d["Low"].iloc[-4:].values
    if all(h[i] > h[i - 1] and l[i] > l[i - 1] for i in range(1, 4)) and _last(d, "Close") > _last(d, "SMA50"):
        return _base("Higher Highs & Lows", 56, h[-1] * 1.001, l[0] * 0.997, "Trending",
                     "3 consecutive higher highs and higher lows above 50 DMA")
    return None


# ------------------------------------------------------------------ breakouts
def _hi_breakout(d, n, label):
    if len(d) < n + 2:
        return None
    prior = d["High"].iloc[-n - 1:-1]
    c = _last(d, "Close")
    if c <= prior.max():
        return None
    vr = d["VolRatio"].iloc[-1] if "VolRatio" in d else 1
    return _base(label, 58 + min(20, vr * 5), c, max(d["Low"].iloc[-5:].min(), c - 2 * _last(d, "ATR")), "Breakout",
                 f"Closed above {label.split(' ')[0]} high of {prior.max():.2f} (volume {vr:.1f}×)",
                 extra={"lines": [_hline(d, -n - 1 + int(prior.values.argmax()), prior.max(), NECK, True, "Prior high")]})


def weekly_high(d, rs_rating=None):
    return _hi_breakout(d, 5, "Weekly High Breakout")


def monthly_high(d, rs_rating=None):
    return _hi_breakout(d, 21, "Monthly High Breakout")


def three_month_high(d, rs_rating=None):
    return _hi_breakout(d, 63, "3-Month High Breakout")


def multi_year_high(d, rs_rating=None):
    if len(d) < 500:
        return None
    r = _hi_breakout(d, len(d) - 2, "Multi-Year High Breakout")
    if r:
        r["notes"] = "Highest close in the ~3 years of cached history (near all-time high)"
    return r


# ------------------------------------------------------------------ F&O / delivery (NSE data via ctx)
def _fo_scan(d, ctx, kind, label, notes_fmt):
    fo = (ctx or {}).get("fo")
    if not fo or fo.get("Build-up") != kind:
        return None
    c = _last(d, "Close")
    return _base(label, 60 + min(25, abs(fo["OI Chg %"]) / 2 + abs(fo["Price Chg %"]) * 2), d["High"].iloc[-1] * 1.001,
                 max(d["Low"].iloc[-5:].min(), c - 2 * _last(d, "ATR")), kind,
                 notes_fmt.format(**fo))


def long_buildup(d, rs_rating=None, ctx=None):
    return _fo_scan(d, ctx, "Long Build-up", "F&O Long Build-up",
                    "Futures: price {Price Chg %:+.1f}% with OI {OI Chg %:+.1f}% over {Days}d — fresh longs")


def short_covering(d, rs_rating=None, ctx=None):
    return _fo_scan(d, ctx, "Short Covering", "F&O Short Covering",
                    "Futures: price {Price Chg %:+.1f}% with OI {OI Chg %:+.1f}% over {Days}d — shorts exiting")


def delivery_spike(d, rs_rating=None, ctx=None):
    dv = (ctx or {}).get("deliv")
    if not dv:
        return None
    c = _last(d, "Close")
    return _base("Delivery Spike", 58 + min(25, dv["Deliv x Avg"] * 5), d["High"].iloc[-1] * 1.001,
                 max(d["Low"].iloc[-5:].min(), c - 2 * _last(d, "ATR")), "Accumulation",
                 f"Delivery {dv['Deliv %']:.0f}% of volume, {dv['Deliv x Avg']:.1f}× avg delivery qty, price up")


for _f in (long_buildup, short_covering, delivery_spike):
    _f.needs_ctx = True

# ------------------------------------------------------------------ confirmed pullback (same rules as screener S14)
def breakout_retest(d, rs_rating=None):
    """Volume breakout 3-15 bars ago -> pullback to the breakout zone that held -> bullish reversal candle there.
    Entry = buy-stop above the candle high; stop = candle low minus half an ATR (identical to the S14 screener)."""
    n = len(d)
    if n < 80 or "SMA50" not in d or "VolRatio" not in d:
        return None
    if rs_rating is not None and rs_rating < 80:
        return None
    hi, lo, cl, op, vol = (d[k].to_numpy(float) for k in ("High", "Low", "Close", "Open", "Volume"))
    vr = d["VolRatio"].to_numpy(float)
    b, piv = None, None
    for k in range(n - 16, n - 3):  # most recent qualifying breakout bar, 3-15 bars old
        if k < 50:
            continue
        prior = hi[k - 50:k].max()
        if cl[k] > prior and vr[k] >= 1.4:
            b, piv = k, prior
    if b is None:
        return None
    o, h, l, c = op[-1], hi[-1], lo[-1], cl[-1]
    rng = h - l
    if rng <= 0 or hi[b + 1:n - 1].max() < piv * 1.02:  # it must really have left the zone first
        return None
    if not (piv * 0.97 <= l <= piv * 1.03) or c < piv * 0.99 or cl[-5:].min() < piv * 0.95:
        return None
    hammer_ = (min(o, c) - l) / rng >= 0.5 and (c - l) / rng >= 0.6 and c >= o
    engulf = c > o and op[-2] > cl[-2] and c >= op[-2] and o <= cl[-2]
    if not (hammer_ or engulf):
        return None
    if vol[-5:].mean() > 1.1 * d["VolSMA50"].iloc[-1] or c <= _last(d, "SMA50"):
        return None
    atr = _last(d, "ATR")
    stop = l - 0.5 * atr
    candle = "engulfing" if engulf else "hammer"
    lines = [_hline(d, b - n, piv, NECK, True, "Breakout zone"), _seg([(_dt(d, -3), h), (_dt(d, -1), h)], LINE, True, "Buy-stop trigger")]
    return _base("Breakout Retest", 66 + min(14, (1 - vol[-5:].mean() / d["VolSMA50"].iloc[-1]) * 20), h + 0.05, stop,
                 "Confirmed pullback",
                 f"Broke out {n - 1 - b} bars ago above {piv:.2f}; pulled back to the zone on quiet volume and closed a {candle} candle "
                 f"({(c / piv - 1) * 100:+.1f}% from the level). Buy-stop above the candle high; stop under its low.",
                 extra={"lines": lines})


PULLBACK = {
    "Breakout Retest": (breakout_retest, "Breakout, pullback to the zone, reversal candle: confirmed retests only"),
}

CANDLES = {
    "Bullish Engulfing": (bullish_engulfing, "Green candle engulfs prior red after a pullback"),
    "Hammer": (hammer, "Long lower wick reversal after decline"),
    "Morning Star": (morning_star, "3-bar bottom reversal"),
    "Piercing Line": (piercing_line, "Closes above midpoint of prior red candle"),
    "Bullish Harami": (bullish_harami, "Small green inside large red"),
    "Bullish Marubozu": (bullish_marubozu, "Full-body green candle"),
    "Three White Soldiers": (three_white_soldiers, "Three strong green candles"),
    "Dragonfly Doji": (dragonfly_doji, "Long lower shadow doji after decline"),
}
MOMENTUM = {
    "RSI Crossed 60": (rsi_bullish, "RSI enters bullish zone above 60"),
    "RSI Oversold Reversal": (rsi_oversold_reversal, "RSI back above 30 from oversold"),
    "MACD Bullish Crossover": (macd_bullish, "MACD crosses above signal"),
    "MACD Zero-Line Cross": (macd_zero_cross, "MACD crosses above zero"),
    "Stochastic Bullish Cross": (stochastic_bullish, "%K crosses %D from oversold"),
    "ADX Trend Strength": (adx_trend, "ADX > 25 with +DI above -DI"),
}
MOVING_AVG = {
    "Price Crossed 20 DMA": (cross_20dma, "Close crosses above 20-day SMA"),
    "Price Crossed 50 DMA": (cross_50dma, "Close crosses above 50-day SMA"),
    "Price Crossed 200 DMA": (cross_200dma, "Close crosses above 200-day SMA"),
    "EMA 9/21 Crossover": (ema_9_21, "Fast EMA crosses above slow EMA"),
}
PRICE_VOLUME = {
    "Volume Shocker": (volume_shocker, "Volume ≥ 3× average with price up"),
    "Price-Volume Breakout": (price_volume_breakout, "20-day high breakout on 2× volume"),
    "Gap Up": (gap_up, "Gap above prior high that holds"),
    "Open = Low": (open_equals_low, "Opened at the low, closed higher"),
    "Higher Highs & Lows": (higher_highs_lows, "3 days of higher highs and higher lows"),
}
BREAKOUTS = {
    "Weekly High Breakout": (weekly_high, "Close above 1-week high"),
    "Monthly High Breakout": (monthly_high, "Close above 1-month high"),
    "3-Month High Breakout": (three_month_high, "Close above 3-month high"),
    "Multi-Year High Breakout": (multi_year_high, "Close at ~3-year high (near all-time high)"),
}
INSTITUTIONAL = {
    "F&O Long Build-up": (long_buildup, "Stock futures: price ↑ and open interest ↑ (fresh longs)"),
    "F&O Short Covering": (short_covering, "Stock futures: price ↑ and open interest ↓"),
    "Delivery Spike": (delivery_spike, "Delivery qty ≥ 2× average with price up (accumulation)"),
}
