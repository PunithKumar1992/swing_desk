"""Lightweight price structure overlays shared by scan and stock charts."""
import numpy as np


def chart_overlays(df, bars=180):
    """Return swing labels, trendlines, support/resistance zones and basic SMC events."""
    if df is None or len(df) < 30:
        return {"lines": [], "zones": [], "markers": []}
    d = df.iloc[-min(len(df), max(bars, 100)):]
    highs, lows = d["High"].to_numpy(), d["Low"].to_numpy()
    width = 3
    pivots = []
    for i in range(width, len(d) - width):
        if highs[i] >= max(highs[i-width:i+width+1]) and highs[i] > max(highs[i-width:i]) and highs[i] > max(highs[i+1:i+width+1]):
            pivots.append((i, "H", float(highs[i])))
        if lows[i] <= min(lows[i-width:i+width+1]) and lows[i] < min(lows[i-width:i]) and lows[i] < min(lows[i+1:i+width+1]):
            pivots.append((i, "L", float(lows[i])))
    pivots.sort()
    tagged, prev = [], {"H": None, "L": None}
    for i, kind, price in pivots:
        prior = prev[kind]
        label = ("HH" if price > prior * 1.002 else "LH" if price < prior * .998 else "EQH") if kind == "H" and prior else \
                ("HL" if price > prior * 1.002 else "LL" if price < prior * .998 else "EQL") if kind == "L" and prior else kind
        tagged.append((i, kind, price, label))
        prev[kind] = price
    lines, markers, zones = [], [], []
    dates = [x.strftime("%Y-%m-%d") for x in d.index]
    for i, kind, price, label in tagged:
        markers.append({"time": dates[i], "price": price, "position": "aboveBar" if kind == "H" else "belowBar",
                        "shape": "circle",
                        "color": "#fb7185" if kind == "H" else "#34d399", "text": label})
    for kind, color, label in (("H", "#fb7185", "Swing High Trendline"), ("L", "#34d399", "Swing Low Trendline")):
        pts = [(dates[i], p) for i, k, p, _ in tagged if k == kind][-3:]
        if len(pts) >= 2:
            lines.append({"name": label, "color": color, "width": 2, "dash": False,
                          "data": [{"time": t, "value": round(p, 2)} for t, p in pts]})
    atr = float(d["ATR"].iloc[-1]) if "ATR" in d and np.isfinite(d["ATR"].iloc[-1]) else float(d["Close"].iloc[-1]) * .015
    for kind, label, color in (("L", "Demand / support", "#34d399"), ("H", "Supply / resistance", "#fb7185")):
        selected = [p for p in tagged if p[1] == kind][-1:]
        for i, _, price, _ in selected:
            half = max(atr * .35, price * .003)
            zones.append({"name": label, "from": dates[i], "to": dates[-1], "low": round(price-half, 2),
                          "high": round(price+half, 2), "color": color})
    # Recent fair-value gaps; prefer active gaps, but show mitigated gaps if none remain open.
    bullish_fvgs, bearish_fvgs = [], []
    for i in range(max(2, len(d) - 120), len(d)):
        bullish_gap = lows[i] > highs[i - 2]
        bullish_unfilled = i + 1 >= len(d) or np.min(lows[i + 1:]) > highs[i - 2]
        if bullish_gap:
            bullish_fvgs.append({"name": "Bullish FVG" if bullish_unfilled else "Bullish FVG · filled",
                                 "from": dates[i - 2], "to": dates[-1],
                                 "low": round(float(highs[i - 2]), 2), "high": round(float(lows[i]), 2),
                                 "color": "#38bdf8" if bullish_unfilled else "#64748b",
                                 "filled": not bullish_unfilled})
        bearish_gap = highs[i] < lows[i - 2]
        bearish_unfilled = i + 1 >= len(d) or np.max(highs[i + 1:]) < lows[i - 2]
        if bearish_gap:
            bearish_fvgs.append({"name": "Bearish FVG" if bearish_unfilled else "Bearish FVG · filled",
                                 "from": dates[i - 2], "to": dates[-1],
                                 "low": round(float(highs[i]), 2), "high": round(float(lows[i - 2]), 2),
                                 "color": "#c084fc" if bearish_unfilled else "#64748b",
                                 "filled": not bearish_unfilled})

    def visible_gaps(gaps):
        active = [gap for gap in gaps if not gap["filled"]]
        return (active if active else gaps)[-2:]

    zones.extend(visible_gaps(bullish_fvgs) + visible_gaps(bearish_fvgs))
    # Mark breaks on the chart, including a current close beyond its latest confirmed swing.
    close = d["Close"].to_numpy()
    break_events = {}
    for i, kind, price, _ in tagged:
        if i >= len(d) - 80:
            continue
        after = close[i + 1:]
        crossed = np.flatnonzero(after > price if kind == "H" else after < price)
        if not len(crossed):
            continue
        event_i = i + 1 + int(crossed[0])
        direction = 1 if kind == "H" else -1
        key = (event_i, direction)
        if key not in break_events or i > break_events[key][0]:
            break_events[key] = (i, price)
    last_high = next((p for p in reversed(tagged) if p[1] == "H"), None)
    last_low = next((p for p in reversed(tagged) if p[1] == "L"), None)
    if last_high and close[-1] > last_high[2]:
        break_events[(len(d) - 1, 1)] = (last_high[0], last_high[2])
    if last_low and close[-1] < last_low[2]:
        break_events[(len(d) - 1, -1)] = (last_low[0], last_low[2])
    swing_bias = 1 if tagged and tagged[-1][3] in ("HH", "HL") else \
                 -1 if tagged and tagged[-1][3] in ("LH", "LL") else 0
    latest_events = {}
    for (event_i, direction), (pivot_i, price) in sorted(break_events.items()):
        is_choch = swing_bias != 0 and direction != swing_bias
        label = "CHoCH" if is_choch else "BOS"
        color = "#fbbf24" if is_choch else "#34d399" if direction > 0 else "#fb7185"
        latest_events[label] = (event_i, direction, pivot_i, price, is_choch, color)
        swing_bias = direction
    # Keep only the latest BOS and CHoCH so labels stay useful without crowding the chart.
    for event_i, direction, pivot_i, price, is_choch, color in sorted(latest_events.values()):
        label = "CHoCH" if is_choch else "BOS"
        lines.append({"name": label, "color": color, "width": 2, "dash": is_choch,
                      "data": [{"time": dates[pivot_i], "value": round(float(price), 2)},
                               {"time": dates[event_i], "value": round(float(price), 2)}]})
        markers.append({"time": dates[event_i], "position": "aboveBar" if direction < 0 else "belowBar",
                        "shape": "square" if not is_choch else "circle", "color": color, "text": label})
    return {"lines": lines, "zones": zones, "markers": markers}


def market_cycle_zones(df, bars=180, segment_bars=25):
    """Estimate accumulation/markup/distribution/markdown phases as shaded chart intervals."""
    if df is None or len(df) < 40:
        return []
    d = df.iloc[-min(len(df), bars):]
    full_low, full_high = float(d["Low"].min()), float(d["High"].max())
    colors = {"Accumulation": "#38bdf8", "Markup": "#34d399",
              "Distribution": "#fbbf24", "Markdown": "#fb7185"}
    phases = []
    close = d["Close"].to_numpy()
    for start in range(0, len(d), segment_bars):
        end = min(len(d), start + segment_bars)
        block = d.iloc[start:end]
        if len(block) < 10:
            if phases:
                phases[-1]["to"] = d.index[-1].strftime("%Y-%m-%d")
            break
        values = block["Close"].to_numpy()
        change = values[-1] / values[0] - 1 if values[0] else 0
        slope = float(np.polyfit(np.arange(len(values)), np.log(np.maximum(values, 1e-9)), 1)[0] * 100)
        if change >= 0.07 and slope > 0.08:
            phase = "Markup"
        elif change <= -0.07 and slope < -0.08:
            phase = "Markdown"
        else:
            prior_start = max(0, start - segment_bars)
            prior = close[prior_start:start]
            prior_change = prior[-1] / prior[0] - 1 if len(prior) >= 2 and prior[0] else 0
            lookback_start = max(0, end - 120)
            lo = float(d["Low"].iloc[lookback_start:end].min())
            hi = float(d["High"].iloc[lookback_start:end].max())
            location = (values[-1] - lo) / (hi - lo) if hi > lo else .5
            phase = "Accumulation" if prior_change < -0.04 or (abs(prior_change) <= .04 and location < .5) \
                    else "Distribution"
        item = {"name": phase, "kind": "phase", "from": d.index[start].strftime("%Y-%m-%d"),
                "to": d.index[end - 1].strftime("%Y-%m-%d"), "low": full_low, "high": full_high,
                "color": colors[phase]}
        if phases and phases[-1]["name"] == phase:
            phases[-1]["to"] = item["to"]
        else:
            phases.append(item)
    return phases
