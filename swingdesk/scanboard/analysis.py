"""Stock Analysis logic: candlestick history, support / resistance, quant stats, the trade-execution checklist
(on what basis to take a trade, the verdict, and what would improve the setup) and the drawing overlay.

Pure pandas / numpy - no Streamlit and no database, so it is unit-testable."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .patterns import zigzag
from .scans import CANDLES
from .strategies import CATEGORY_OF

TD = 252
RISK_FREE = 0.065  # Indian T-bill proxy for Sharpe / Sortino

# palette for the drawing chart (one colour per detected setup, cycling)
SETUP_COLORS = ["#7dd3fc", "#fbbf24", "#a78bfa", "#f472b6", "#2dd4bf", "#fb923c", "#a3e635", "#e879f9"]
BULL, BEAR, SUP, RES = "#22c55e", "#ef4444", "#22c55e", "#f87171"


# ================================================================== bearish candlesticks (exit / caution signals)
def _ohlc(d, i=-1):
    r = d.iloc[i]
    return float(r.Open), float(r.High), float(r.Low), float(r.Close)


def _uptrend(d, n=5) -> bool:
    return d["Close"].iloc[-n - 1] < d["Close"].iloc[-2]


def bearish_engulfing(d) -> bool:
    po, _, _, pc = _ohlc(d, -2)
    o, _, _, c = _ohlc(d)
    return pc > po and c < o and o >= pc and c <= po and abs(c - o) > abs(pc - po) * 1.1 and _uptrend(d)


def shooting_star(d) -> bool:
    o, h, l, c = _ohlc(d)
    rng = h - l
    if rng <= 0:
        return False
    body = abs(c - o)
    return (h - max(o, c)) >= 2 * body and (min(o, c) - l) <= 0.25 * rng and body > 0.05 * rng and _uptrend(d)


def evening_star(d) -> bool:
    o1, h1, l1, c1 = _ohlc(d, -3)
    o2, _, _, c2 = _ohlc(d, -2)
    o3, _, _, c3 = _ohlc(d)
    big1 = c1 > o1 and (c1 - o1) > 0.6 * (h1 - l1)
    small2 = abs(c2 - o2) < 0.35 * abs(c1 - o1) and min(o2, c2) >= c1 * 0.998
    return big1 and small2 and c3 < o3 and c3 < (o1 + c1) / 2


def dark_cloud(d) -> bool:
    po, ph, _, pc = _ohlc(d, -2)
    o, _, _, c = _ohlc(d)
    return pc > po and o > ph and po < c < (po + pc) / 2 and _uptrend(d)


BEARISH = {"Bearish Engulfing": bearish_engulfing, "Shooting Star": shooting_star, "Evening Star": evening_star,
           "Dark Cloud Cover": dark_cloud}
SHORT = {"Bullish Engulfing": "Engulf", "Hammer": "Hammer", "Morning Star": "M.Star", "Piercing Line": "Piercing",
         "Bullish Harami": "Harami", "Bullish Marubozu": "Marubozu", "Three White Soldiers": "3WS", "Dragonfly Doji": "Dragonfly",
         "Bearish Engulfing": "Bear Engulf", "Shooting Star": "Shoot.Star", "Evening Star": "E.Star", "Dark Cloud Cover": "Dark Cloud"}
CANDLE_BARS = {"Morning Star": 3, "Three White Soldiers": 3, "Evening Star": 3, "Bullish Engulfing": 2, "Bearish Engulfing": 2,
               "Piercing Line": 2, "Bullish Harami": 2, "Dark Cloud Cover": 2}


def candle_history(d: pd.DataFrame, bars: int = 60) -> pd.DataFrame:
    """Every bullish and bearish candlestick pattern that printed in the last `bars` sessions."""
    rows = []
    n = len(d)
    for i in range(max(30, n - bars), n):
        w = d.iloc[: i + 1]
        t = w.index[-1]
        for name, (fn, desc) in CANDLES.items():
            try:
                hit = fn(w, None)
            except Exception:  # noqa: BLE001 - a detector failing on one bar never stops the scan
                hit = None
            if hit:
                rows.append({"date": t, "pattern": name, "bias": "Bullish", "meaning": desc, "high": float(w["High"].iloc[-1]),
                             "low": float(w["Low"].iloc[-1]), "close": float(w["Close"].iloc[-1])})
        for name, fn in BEARISH.items():
            try:
                ok = fn(w)
            except Exception:  # noqa: BLE001
                ok = False
            if ok:
                rows.append({"date": t, "pattern": name, "bias": "Bearish", "meaning": "Reversal warning after an advance - tighten stops",
                             "high": float(w["High"].iloc[-1]), "low": float(w["Low"].iloc[-1]), "close": float(w["Close"].iloc[-1])})
    out = pd.DataFrame(rows, columns=["date", "pattern", "bias", "meaning", "high", "low", "close"])
    if out.empty:
        return out
    # follow-through: did the next 3 sessions confirm the signal (close beyond the signal bar's extreme)?
    ft = []
    for r in out.itertuples():
        after = d.loc[d.index > r.date].iloc[:3]
        if after.empty:
            ft.append("pending")
        elif r.bias == "Bullish":
            ft.append("confirmed" if (after["Close"] > r.high).any() else "failed" if (after["Close"] < r.low).any() else "open")
        else:
            ft.append("confirmed" if (after["Close"] < r.low).any() else "failed" if (after["Close"] > r.high).any() else "open")
    out["follow_through"] = ft
    return out.sort_values("date", ascending=False).reset_index(drop=True)


# ================================================================== support / resistance
def sr_levels(d: pd.DataFrame, lookback: int = 250, pct: float = 0.04, tol: float = 0.015, k: int = 3) -> dict:
    """Cluster zig-zag pivots into horizontal levels; return the nearest `k` supports below and resistances above."""
    w = d.iloc[-lookback:]
    if len(w) < 30:
        return {"support": [], "resistance": []}
    piv = zigzag(w["High"].to_numpy(), w["Low"].to_numpy(), pct)
    pts = sorted(((p.price, p.i) for p in piv), key=lambda x: x[0])
    clusters: list[list[tuple[float, int]]] = []
    for price, i in pts:
        if clusters and abs(price / np.mean([x[0] for x in clusters[-1]]) - 1) <= tol:
            clusters[-1].append((price, i))
        else:
            clusters.append([(price, i)])
    close = float(d["Close"].iloc[-1])
    levels = [{"price": round(float(np.mean([x[0] for x in c])), 2), "touches": len(c),
               "first": w.index[min(x[1] for x in c)], "last": w.index[max(x[1] for x in c)]} for c in clusters]
    sup = sorted([lv for lv in levels if lv["price"] < close], key=lambda lv: -lv["price"])[:k]
    res = sorted([lv for lv in levels if lv["price"] > close], key=lambda lv: lv["price"])[:k]
    return {"support": sup, "resistance": res}


# ================================================================== quant stats
def max_drawdown(close: pd.Series):
    dd = close / close.cummax() - 1
    return float(dd.min()), dd


def hurst(close: pd.Series, max_lag: int = 50) -> float:
    x = np.log(close.dropna().to_numpy())
    if len(x) < max_lag * 2:
        return np.nan
    lags = np.arange(2, max_lag)
    tau = [np.std(x[lag:] - x[:-lag]) for lag in lags]
    return float(np.polyfit(np.log(lags), np.log(tau), 1)[0])


def risk_metrics(close: pd.Series, bench: pd.Series | None = None) -> dict:
    close = close.dropna()
    r = close.pct_change().dropna()
    if len(r) < 30:
        return {}
    yrs = len(r) / TD
    cagr = (close.iloc[-1] / close.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(TD)
    down = r[r < 0].std() * np.sqrt(TD)
    mdd, _ = max_drawdown(close)
    var95 = float(np.percentile(r, 5))
    out = {"CAGR": cagr, "Annual Volatility": vol, "Sharpe": (cagr - RISK_FREE) / vol if vol else np.nan,
           "Sortino": (cagr - RISK_FREE) / down if down else np.nan, "Max Drawdown": mdd,
           "Calmar": cagr / abs(mdd) if mdd else np.nan, "VaR 95% (1D)": var95, "CVaR 95% (1D)": float(r[r <= var95].mean()),
           "Skew": float(r.skew()), "Kurtosis": float(r.kurt()), "Positive Days": float((r > 0).mean()), "Hurst Exponent": hurst(close)}
    if bench is not None and len(bench):
        j = pd.concat([r, bench.dropna().pct_change()], axis=1, join="inner").dropna()
        if len(j) > 30:
            cov = np.cov(j.iloc[:, 0], j.iloc[:, 1])
            beta = cov[0, 1] / cov[1, 1]
            out |= {"Beta": beta, "Alpha (ann.)": (j.iloc[:, 0].mean() - beta * j.iloc[:, 1].mean()) * TD,
                    "Correlation": float(j.corr().iloc[0, 1])}
    return out


PCT_KEYS = {"CAGR", "Annual Volatility", "Max Drawdown", "VaR 95% (1D)", "CVaR 95% (1D)", "Positive Days", "Alpha (ann.)"}


def format_metrics(m: dict) -> pd.DataFrame:
    rows = [(k, f"{v * 100:.2f}%" if k in PCT_KEYS else f"{v:.2f}") for k, v in m.items() if pd.notna(v)]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def momentum(close: pd.Series) -> dict:
    return {lab: (close.iloc[-1] / close.iloc[-n - 1] - 1) * 100 if len(close) > n else np.nan
            for lab, n in (("1W", 5), ("1M", 21), ("3M", 63), ("6M", 126), ("12M", 252))}


# ================================================================== execution checklist
def _chk(name, ok, weight, detail, improve="", hard=False):
    return {"check": name, "ok": ok, "weight": weight, "detail": detail, "improve": improve, "hard": hard}


def execution_checks(d: pd.DataFrame, hit: dict | None, plan: dict, ctx: dict) -> list[dict]:
    """On-what-basis checklist for one setup. ctx keys (all optional): rs_rating, tt (trend_template dict), regime_state,
    risk_mult, quadrant, earnings_bdays, mc (monte_carlo dict), sr (sr_levels dict)."""
    last = d.iloc[-1]
    c, e, s = float(last["Close"]), float(plan["Entry"]), float(plan["Stop"])
    s50, s200 = last.get("SMA50"), last.get("SMA200")
    out = []
    stage2 = pd.notna(s50) and pd.notna(s200) and c > s50 > s200
    out.append(_chk("Stage-2 uptrend (price > 50 SMA > 200 SMA)", bool(stage2), 2,
                    f"close {c:,.2f} · 50 SMA {s50:,.2f} · 200 SMA {s200:,.2f}" if pd.notna(s50) and pd.notna(s200) else "not enough history",
                    f"Trade only Stage-2 stocks: wait for price to hold above the 50 SMA ({s50:,.2f}) and the 50 SMA to rise above the "
                    f"200 SMA." if pd.notna(s50) else "Wait for at least 200 sessions of history.", hard=pd.notna(s200) and c < s200))
    tt = ctx.get("tt") or {}
    if tt.get("checks"):
        miss = [k for k, v in tt["checks"].items() if not v]
        out.append(_chk("Trend template ≥ 6 / 8", tt["score"] >= 6, 2, f"{tt['score']}/8 criteria met",
                        "Still missing: " + "; ".join(miss[:4]) + "." if miss else ""))
    rs = ctx.get("rs_rating")
    mans = last.get("MansfieldRS")
    if rs is not None and pd.notna(rs):
        out.append(_chk("Relative-strength leader (RS rating ≥ 70)", rs >= 70, 2, f"RS rating {rs:.0f}/99",
                        "Prefer leaders: wait until the RS rating is ≥ 70 or the RS line makes a new high before buying."))
    elif mans is not None and pd.notna(mans):
        out.append(_chk("Outperforming NIFTY (Mansfield RS > 0)", mans > 0, 2, f"Mansfield RS {mans:+.1f}",
                        "The stock is lagging the index: wait for Mansfield RS to turn positive."))
    st_ = ctx.get("regime_state")
    if st_:
        mult = ctx.get("risk_mult")
        out.append(_chk("Market regime supportive", st_ in ("GREEN", "YELLOW"), 2,
                        f"regime {st_}" + (f" · risk multiplier {mult:g}×" if mult is not None and pd.notna(mult) else ""),
                        f"Market is {st_}: most breakouts fail in weak tape. Wait for GREEN / a follow-through day, or cut size to "
                        f"{mult:g}×." if mult is not None and pd.notna(mult) else f"Market is {st_}: wait for a better tape.",
                        hard=st_ == "RED"))
    q = ctx.get("quadrant")
    if q:
        out.append(_chk("Sector leading / improving", q in ("Leading", "Improving"), 1, f"sector quadrant {q}",
                        "Sector is lagging: prefer the same setup in a Leading / Improving sector, or size down."))
    vr = last.get("VolRatio")
    status = (hit or {}).get("status", "")
    if pd.notna(vr):
        if c >= e * 0.998 or status in ("Breakout", "Above pivot"):
            out.append(_chk("Breakout volume ≥ 1.4× average", vr >= 1.4, 1, f"today {vr:.2f}× the 50-day average",
                            "The move above entry lacks volume: wait for a close above entry on ≥ 1.4× average volume."))
        else:
            out.append(_chk("Supply drying up before the trigger (volume ≤ 1×)", vr <= 1.0, 1, f"today {vr:.2f}× the 50-day average",
                            "Heavy volume below the pivot can mean distribution: wait for a quiet, low-volume day near entry."))
    rp = float(plan["Risk %"])
    out.append(_chk("Risk to stop ≤ 8% (and stop not capped)", rp <= 8 and not plan.get("Stop capped"), 2, f"risk {rp:.1f}% of entry",
                    f"The structural stop is too far. Wait for a tighter base, or use the 21 EMA ({last.get('EMA21', np.nan):,.2f}) "
                    "as the stop and halve the size.", hard=rp > 10))
    dist = (c / e - 1) * 100
    out.append(_chk("Not extended (close within −5% … +3% of entry)", -5 <= dist <= 3, 1, f"close is {dist:+.1f}% vs entry",
                    f"Price is already {dist:+.1f}% above the entry - chasing. Wait for a pullback to the 10/21 EMA or a new base."
                    if dist > 3 else f"Price is {abs(dist):.1f}% below the trigger: set a price alert at {e:,.2f}; no action until then."))
    rsi = last.get("RSI")
    if pd.notna(rsi):
        out.append(_chk("RSI in the momentum zone (50 – 75)", 50 <= rsi <= 75, 1, f"RSI {rsi:.0f}",
                        "RSI is overbought (> 75): odds of a pause are high - wait for RSI to cool toward 60." if rsi > 75 else
                        "RSI below 50: momentum not yet bullish - wait for RSI to cross 50/60."))
    eb = ctx.get("earnings_bdays")
    if eb is not None:
        out.append(_chk("No results in the next 5 sessions", eb > 5, 1, f"results in {eb} sessions",
                        "Results are due: avoid opening a new position into the event; re-check after the announcement."))
    to = float((d["Close"] * d["Volume"]).iloc[-20:].mean() / 1e7)
    out.append(_chk("Liquid (20-day turnover ≥ ₹5 Cr)", to >= 5, 1, f"₹{to:,.1f} Cr / day",
                    "Thin liquidity: slippage can wipe out the edge - keep size ≤ 1% of the daily volume."))
    sr = ctx.get("sr") or {}
    res = [lv["price"] for lv in sr.get("resistance", []) if lv["price"] > e * 1.005]
    r_ = e - s
    if r_ > 0:
        if res:
            rr = (res[0] - e) / r_
            out.append(_chk("Room to run (≥ 2R before the next resistance)", rr >= 2, 1,
                            f"next resistance {res[0]:,.2f} = {rr:.1f}R",
                            f"Overhead resistance at {res[0]:,.2f} caps the move at {rr:.1f}R: wait for a close above it or book early."))
        else:
            out.append(_chk("Room to run (≥ 2R before the next resistance)", True, 1, "no resistance overhead in the last year (blue sky)"))
    mc = ctx.get("mc")
    if mc and "expectancy_R" in mc:
        out.append(_chk("Odds check positive (Monte-Carlo expectancy > 0)", mc["expectancy_R"] > 0, 1,
                        f"P(T2 first) {mc['p_target'] * 100:.0f}% · P(stop first) {mc['p_stop'] * 100:.0f}% · {mc['expectancy_R']:+.2f}R",
                        "Recent volatility makes the stop more likely than the target: tighten the stop or wait for a calmer base."))
    return out


def verdict(checks: list[dict]) -> dict:
    tot = sum(c["weight"] for c in checks) or 1
    got = sum(c["weight"] for c in checks if c["ok"])
    score = round(got / tot * 100)
    hard = [c["check"] for c in checks if c["hard"] and not c["ok"]]
    if hard or score < 55:
        v, color, line = "AVOID", BEAR, "No edge right now - the basics are not in place."
    elif score < 75:
        v, color, line = "WAIT", "#f59e0b", "Partly ready: put it on the watchlist and wait for the missing items (or take half size)."
    else:
        v, color, line = "TAKE", BULL, "Conditions are in place: execute when the entry trigger hits."
    if hard:
        line += " Deal-breaker: " + "; ".join(hard) + "."
    return {"verdict": v, "score": score, "color": color, "line": line,
            "improve": [c["improve"] for c in sorted(checks, key=lambda c: -c["weight"]) if not c["ok"] and c["improve"]]}


def execution_steps(plan: dict, hit: dict | None, sr: dict | None = None) -> list[tuple[str, str]]:
    """Step-by-step order plan: what to do before the open, the order, confirmation, stop and management."""
    e, s, q = plan["Entry"], plan["Stop"], plan["Qty"]
    r = e - s
    lim = round(e * 1.005, 2)
    sup = (sr or {}).get("support") or []
    steps = [
        ("Before the open", f"Check the pre-market: if the stock opens more than 3% above {e:,.2f} (above {e * 1.03:,.2f}), skip - "
                            "do not chase a gap. Confirm no results / corporate action today."),
        ("Entry order", f"Place a BUY stop-limit (or GTT): trigger {e:,.2f}, limit {lim:,.2f}, quantity {q:,}. "
                        "It fills only if price proves strength by trading above the pivot."),
        ("Confirmation", "Into the close, volume should be on pace for ≥ 1.4× the 50-day average and price should close above the "
                         "entry. A close back inside the base = exit next morning (failed breakout)."),
        ("Protective stop", f"Immediately place an SL-M sell at {s:,.2f} ({plan['Risk %']:.1f}% risk, ₹{plan['Risk ₹']:,.0f}). "
                            + (f"Nearest support below: {sup[0]['price']:,.2f} ({sup[0]['touches']} touches)." if sup else "")),
        ("Risk-free", f"At +1R ({e + r:,.2f}) move the stop to breakeven {e:,.2f}."),
        ("Scale out", f"Sell 1/3 at T1 {plan['T1 (2R)']:,.2f} (2R) and 1/3 at T2 {plan['T2 (3R)']:,.2f} (3R); "
                      f"let the rest run toward T3 {plan['T3 (Measured)']:,.2f}."),
        ("Trail & exit", "Trail the last third under the 21 EMA (exit on a daily close below it). Exit everything on a close below the "
                         "50 SMA on heavy volume, or a bearish reversal candle (engulfing / shooting star) at a target."),
        ("Time stop", "If the trade has not reached +1R within 10 sessions, cut it - capital is better used elsewhere."),
    ]
    if hit and CATEGORY_OF.get(hit.get("setup")) == "Candlestick":
        steps.insert(2, ("Candle rule", "Candlestick signals need confirmation: only buy if the next session trades above the signal "
                                        "candle's high; the stop goes under the signal candle's low."))
    return steps


# ================================================================== drawing overlay
def _d(t) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%d")


def drawing_overlay(d: pd.DataFrame, hits: list[dict], candles: pd.DataFrame, sr: dict, show: set[str], selected: str | None,
                    bars: int = 180) -> dict:
    """Assemble lines / boxes / labels / markers for the drawing chart (lightweight-charts payload)."""
    v = d.iloc[-500:]
    start = _d(v.index[max(0, len(v) - bars)])
    first = _d(v.index[0])
    end = _d(v.index[-1])
    lines, boxes, labels, markers = [], [], [], []
    if "Moving averages" in show:
        for col, color in (("EMA21", "#a78bfa"), ("SMA50", "#3b82f6"), ("SMA200", "#f59e0b")):
            if col in v:
                s = v[col].dropna()
                lines.append({"name": col, "color": color, "width": 1, "dash": False,
                              "data": [{"time": _d(t), "value": round(float(p), 2)} for t, p in s.items()]})
    if "Chart patterns" in show:
        for k, h in enumerate(hits):
            if selected and selected != "All" and h["setup"] != selected:
                continue
            col = SETUP_COLORS[k % len(SETUP_COLORS)]
            ex = h.get("extra") or {}
            tagged = False
            for ln in ex.get("lines", []):
                pts = {}
                for t, p in ln["pts"]:
                    if t >= first:
                        pts[t] = p
                if len(pts) < 2:
                    continue
                data = [{"time": t, "value": round(float(p), 2)} for t, p in sorted(pts.items())]
                lines.append({"name": h["setup"], "color": ln.get("color") or col, "width": 2, "dash": bool(ln.get("dash")), "data": data})
                if not tagged:
                    labels.append({"time": data[0]["time"], "price": data[0]["value"], "text": h["setup"], "color": col})
                    tagged = True
                if ln.get("label"):
                    labels.append({"time": data[-1]["time"], "price": data[-1]["value"], "text": ln["label"], "color": ln.get("color") or col})
            for b in ex.get("boxes", []):
                if b["to"] >= first:
                    boxes.append({"from": max(b["from"], first), "to": b["to"], "low": b["low"], "high": b["high"], "color": b.get("color", col),
                                  "name": h["setup"]})
                    if not tagged:
                        labels.append({"time": max(b["from"], first), "price": b["high"], "text": h["setup"], "color": col})
                        tagged = True
            for c_ in ex.get("contractions", []):
                if c_["hi_date"] >= first:
                    markers.append({"time": c_["hi_date"], "position": "aboveBar", "color": col, "shape": "arrowDown",
                                    "text": f"-{c_['depth']:.0f}%"})
            if not tagged:  # no geometry: mark the signal bar so every detected setup is visible
                markers.append({"time": end, "position": "aboveBar", "color": col, "shape": "square", "text": h["setup"]})
    if "Candlesticks" in show and candles is not None and not candles.empty:
        for r in candles.itertuples():
            t = _d(r.date)
            if t < start:
                continue
            bull = r.bias == "Bullish"
            markers.append({"time": t, "position": "belowBar" if bull else "aboveBar", "color": BULL if bull else BEAR,
                            "shape": "arrowUp" if bull else "arrowDown", "text": SHORT.get(r.pattern, r.pattern)})
            n = CANDLE_BARS.get(r.pattern, 1)
            i = d.index.get_loc(pd.Timestamp(r.date))
            w = d.iloc[max(0, i - n + 1): i + 1]
            boxes.append({"from": _d(w.index[0]), "to": t, "low": float(w["Low"].min()), "high": float(w["High"].max()),
                          "color": BULL if bull else BEAR})
    if "Support / resistance" in show:
        for kind, color in (("support", SUP), ("resistance", RES)):
            for lv in sr.get(kind, []):
                t0 = max(_d(lv["first"]), start)
                if t0 >= end:
                    continue
                lines.append({"name": f"{kind} {lv['price']:,.2f}", "color": color, "width": 1, "dash": True,
                              "data": [{"time": t0, "value": lv["price"]}, {"time": end, "value": lv["price"]}]})
                labels.append({"time": t0, "price": lv["price"], "text": f"{'S' if kind == 'support' else 'R'} {lv['price']:,.0f} ×{lv['touches']}",
                               "color": color})
    markers.sort(key=lambda m: m["time"])
    return {"lines": lines, "boxes": boxes, "labels": labels, "markers": markers}
