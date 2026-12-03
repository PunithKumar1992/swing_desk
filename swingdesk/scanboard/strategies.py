"""Single registry of every bullish scan, grouped by category."""
from . import scans, trendlines
from .patterns import PATTERNS, SWING

CATEGORIES = {
    "Pullback": scans.PULLBACK,
    "Trendline & Resistance": trendlines.TRENDLINE,
    "Chart Patterns": PATTERNS,
    "Swing Strategies": SWING,
    "Candlestick": scans.CANDLES,
    "Momentum": scans.MOMENTUM,
    "Moving Averages": scans.MOVING_AVG,
    "Price & Volume": scans.PRICE_VOLUME,
    "Breakouts": scans.BREAKOUTS,
    "F&O / Institutional": scans.INSTITUTIONAL,
}
CATEGORY_ICONS = {"Pullback": "🎯", "Trendline & Resistance": "📏", "Chart Patterns": "📐", "Swing Strategies": "🌀", "Candlestick": "🕯️", "Momentum": "⚡",
                  "Moving Averages": "〽️", "Price & Volume": "📊", "Breakouts": "🚀", "F&O / Institutional": "🏦"}

STRATEGIES = {name: v for group in CATEGORIES.values() for name, v in group.items()}
CATEGORY_OF = {name: cat for cat, group in CATEGORIES.items() for name in group}
NEEDS_CTX = {name for name, (fn, _) in STRATEGIES.items() if getattr(fn, "needs_ctx", False)}


def detect_all(d, rs_rating=None, strategies=None, ctx=None):
    out = []
    for name, (fn, _) in STRATEGIES.items():
        if strategies and name not in strategies:
            continue
        try:
            r = fn(d, rs_rating, ctx) if name in NEEDS_CTX else fn(d, rs_rating)
        except Exception:  # noqa: BLE001 - one bad series must not kill a scan
            r = None
        if r:
            r["category"] = CATEGORY_OF[name]
            out.append(r)
    return out
