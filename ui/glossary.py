"""Plain-English meanings of the words SwingDesk uses. Tiles pick up a hover tip by caption automatically."""
from __future__ import annotations

TERMS: dict[str, str] = {
    "R": "The money you risk on one trade: buy price minus stop loss, times shares. +2R means you made twice what you risked; -1R means the stop was hit.",
    "Expectancy": "Average result per trade in R. Above 0R means the method makes money over many trades; below 0R means it loses.",
    "Win rate": "Share of trades that made money. Swing traders often win only 35–50% and still profit, because winners are bigger than losers.",
    "Profit factor": "Money won on winning trades divided by money lost on losing trades. Above 1.0 is profitable; 1.5+ is good.",
    "Drawdown": "The biggest drop from a high point of your account to a later low. It shows how painful a bad run gets.",
    "Stop loss": "The price where you accept the trade was wrong and sell. It caps the loss at the amount you planned.",
    "Target": "A price where you take profit. Target 1 sells half; Target 2 sells the rest.",
    "Entry": "The price you buy at. A buy-stop order only fills if the price rises to it, which proves strength first.",
    "RS rating": "Relative strength: how a stock's last year compares with every other NSE stock, 1–99. 85+ means stronger than 85% of stocks.",
    "Regime": "The overall market health score (0–100). GREEN = normal buying, YELLOW/AMBER = selective, ORANGE/RED = no new buys.",
    "Market gate": "The final buy/no-buy rule for the day: the more cautious of the mentor rules and the regime score.",
    "Breadth": "How many stocks are rising versus falling. Weak breadth means most stocks fall even if the index looks fine.",
    "Advance / decline": "Number of stocks that rose versus fell today.",
    "EMA / DMA": "Moving averages of the closing price (e.g. 21-day). Price above a rising average = uptrend.",
    "Portfolio heat": "Total money you would lose if every open trade hit its stop, as % of capital. Keep it under 6%.",
    "Position size": "How many shares to buy so that hitting the stop loses only your chosen risk (usually 1% of capital).",
    "Stage 2": "The rising phase of a stock's cycle: price above a rising 30-week average. Swing buys work best in Stage 2.",
    "Pivot / breakout": "A price level the stock failed to pass before. Closing above it on strong volume is a breakout.",
    "Pullback": "A dip back toward a support level (often the old breakout level) inside an uptrend.",
    "Volume / rvol": "Shares traded. rvol = today's volume ÷ the normal volume; 1.5+ means unusually heavy interest.",
    "ATR": "Average True Range: the stock's typical daily move in rupees. Stops are often set a few ATRs away.",
    "Paper trade": "A practice trade with no money: the app records the plan and plays it out on real prices.",
    "Time stop": "Selling a trade that has gone nowhere for a set number of days, to free the money.",
    "Grade": "Quality of a pullback setup, A (best) to D. The market gate sets the minimum grade you may buy.",
    "FII / DII": "Foreign and domestic institutional investors. Steady FII buying supports the market.",
    "India VIX": "Expected volatility of the Nifty. Rising VIX = fear; below ~15 is calm.",
}

# tile caption (lower case) -> term
TIPS = {"expectancy": "Expectancy", "win rate": "Win rate", "profit factor": "Profit factor", "max drawdown": "Drawdown",
        "position size": "Position size", "targets": "Target", "new entries / day": "Market gate", "minimum grade": "Grade",
        "portfolio heat": "Portfolio heat", "if stop hits (max loss)": "Stop loss", "shares to buy": "Position size",
        "market gate respected": "Market gate", "max loss per trade": "R", "closed paper trades": "Paper trade",
        "market": "Regime", "india vix": "India VIX", "fii net (cr)": "FII / DII", "dii net (cr)": "FII / DII"}


def tip(caption: str) -> str:
    term = TIPS.get(caption.strip().lower())
    return f"{term}: {TERMS[term]}" if term else ""
