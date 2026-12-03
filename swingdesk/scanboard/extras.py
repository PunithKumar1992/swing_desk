"""Detail helpers ported from the earlier Swing Desk app: plain-English trade reasons and the bootstrap odds check."""
import numpy as np
import pandas as pd

from .strategies import CATEGORY_OF, STRATEGIES


def returns(close: pd.Series) -> pd.Series:
    return close.pct_change().dropna()


def monte_carlo(close: pd.Series, days=20, sims=5000, entry=None, stop=None, target=None, seed=7):
    """Bootstrap daily returns into price paths; estimate P(target before stop)."""
    r = returns(close).iloc[-500:].values
    rng = np.random.default_rng(seed)
    draws = rng.choice(r, size=(sims, days), replace=True)
    start = entry or close.iloc[-1]
    paths = start * np.cumprod(1 + draws, axis=1)
    res = {"paths": paths, "final": paths[:, -1]}
    if stop and target:
        hit_t = (paths >= target)
        hit_s = (paths <= stop)
        t_first = np.where(hit_t.any(1), hit_t.argmax(1), days + 1)
        s_first = np.where(hit_s.any(1), hit_s.argmax(1), days + 1)
        win = (t_first < s_first).mean()
        loss = (s_first < t_first).mean()
        res |= {"p_target": win, "p_stop": loss, "p_neither": 1 - win - loss,
                "expectancy_R": win * (target - start) / (start - stop) - loss}
    res |= {"p5": np.percentile(paths, 5, axis=0), "p50": np.percentile(paths, 50, axis=0),
            "p95": np.percentile(paths, 95, axis=0)}
    return res



def trade_reasons(row: dict, d: pd.DataFrame | None = None) -> list[str]:
    """Plain-English 'why take this trade' bullets built from the scan row + price data."""
    setup = row.get("Setup", "")
    desc = STRATEGIES.get(setup, (None, ""))[1]
    out = [f"**Strategy — {setup}** ({CATEGORY_OF.get(setup, 'custom')}): {desc}."]
    if row.get("Notes"):
        out.append(f"**Pattern evidence:** {row['Notes']}.")
    rs = row.get("RS Rating")
    if rs is not None and pd.notna(rs):
        lead = "a market leader" if rs >= 80 else "outperforming most stocks" if rs >= 60 else "a laggard (lower conviction)"
        out.append(f"**Relative strength {rs:.0f}/99** — {lead} over the last 12 months.")
    tt = row.get("TT Score")
    if tt is not None and pd.notna(tt):
        out.append(f"**Trend template {int(tt)}/8** — " + ("confirmed Stage-2 uptrend." if tt >= 7 else
                                                            "mostly constructive trend." if tt >= 5 else
                                                            "trend not yet confirmed; size down."))
    if d is not None and len(d) > 60:
        last = d.iloc[-1]
        if "VolRatio" in d and pd.notna(last.get("VolRatio")):
            v = last["VolRatio"]
            out.append(f"**Volume {v:.2f}× average** — " + ("supply drying up before the breakout (bullish)."
                                                             if v < 0.8 else "strong demand today." if v > 1.5
                                                             else "normal participation."))
        if "Hi52" in d and pd.notna(last.get("Hi52")):
            gap = (last["Close"] / last["Hi52"] - 1) * 100
            out.append(f"**{gap:+.1f}% from 52-week high** — " + ("near highs, little overhead supply."
                                                                   if gap > -10 else "room to run but overhead supply exists."))
    entry, stop = row.get("Entry"), row.get("Stop")
    if entry and stop and entry > stop:
        risk = (entry - stop) / entry * 100
        out.append(f"**Risk {risk:.1f}% to stop** — reward to 3R target ≈ {risk * 3:.1f}%; "
                   + ("tight, efficient risk." if risk <= 6 else "wide stop: reduce position size."))
    out.append(f"**Trigger:** buy only if price trades above ₹{entry:,.2f} with volume ≥ 1.4× average; "
               f"skip if it gaps more than 3% above entry." if entry else "")
    return [x for x in out if x]
