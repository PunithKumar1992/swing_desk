"""Beginner weekly review: real and paper trades that closed in the last N days, rule breaks, and one lesson."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from ..core import db


def _closed(days: int, end: date | None = None) -> pd.DataFrame:
    end = end or date.today()
    since = str(end - timedelta(days=days))
    real = db.user_query("""SELECT symbol, setup, entry_date, exit_date, r_multiple, regime_at_entry AS market, notes
                            FROM trades WHERE exit_date >= ? AND exit_date <> '' AND r_multiple IS NOT NULL""", [since])
    real["kind"] = "real"
    paper = db.user_query("""SELECT symbol, setup, entry_date, exit_date, r_multiple, regime_state AS market, exit_reason AS notes
                             FROM paper_trades WHERE status = 'CLOSED' AND exit_date >= ?""", [since])
    paper["kind"] = "paper"
    return pd.concat([real, paper], ignore_index=True)


def lessons(T: pd.DataFrame, n_overrides: int, n_unfilled: int) -> list[str]:
    """Rule-based lessons, most important first."""
    out = []
    if T.empty:
        return ["No closed trades this week. Keep paper trading the Trade Ideas plans: the results only mean something after about 30."]
    r = T["r_multiple"].astype(float)
    bad_mkt = T["market"].isin(["ORANGE", "RED"]).sum()
    if n_overrides:
        out.append(f"You overrode the rules {n_overrides} time(s). Read the reasons you wrote: was each one worth it?")
    if bad_mkt:
        out.append(f"{bad_mkt} trade(s) were opened on ORANGE / RED days. Skip new buys when the gate says no.")
    if (r < -1.15).any():
        out.append(f"{int((r < -1.15).sum())} loss(es) were bigger than planned (worse than −1R). Place the stop order the moment you buy.")
    wins = r[r > 0]
    if len(wins) >= 2 and wins.mean() < 1.0:
        out.append(f"Winners averaged only {wins.mean():+.2f}R. Sell half at Target 1 and let the rest run to Target 2 or the trailing exit.")
    if len(r) >= 3 and r.mean() < 0 and (r > 0).mean() < 0.3:
        out.append("Few trades won this week. Check whether you bought setups the market gate marked as weak (grade, RS, verdict).")
    if n_unfilled and n_unfilled >= len(T):
        out.append("Many orders never filled. That is normal and fine: a missed trade costs nothing, a chased one often does.")
    if not out:
        out.append("A disciplined week: the rules were followed. Keep the same process; judge results over 30+ trades, not one week.")
    return out


def weekly(days: int = 7, end: date | None = None) -> dict:
    end = end or date.today()
    T = _closed(days, end)
    since = str(end - timedelta(days=days))
    n_over = int(db.user_query("SELECT count(*) n FROM trades WHERE entry_date >= ? AND notes LIKE 'RULE OVERRIDE%'", [since])["n"].iloc[0])
    n_unfilled = int(db.user_query("SELECT count(*) n FROM paper_trades WHERE status IN ('EXPIRED', 'CANCELLED') AND exit_date >= ?",
                                   [since])["n"].iloc[0])
    r = T["r_multiple"].astype(float) if not T.empty else pd.Series(dtype=float)
    out = {"since": since, "trades": T, "n": int(len(T)), "n_real": int((T["kind"] == "real").sum()) if not T.empty else 0,
           "n_paper": int((T["kind"] == "paper").sum()) if not T.empty else 0, "win_rate": round((r > 0).mean() * 100) if len(r) else None,
           "total_r": round(r.sum(), 2) if len(r) else 0.0, "avg_r": round(r.mean(), 2) if len(r) else None,
           "best": T.loc[r.idxmax()].to_dict() if len(r) else None, "worst": T.loc[r.idxmin()].to_dict() if len(r) else None,
           "overrides": n_over, "unfilled": n_unfilled}
    out["lessons"] = lessons(T, n_over, n_unfilled)
    return out
