"""Guard rails for recording a real trade: the beginner mistakes the rules exist to prevent.

check() returns (level, message) pairs. 'block' items stop the recording unless the user overrides with a written reason;
'warn' items are shown but do not stop it.
"""
from __future__ import annotations

from datetime import date

from ..core import config, db


def check(entry: float, stop: float, qty: int, sector: str | None, gate: dict, on: date | None = None) -> list[tuple[str, str]]:
    """gate: {'state': GREEN/AMBER/RED (or V1 names), 'risk_mult': float, 'max_new_entries': int}."""
    out: list[tuple[str, str]] = []
    on = on or date.today()
    if not stop or stop <= 0 or stop >= entry:
        out.append(("block", "No valid stop loss: the stop must be below the entry price. Every trade needs one."))
    state = str(gate.get("state") or "GREEN").upper()
    if state in ("RED", "ORANGE") or float(gate.get("risk_mult") or 0) == 0:
        out.append(("block", f"The market gate is {state}: the rules allow no new buys today."))
    n_today = int(db.user_query("SELECT count(*) n FROM trades WHERE entry_date = ?", [on.isoformat()])["n"].iloc[0])
    lim = gate.get("max_new_entries")
    if lim is not None and n_today >= int(lim):
        out.append(("block", f"Already {n_today} new trade(s) today; the daily limit is {int(lim)}."))
    cap = float(config.get("risk.capital"))
    base = float(config.get("risk.base_risk_pct"))
    allowed = cap * base / 100 * float(gate.get("risk_mult") or 1.0)
    if stop and stop < entry and qty:
        risk_amt = (entry - stop) * qty
        if allowed > 0 and risk_amt > allowed * 1.1:
            out.append(("block", f"Risk ₹{risk_amt:,.0f} is more than today's allowed ₹{allowed:,.0f} "
                                 f"({base:g}% of capital × {float(gate.get('risk_mult') or 1):g}). Buy at most "
                                 f"{int(allowed // (entry - stop)):,} shares."))
        heat = float(db.user_query("SELECT coalesce(sum(max(entry - stop, 0) * qty), 0) h FROM trades "
                                   "WHERE exit_date IS NULL OR exit_date = ''")["h"].iloc[0])
        lim_h = float(config.get("risk.heat_limit_pct", 6))
        new_h = (heat + risk_amt) / cap * 100 if cap else 0
        if new_h > lim_h:
            out.append(("block", f"Portfolio heat would be {new_h:.1f}%, above the {lim_h:g}% limit (all stops hit at once)."))
        if (entry - stop) / entry * 100 > 10:
            out.append(("warn", f"The stop is {(entry - stop) / entry * 100:.1f}% away. Wide stops mean few shares and slow trades."))
    if sector:
        n_sec = int(db.user_query("SELECT count(*) n FROM trades WHERE (exit_date IS NULL OR exit_date = '') AND sector = ?",
                                  [sector])["n"].iloc[0])
        mx = int(config.get("risk.max_per_sector", 3))
        if n_sec >= mx:
            out.append(("warn", f"You already hold {n_sec} stock(s) in {sector} (limit {mx}): one bad sector day hits them all."))
    return out
