"""Paper trading: save a Trade Ideas plan without real money, then let end-of-day prices play it out.

The rules are the ones each Trade Ideas card tells you to follow:
  entry  READY breakout  - buy next session at the open, never above the "do not pay above" price (valid 1 session)
         WAIT breakout   - buy-stop at the buy price, never above the cap (valid `wait_sessions` sessions)
         pullback        - buy-stop one tick above the reversal candle, never above the cap (valid 1 session)
         a pending order is cancelled if the stop price trades before it fills
  exits  stop first (pessimistic when stop and target share a bar); Target 1 sells half and moves the stop to the buy
         price; Target 2 sells the rest; after Target 1 a close below the 21-day average (10-day for pullbacks) exits
         the rest; with no Target 1 after `time_stop` sessions the trade is closed at the close.
Costs: round-trip delivery cost (risk.costs.delivery_pct) on the entry value.
Paper trades live in their own table, so they never touch real positions, portfolio heat or the streak controller.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from ..core import config, db

RULES_MD = """
**Getting in** (checked on the sessions after the idea's date)
- **READY breakout:** buys at the next open, but never above the *do not pay above* price. If it opens higher and never comes back, the order **EXPIRES**.
- **WAIT breakout:** a buy-stop at the buy price, valid for 5 sessions and never above the price cap.
- **Pullback:** a buy-stop one tick above the reversal candle, valid for 1 session.
- If the stop price trades before the order fills, the order is **CANCELLED** (the setup failed).

**Getting out**
- **Stop loss** first. If the stop and a target are touched on the same day, it assumes the stop came first, the cautious choice.
- **Target 1:** sells half and moves the stop to the buy price.
- **Target 2:** sells the rest. After Target 1, a close below the 21-day average (10-day for pullbacks) also exits the rest.
- **Time stop:** no Target 1 within 15 sessions → exits at the close.
- Real delivery charges are deducted (STT, stamp duty, exchange, SEBI, GST and the DP charge; see config). **R** = result ÷ the money risked per share.

These are end-of-day prices, so real fills can be a little better or worse.
"""

FINAL = ("CLOSED", "EXPIRED", "CANCELLED")
ACTIVE = ("PENDING", "OPEN")


def _p(key: str, default):
    return config.get(f"paper.{key}", default)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def add(idea: dict, plan_date, regime_state: str) -> tuple[bool, str]:
    """Save a Trade Ideas plan as a paper trade. One active paper trade per stock."""
    sym = idea["symbol"]
    have = db.user_query("SELECT id FROM paper_trades WHERE symbol = ? AND status IN ('PENDING', 'OPEN')", [sym])
    if not have.empty:
        return False, f"{sym} already has an active paper trade."
    kind = "pullback" if idea.get("kind") == "pullback" else ("ready" if idea.get("ready") else "wait")
    qty = int(idea.get("qty") or 0) or int(idea.get("qty_plan") or 0) or int(idea.get("qty_full") or 0)
    if qty <= 0:
        return False, "The plan has 0 shares, so there is nothing to paper-trade."
    valid = 1 if kind in ("ready", "pullback") else int(_p("wait_sessions", 5))
    db.user_exec("""INSERT INTO paper_trades (symbol, setup, kind, plan_date, created_at, plan_entry, max_buy, stop, t1, t2, qty,
                    valid_sessions, regime_state, verdict, score, status, cur_stop, updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'PENDING',?,?)""",
                 [sym, f"{idea.get('screen_id', '')} {idea.get('setup_name', '')}".strip(), kind, str(pd.Timestamp(plan_date).date()),
                  _now(), float(idea["entry"]), float(idea.get("max_buy") or idea["entry"] * 1.01), float(idea["stop"]),
                  float(idea["t1"]), float(idea["t2"]), qty, valid, regime_state, idea.get("verdict"), float(idea.get("score") or 0),
                  float(idea["stop"]), _now()])
    return True, f"{sym} saved as a paper trade. It is checked against each new day's prices."


def simulate(bars: pd.DataFrame, t: dict) -> dict:
    """Play one paper trade over the daily bars after its plan date. bars: date, o, h, l, c, ema10, ema21 (ascending).
    Pure function: returns the fields to store."""
    o, h, l, c = (bars[k].to_numpy(float) for k in ("o", "h", "l", "c"))
    trail = bars["ema10" if t["kind"] == "pullback" else "ema21"].to_numpy(float)
    dates = [str(pd.Timestamp(d).date()) for d in bars["date"]]
    stop0, cap, plan = float(t["stop"]), float(t["max_buy"]), float(t["plan_entry"])
    out = {"status": "PENDING", "entry_date": None, "entry": None, "exit_date": None, "exit": None, "exit_reason": None,
           "r_multiple": None, "pnl": None, "t1_hit": 0, "cur_stop": stop0, "last_close": float(c[-1]) if len(c) else None}
    # ---- entry
    fill_i, fill_px = None, None
    for k in range(min(len(bars), int(t["valid_sessions"]))):
        if t["kind"] == "ready":
            px = o[k] if o[k] <= cap else (cap if l[k] <= cap else None)
        else:  # buy-stop with a price cap
            px = max(o[k], plan) if h[k] >= plan and max(o[k], plan) <= cap else None
        if px is not None:
            fill_i, fill_px = k, px
            break
        if l[k] <= stop0:
            out.update(status="CANCELLED", exit_reason="stop price traded before the order filled", exit_date=dates[k])
            return out
    if fill_i is None:
        if len(bars) >= int(t["valid_sessions"]):
            out.update(status="EXPIRED", exit_reason=("opened above the do-not-pay-above price" if t["kind"] == "ready"
                                                      else "buy price not reached (or gapped past the cap)"),
                       exit_date=dates[int(t["valid_sessions"]) - 1])
        return out
    # ---- position
    qty = int(t["qty"])
    q1 = qty // 2
    R = fill_px - stop0
    if R <= 0:  # filled at or below the stop (a gap down through it): treat as an immediate stop-out at the open
        R = max(plan - stop0, 1e-9)
    stop, sold, realised, t1_hit = stop0, 0, 0.0, False
    exit_i, reason = None, None
    time_stop = int(_p("time_stop_sessions", 15))
    for k in range(fill_i, len(bars)):
        first = k == fill_i
        if l[k] <= stop:  # stop first
            px = min(stop, fill_px) if first else min(o[k], stop)
            realised += (qty - sold) * px
            sold, exit_i, reason = qty, k, ("breakeven stop after Target 1" if t1_hit else "stop loss")
            break
        if not t1_hit and h[k] >= t["t1"] and q1 > 0:
            realised += q1 * (t["t1"] if first else max(o[k], t["t1"]))
            sold, t1_hit, stop = q1, True, max(stop, fill_px)
        if h[k] >= t["t2"]:
            realised += (qty - sold) * (t["t2"] if first else max(o[k], t["t2"]))
            sold, exit_i, reason = qty, k, "Target 2"
            break
        if t1_hit and not first and not np.isnan(trail[k]) and c[k] < trail[k]:
            realised += (qty - sold) * c[k]
            sold, exit_i, reason = qty, k, f"close below the {'10' if t['kind'] == 'pullback' else '21'}-day average"
            break
        if not t1_hit and k - fill_i + 1 >= time_stop:
            realised += (qty - sold) * c[k]
            sold, exit_i, reason = qty, k, f"time stop ({time_stop} sessions, no Target 1)"
            break
    out.update(entry_date=dates[fill_i], entry=round(fill_px, 2), t1_hit=int(t1_hit), cur_stop=round(stop, 2))
    from .costs import per_share
    if exit_i is not None:
        avg = realised / qty
        cost_ps = per_share(fill_px, avg, qty)
        out.update(status="CLOSED", exit_date=dates[exit_i], exit=round(avg, 2), exit_reason=reason,
                   r_multiple=round((avg - fill_px - cost_ps) / R, 3), pnl=round((avg - fill_px - cost_ps) * qty, 2))
    else:  # still open: mark the rest at the last close
        mark = (realised + (qty - sold) * c[-1]) / qty
        cost_ps = per_share(fill_px, mark, qty)
        out.update(status="OPEN", r_multiple=round((mark - fill_px - cost_ps) / R, 3), pnl=round((mark - fill_px - cost_ps) * qty, 2))
    return out


def evaluate() -> int:
    """Replay every PENDING / OPEN paper trade from its plan date on the latest prices. Returns how many changed status."""
    act = db.user_query("SELECT * FROM paper_trades WHERE status IN ('PENDING', 'OPEN')")
    if act.empty:
        return 0
    with db.market(read_only=True) as con:
        px = con.execute("""SELECT a.symbol, a.date, a.o, a.h, a.l, a.c, i.ema10, i.ema21
                            FROM prices_adj a JOIN indicators i USING (symbol, date)
                            WHERE list_contains(?, a.symbol) AND a.date > ? ORDER BY a.symbol, a.date""",
                         [sorted(act["symbol"].unique()), act["plan_date"].min()]).df()
    changed = 0
    ucon = db.user_conn()
    try:
        for t in act.to_dict("records"):
            bars = px[(px["symbol"] == t["symbol"]) & (px["date"] > pd.Timestamp(t["plan_date"]))].reset_index(drop=True)
            if bars.empty:
                continue
            r = simulate(bars, t)
            keys = ["status", "entry_date", "entry", "exit_date", "exit", "exit_reason", "r_multiple", "pnl", "t1_hit", "cur_stop",
                    "last_close"]
            if any(_differs(t.get(k), r[k]) for k in keys):
                changed += int(t["status"] != r["status"])
                ucon.execute(f"UPDATE paper_trades SET {', '.join(k + '=?' for k in keys)}, updated_at=? WHERE id=?",
                             [r[k] for k in keys] + [_now(), int(t["id"])])
        ucon.commit()
    finally:
        ucon.close()
    return changed


def _differs(a, b) -> bool:
    a = None if a is None or (isinstance(a, float) and np.isnan(a)) else a
    if a is None or b is None:
        return (a is None) != (b is None)
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        return abs(float(a) - float(b)) > 1e-9
    return str(a) != str(b)


def cancel(trade_id: int) -> None:
    db.user_exec("UPDATE paper_trades SET status='CANCELLED', exit_reason='cancelled by you', updated_at=? "
                 "WHERE id=? AND status='PENDING'", [_now(), int(trade_id)])


def delete(trade_id: int) -> None:
    db.user_exec("DELETE FROM paper_trades WHERE id=?", [int(trade_id)])


def readiness(T: pd.DataFrame) -> dict:
    """'Am I ready for real money?' Each check passes or fails on the paper record; all must pass."""
    closed = (T[T["status"] == "CLOSED"] if not T.empty else T)
    closed = closed.sort_values("exit_date") if not closed.empty else closed
    r = closed["r_multiple"].astype(float) if not closed.empty else pd.Series(dtype=float)
    s = stats(T) if not T.empty else {"gate_ok_pct": None}
    n_min = int(_p("ready_min_trades", 30))
    span = ((pd.Timestamp(closed["exit_date"].max()) - pd.Timestamp(closed["entry_date"].min())).days if len(r) else 0)
    dd = float((r.cumsum() - r.cumsum().cummax()).min()) if len(r) else 0.0
    last10 = r.tail(10)
    checks = [
        ("Enough trades", len(r) >= n_min, f"{len(r)} of {n_min} closed paper trades", "Fewer trades than this is mostly luck."),
        ("Makes money on average", len(r) > 0 and r.mean() > 0, f"expectancy {r.mean():+.2f}R" if len(r) else "no closed trades",
         "Average result per trade must be above 0R after charges."),
        ("Still working lately", len(last10) >= 10 and last10.mean() >= 0, f"last 10 trades {last10.mean():+.2f}R" if len(last10) else "–",
         "The most recent 10 trades must not be losing on average."),
        ("Survives bad runs", len(r) > 0 and dd > -10, f"worst dip {dd:+.1f}R" if len(r) else "–",
         "The deepest drop from a high must stay smaller than 10R (10% of capital at 1% risk)."),
        ("Respects the market gate", s["gate_ok_pct"] is not None and s["gate_ok_pct"] >= 95,
         f"{s['gate_ok_pct']:.0f}% outside ORANGE / RED" if s["gate_ok_pct"] is not None else "–",
         "No new buys on ORANGE or RED days."),
        ("Tested over time", span >= 56, f"{span} days of trading", "At least 8 weeks, so more than one market mood is included."),
    ]
    ok = all(c[1] for c in checks)
    return {"ready": ok, "checks": [{"check": a, "pass": bool(b), "value": c, "rule": d} for a, b, c, d in checks],
            "passed": sum(bool(c[1]) for c in checks), "total": len(checks)}


def stats(T: pd.DataFrame) -> dict:
    """Closed paper trades: count, win rate, expectancy (R), total R and P&L, plus how often the market gate was respected."""
    closed = T[T["status"] == "CLOSED"] if not T.empty else T
    r = closed["r_multiple"].astype(float) if not closed.empty else pd.Series(dtype=float)
    traded = T[T["status"].isin(["OPEN", "CLOSED"])] if not T.empty else T
    gate_ok = (~traded["regime_state"].isin(["ORANGE", "RED"])).mean() * 100 if len(traded) else None
    return {"closed": int(len(r)), "open": int((T["status"] == "OPEN").sum()) if not T.empty else 0,
            "pending": int((T["status"] == "PENDING").sum()) if not T.empty else 0,
            "win_rate": round((r > 0).mean() * 100, 1) if len(r) else None, "expectancy_r": round(r.mean(), 3) if len(r) else None,
            "total_r": round(r.sum(), 2) if len(r) else 0.0, "pnl": round(float(closed["pnl"].sum()), 0) if len(r) else 0.0,
            "avg_win_r": round(r[r > 0].mean(), 2) if (r > 0).any() else None,
            "avg_loss_r": round(r[r <= 0].mean(), 2) if (r <= 0).any() else None,
            "gate_ok_pct": None if gate_ok is None else round(gate_ok, 0)}
