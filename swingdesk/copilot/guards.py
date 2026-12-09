"""The Copilot's hard rules. Pure functions, no database, no Streamlit: easy to test and impossible for the model to skip.

The model proposes; this module decides the most a pick is allowed to be:

    TRADE     proven positive edge on your data (>= 30 backtest trades, expectancy > 0), triggered (READY),
              allowed by the market gate, passed the release gate (it is in today's Trade Ideas list),
              non-zero size, and the portfolio heat / sector limits still have room.
    PAPER     a valid plan without a proven edge (or an experimental setup): paper-trade only.
    WATCH     a good stock that is not actionable today (not triggered, market gate closed, limits full,
              or not in today's gated candidate list).
    NO TRADE  nothing to do.

Every number shown next to a pick (entry, stop, targets, R:R, shares, money at risk) is copied from the app's own plan,
never from the model's text.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ORDER = {"NO TRADE": 0, "WATCH": 1, "PAPER": 2, "TRADE": 3}
VERDICTS = tuple(ORDER)

MIN_PROVEN_TRADES = 30                  # same threshold as Trade Ideas (views.ideas.MIN_PROVEN_TRADES)
ORANGE_ALLOWED = {"S12", "S14"}         # 20 EMA base and confirmed breakout retest; Pocket Pivot (S6) is excluded by id
EXPERIMENTAL = {"S6", "S13"}            # negative edge in the app's backtest: paper-only
DEFAULT_YELLOW_MIN_RS = 85.0
DEFAULT_YELLOW_MIN_SCORE = 75.0


def market_gate(state: str | None, screen_id: str, rs: float | None, score: float | None,
                yellow_min_rs: float = DEFAULT_YELLOW_MIN_RS, yellow_min_score: float = DEFAULT_YELLOW_MIN_SCORE
                ) -> tuple[bool, str]:
    """May a NEW long position of this setup be opened in this market? (allowed, reason)."""
    state = (state or "UNKNOWN").upper()
    if state == "RED":
        return False, "Market regime is RED: the rules allow no new buys."
    if state == "ORANGE":
        if screen_id in ORANGE_ALLOWED:
            return True, "ORANGE market: pullback / 20 EMA setups are still allowed (at reduced size)."
        return False, "ORANGE market: only pullback (S14) and 20 EMA (S12) setups may be bought."
    if state == "YELLOW":
        if (rs or 0) >= yellow_min_rs and (score or 0) >= yellow_min_score:
            return True, "YELLOW market: strong enough (RS and score above the YELLOW minimums)."
        return False, f"YELLOW market: needs RS >= {yellow_min_rs:g} and score >= {yellow_min_score:g}."
    if state == "GREEN":
        return True, "GREEN market: normal rules."
    return False, "Market regime is unknown: no new buys until it is computed."


def proven_edge(history: dict | None) -> tuple[bool, str]:
    """Does this setup have a proven positive expectancy on the user's own data?"""
    h = history or {}
    n, exp = int(h.get("trades") or 0), h.get("exp")
    if n >= MIN_PROVEN_TRADES and exp is not None and exp > 0:
        return True, f"proven edge: {n} backtest trades, {exp:+.2f}R average"
    if n >= MIN_PROVEN_TRADES:
        return False, f"no edge: {n} backtest trades averaged {(exp or 0):+.2f}R"
    return False, f"not enough evidence: only {n} backtest trades (need {MIN_PROVEN_TRADES})"


@dataclass
class Ceiling:
    """The highest verdict the rules allow for one candidate, with every reason that capped it."""
    verdict: str
    reasons: list[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)


def ceiling(candidate: dict | None, state: str | None, history: dict | None = None, heat: dict | None = None,
            yellow_min_rs: float = DEFAULT_YELLOW_MIN_RS, yellow_min_score: float = DEFAULT_YELLOW_MIN_SCORE) -> Ceiling:
    """candidate: one row from the Copilot's get_trade_candidates (None if the stock is not in today's gated list).

    heat: {"heat_pct", "heat_limit_pct", "sector_counts": {sector: n}, "max_per_sector"} - optional.
    """
    if candidate is None:
        return Ceiling("WATCH", ["Not in today's Trade Ideas list: it did not pass the screener + release gate, so there is "
                                 "no app plan to act on."], {"release_gate": False})
    sid = str(candidate.get("screen_id") or "")
    best, reasons, checks = "TRADE", [], {"release_gate": True}

    def cap(v: str, why: str) -> None:
        nonlocal best
        if ORDER[v] < ORDER[best]:
            best = v
        reasons.append(why)

    ok, why = market_gate(state, sid, candidate.get("rs"), candidate.get("score"), yellow_min_rs, yellow_min_score)
    checks["market_gate"] = ok
    if not ok:
        cap("WATCH", why)
    edge, why_e = proven_edge(history)
    checks["proven_edge"] = edge
    if not edge:
        cap("PAPER", why_e[0].upper() + why_e[1:] + ": paper-trade only.")
    if sid in EXPERIMENTAL:
        checks["experimental"] = True
        cap("PAPER", "Experimental setup (negative edge in the app's backtest): paper-trade only.")
    if not candidate.get("ready"):
        checks["triggered"] = False
        cap("WATCH", "Not triggered yet (WAIT): the buy price has not been reached.")
    else:
        checks["triggered"] = True
    if int(candidate.get("qty") or 0) <= 0:
        checks["size"] = False
        cap("WATCH" if best == "TRADE" else best, "Position size is 0 shares at the current market factor.")
    if heat:
        risk_amt = float(candidate.get("risk_amount") or 0)
        cap_pct = float(heat.get("heat_limit_pct") or 6.0)
        capital = float(heat.get("capital") or 0)
        new_heat = float(heat.get("heat_pct") or 0) + (risk_amt / capital * 100 if capital else 0)
        checks["heat_after_pct"] = round(new_heat, 2)
        if new_heat > cap_pct:
            cap("WATCH", f"Portfolio heat would be {new_heat:.1f}% (limit {cap_pct:g}%).")
        sec = candidate.get("sector")
        n_sec = int((heat.get("sector_counts") or {}).get(sec, 0))
        if sec and n_sec >= int(heat.get("max_per_sector") or 3):
            cap("WATCH", f"Already {n_sec} open positions in {sec} (limit {heat.get('max_per_sector')}).")
    return Ceiling(best, reasons, checks)


def clamp(requested: str, limit: str) -> str:
    """The model may lower a verdict, never raise it above the rules' ceiling."""
    want = str(requested or "WATCH").strip().upper()
    want = want if want in ORDER else "WATCH"
    return want if ORDER[want] <= ORDER[limit] else limit


def decision(picks: list[dict]) -> str:
    """The headline: TRADE if any pick may be traded, else PAPER, else NO TRADE (WATCH-only is still no trade today)."""
    vs = {p["verdict"] for p in picks}
    return "TRADE" if "TRADE" in vs else ("PAPER" if "PAPER" in vs else "NO TRADE")


def plan_numbers(c: dict) -> dict:
    """Entry, stop, targets, R:R and size exactly as the app computed them."""
    entry, stop = float(c["entry"]), float(c["stop"])
    r = entry - stop
    return {"entry": entry, "max_buy": c.get("max_buy"), "stop": stop, "t1": c.get("t1"), "t2": c.get("t2"),
            "rr_t1": round((float(c["t1"]) - entry) / r, 2) if r > 0 and c.get("t1") else None,
            "rr_t2": round((float(c["t2"]) - entry) / r, 2) if r > 0 and c.get("t2") else None,
            "risk_pct": c.get("risk_pct"), "qty": int(c.get("qty") or 0),
            "risk_amount": round(r * int(c.get("qty") or 0), 2) if r > 0 else 0.0}


def review(raw: dict, candidates: dict[str, dict], state: str | None, histories: dict, heat: dict | None,
           called_tools: set[str], yellow_min_rs: float = DEFAULT_YELLOW_MIN_RS,
           yellow_min_score: float = DEFAULT_YELLOW_MIN_SCORE) -> dict:
    """Turn the model's submit_decision arguments into the verdict the page shows.

    candidates: symbol -> candidate row the tools actually returned this conversation (the only source of plan numbers).
    called_tools: names of tools that ran successfully; a pick must cite at least one of them.
    """
    picks = []
    for p in (raw.get("picks") or [])[:5]:
        sym = str(p.get("symbol") or "").strip().upper()
        if not sym:
            continue
        cand = candidates.get(sym)
        cap = ceiling(cand, state, histories.get(str((cand or {}).get("screen_id"))), heat, yellow_min_rs, yellow_min_score)
        verdict = clamp(p.get("verdict"), cap.verdict)
        cited = [t for t in (p.get("evidence") or []) if isinstance(t, str)]
        valid_cites = [t for t in cited if t in called_tools]
        notes = list(cap.reasons)
        if not valid_cites and verdict in ("TRADE", "PAPER"):
            verdict = "WATCH"
            notes.append("The pick did not cite a tool result from this conversation, so it was capped at WATCH.")
        if cand is None and verdict != "NO TRADE":
            verdict = clamp(verdict, "WATCH")
        picks.append({
            "symbol": sym, "requested": str(p.get("verdict") or "").upper(), "verdict": verdict,
            "capped": ORDER.get(str(p.get("verdict") or "").upper(), 99) > ORDER[verdict],
            "why": str(p.get("why") or "")[:400], "risks": str(p.get("risks") or "")[:300],
            "invalidation": str(p.get("invalidation") or "")[:200], "evidence": valid_cites,
            "rule_notes": notes, "checks": cap.checks,
            "plan": plan_numbers(cand) if cand else None,
            "setup": (cand or {}).get("setup"), "status": (cand or {}).get("status"),
        })
    picks.sort(key=lambda x: -ORDER[x["verdict"]])
    return {"decision": decision(picks), "picks": picks[:3], "summary": str(raw.get("summary") or "")[:600],
            "next_step": str(raw.get("next_step") or "")[:300], "market_state": state}
