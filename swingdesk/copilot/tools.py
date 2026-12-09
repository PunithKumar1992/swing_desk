"""The Copilot's tools: thin, read-only wrappers over SwingDesk's existing engines.

Each tool returns a small JSON-able dict (DataFrames are summarised, never dumped). Two action tools only STAGE an
action; nothing is written until the user clicks Confirm on the page (apply_action). No tool can place a real order.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from swingdesk.core import config, db
from swingdesk.engines import paper, risk

from . import guards

MAX_RESULT_CHARS = 6000   # one tool result, as sent to the model
POOLS = ("pullback", "breakout")


# ---------------------------------------------------------------------------------------------------------- helpers
def _num(v, nd: int = 2):
    """JSON-safe rounded number (None for missing / NaN)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return int(round(f)) if nd == 0 else round(f, nd)


def _date(v) -> str | None:
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else str(pd.Timestamp(v).date())


def compact(obj, limit: int = MAX_RESULT_CHARS) -> str:
    """JSON text for the model, trimmed to `limit` characters by shortening the longest lists first."""
    text = json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":"))
    if len(text) <= limit or not isinstance(obj, dict):
        return text[:limit]
    obj = dict(obj)
    for _ in range(12):
        lists = [(k, v) for k, v in obj.items() if isinstance(v, list) and len(v) > 1]
        if not lists:
            break
        k, v = max(lists, key=lambda kv: len(json.dumps(kv[1], default=str)))
        obj[k] = v[: max(1, len(v) // 2)]
        obj["_truncated"] = True
        text = json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":"))
        if len(text) <= limit:
            return text
    return text[:limit]


def _data():
    from ui import (
        data,  # imported lazily: keeps guards/agent importable without Streamlit's cache layer
    )
    return data


def _ideas():
    from views import ideas
    return ideas


class ToolError(Exception):
    """A tool could not answer; the message is shown to the model and in the trace."""


# --------------------------------------------------------------------------------------------------------- context
@dataclass
class Context:
    """Everything the tools learned in one conversation; guards read plan numbers only from here."""
    day: object = None
    regime: dict | None = None
    candidates: dict = field(default_factory=dict)   # symbol -> candidate row
    histories: dict = field(default_factory=dict)    # screen_id -> backtest stats
    heat: dict | None = None
    called: set = field(default_factory=set)         # tools that ran without error
    pending: list = field(default_factory=list)      # staged actions waiting for a click
    skipped: dict = field(default_factory=dict)      # pool -> {release-gate reason: count}
    blocked: dict = field(default_factory=dict)      # pool -> a few blocked examples
    built: bool = False

    @property
    def state(self) -> str | None:
        return (self.regime or {}).get("state")

    def ensure_market(self) -> None:
        if self.day is not None:
            return
        d = _data()
        dates = d.screen_dates()
        if not dates:
            raise ToolError("No screener results yet: run the market data update first.")
        self.day = dates[0]
        rg = d.regime_row(self.day)
        self.regime = None if rg is None else {k: (v.item() if hasattr(v, "item") else v) for k, v in rg.to_dict().items()}

    def ensure_candidates(self) -> None:
        """Build both Trade Ideas pools once, exactly like the Trade Ideas page (same builders, gate, verdicts)."""
        if self.built:
            return
        self.ensure_market()
        ideas, d = _ideas(), _data()
        mult = float((self.regime or {}).get("risk_mult", 1.0) or 0.0)
        capital, risk_pct = float(config.get("risk.capital")), float(config.get("risk.base_risk_pct"))
        self.histories = ideas._setup_history(d.stamp())
        self.blocked, self.skipped = {}, {}
        for pool in POOLS:
            build = ideas._build_pullback_with_gate if pool == "pullback" else ideas._build_breakout_with_gate
            df, skipped, blocked = build(self.day, capital, risk_pct, mult)
            self.skipped[pool] = {k: v for k, v in (skipped or {}).items() if v}
            self.blocked[pool] = [] if blocked is None or blocked.empty else blocked[["symbol", "setup", "gate_reason", "detail"]].head(8).to_dict("records")
            if df is None or df.empty:
                continue
            df = ideas.assess(df, self.histories, self.state or "GREEN")
            df["rank_score"] = ideas.rank_score(df, self.histories)
            for r in df.to_dict("records"):
                row = candidate_row(r, pool, self.histories.get(r["screen_id"], {}), self.day)
                cur = self.candidates.get(row["symbol"])
                if cur is None or row["rank_score"] > cur["rank_score"]:
                    self.candidates[row["symbol"]] = row
        self.built = True

    def yellow(self) -> tuple[float, float]:
        return (float(config.get("scoring.yellow_min_rs", guards.DEFAULT_YELLOW_MIN_RS)),
                float(config.get("scoring.yellow_min_score", guards.DEFAULT_YELLOW_MIN_SCORE)))


def candidate_row(r: dict, pool: str, hist: dict, day) -> dict:
    """One Trade Ideas row in the compact shape the model sees (plan numbers are the app's)."""
    entry, stop, qty = float(r["entry"]), float(r["stop"]), int(r.get("qty") or 0)
    days_to = None
    nxt = r.get("next_results")
    if nxt is not None and not pd.isna(nxt):
        days_to = len(pd.bdate_range(pd.Timestamp(day), pd.Timestamp(nxt))) - 1
    return {
        "symbol": r["symbol"], "name": r.get("name"), "pool": pool, "screen_id": r["screen_id"], "setup": r["setup_name"],
        "status": ("CONFIRMED" if pool == "pullback" else "READY") if r.get("ready") else "WAIT", "ready": bool(r.get("ready")),
        "app_verdict": r.get("verdict"), "score": _num(r.get("score"), 1), "rank_score": _num(r.get("rank_score"), 1) or 0.0,
        "rs": _num(r.get("rs"), 0), "sector": r.get("sector"), "rotation": r.get("quadrant"),
        "close": _num(r.get("close")), "entry": entry, "max_buy": _num(r.get("max_buy")), "stop": stop,
        "t1": _num(r.get("t1")), "t2": _num(r.get("t2")), "risk_pct": _num(r.get("risk_pct"), 1),
        "to_entry_pct": _num(r.get("to_entry_pct"), 1), "qty": qty, "risk_amount": round((entry - stop) * qty, 2),
        "rvol": _num(r.get("rvol"), 1), "ext_atr": _num(r.get("ext_atr"), 1), "days_to_results": days_to,
        "setup_edge": {"trades": int(hist.get("trades") or 0), "win_pct": _num(hist.get("win"), 1),
                       "expectancy_r": _num(hist.get("exp"), 3), "profit_factor": _num(hist.get("pf"), 2)},
    }


# ------------------------------------------------------------------------------------------------- read-only tools
def get_market_regime(ctx: Context) -> dict:
    ctx.ensure_market()
    rg = ctx.regime or {}
    d = _data()
    br = d.q("SELECT * FROM market_breadth WHERE date <= ? ORDER BY date DESC LIMIT 1", ctx.day)
    b = br.iloc[0] if not br.empty else None
    state = rg.get("state")
    rule = {"GREEN": "New buys allowed; normal size.",
            "YELLOW": "New buys only for strong setups (RS and score minimums); half size.",
            "ORANGE": "Only pullback (S14) and 20 EMA (S12) setups; quarter size.",
            "RED": "No new buys."}.get(state, "Unknown regime: no new buys.")
    return {
        "data_date": _date(ctx.day), "regime": state, "regime_score": _num(rg.get("score"), 0),
        "size_multiplier": _num(rg.get("risk_mult")), "rule": rule,
        "components": {k: _num(rg.get(k), 0) for k in ("c_trend", "c_breadth", "c_leadership", "c_distribution", "c_vol",
                                                       "c_flow", "c_leaders")},
        "distribution_days": _num(rg.get("dist_days"), 0), "follow_through_day": bool(rg.get("ftd_flag") or False),
        "breadth": None if b is None else {
            "advancers": _num(b["adv"], 0), "decliners": _num(b["dec"], 0), "pct_above_50d": _num(b["pct_above50"], 1),
            "pct_above_200d": _num(b["pct_above200"], 1), "new_highs": _num(b["new_highs"], 0),
            "new_lows": _num(b["new_lows"], 0), "stage2_pct": _num(b["stage2_pct"], 1)},
    }


def get_trade_candidates(ctx: Context, pool: str = "all", limit: int = 8, only_ready: bool = False) -> dict:
    ctx.ensure_candidates()
    rows = list(ctx.candidates.values())
    if pool in POOLS:
        rows = [r for r in rows if r["pool"] == pool]
    if only_ready:
        rows = [r for r in rows if r["ready"]]
    rows.sort(key=lambda r: -r["rank_score"])
    ymin = ctx.yellow()
    out = []
    for r in rows[: max(1, min(int(limit or 8), 15))]:
        cap = guards.ceiling(r, ctx.state, ctx.histories.get(r["screen_id"]), ctx.heat, *ymin)
        out.append({**{k: v for k, v in r.items() if k not in ("name", "rank_score", "ready")},
                    "rules_allow_at_most": cap.verdict, "capped_by": cap.reasons[:3]})
    pools = [pool] if pool in POOLS else list(POOLS)
    return {
        "data_date": _date(ctx.day), "regime": ctx.state, "total_candidates": len(rows), "shown": len(out),
        "filtered_out_by_release_gate": {p: ctx.skipped.get(p, {}) for p in pools},
        "blocked_examples": [b for p in pools for b in ctx.blocked.get(p, [])][:6],
        "candidates": out,
        "note": "Plans are the app's own (entry/stop/targets/qty already scaled by the market factor and the setup's "
                "evidence). rules_allow_at_most is the highest verdict the hard rules permit.",
    }


def analyze_stock(ctx: Context, symbol: str) -> dict:
    sym = str(symbol or "").strip().upper()
    if not sym:
        raise ToolError("symbol is required")
    ctx.ensure_market()
    d = _data()
    df = d.prices(sym, 260)
    if df.empty:
        raise ToolError(f"No price data for {sym}. Check the NSE symbol.")
    last = df.iloc[-1]
    c = float(last["c"])

    def ret(n: int):
        return _num((c / float(df["c"].iloc[-n - 1]) - 1) * 100, 1) if len(df) > n else None

    def dist(col: str):
        v = last.get(col)
        return _num((c / float(v) - 1) * 100, 1) if v is not None and not pd.isna(v) and float(v) else None

    levels = {"support": [], "resistance": []}
    try:
        from swingdesk.scanboard import analysis, runner
        sr = analysis.sr_levels(runner.ohlcv(df))
        levels = {k: [{"price": lv["price"], "touches": lv["touches"]} for lv in sr.get(k, [])] for k in ("support", "resistance")}
    except Exception:  # noqa: BLE001 - levels are optional context
        pass
    meta = d.q("SELECT name, sector, cap_bucket FROM universe WHERE symbol = ?", sym)
    earn = d.q("SELECT min(date) d FROM earnings_calendar WHERE symbol = ? AND date >= ?", sym, ctx.day)
    nxt = earn["d"].iloc[0] if not earn.empty else None
    ctx.ensure_candidates()
    cand = ctx.candidates.get(sym)
    cap = guards.ceiling(cand, ctx.state, ctx.histories.get((cand or {}).get("screen_id")), ctx.heat, *ctx.yellow())
    return {
        "symbol": sym, "name": None if meta.empty else meta["name"].iloc[0],
        "sector": None if meta.empty else meta["sector"].iloc[0], "cap": None if meta.empty else meta["cap_bucket"].iloc[0],
        "as_of": _date(last["date"]), "close": _num(c), "change_1d_pct": _num((c / float(last["prev_c"]) - 1) * 100, 2)
        if last.get("prev_c") and not pd.isna(last.get("prev_c")) else None,
        "returns_pct": {"1w": ret(5), "1m": ret(21), "3m": ret(63), "6m": ret(126)},
        "vs_averages_pct": {"ema21": dist("ema21"), "sma50": dist("sma50"), "sma200": dist("sma200")},
        "from_52w_high_pct": dist("high_52w"), "from_52w_low_pct": dist("low_52w"),
        "rs_rating": _num(last.get("rs_rating"), 0), "rs_change_21d": _num(last.get("rs_chg_21"), 0),
        "stage": _num(last.get("stage"), 0), "atr_pct": _num(last.get("atr_pct"), 2), "rvol": _num(last.get("rvol"), 2),
        "liquid": bool(last.get("liquid")) if last.get("liquid") is not None and not pd.isna(last.get("liquid")) else None,
        "support_resistance": levels, "next_results": _date(nxt) if nxt is not None and not pd.isna(nxt) else None,
        "in_todays_trade_ideas": cand is not None,
        "app_plan": None if cand is None else {k: cand[k] for k in ("setup", "screen_id", "status", "entry", "max_buy", "stop",
                                                                   "t1", "t2", "risk_pct", "qty", "app_verdict")},
        "rules_allow_at_most": cap.verdict, "capped_by": cap.reasons[:4],
    }


def get_sector_rotation(ctx: Context, limit: int = 8) -> dict:
    d = _data()
    sd = d.q("SELECT * FROM sector_daily WHERE date = (SELECT max(date) FROM sector_daily) ORDER BY interest_score DESC")
    if sd.empty:
        raise ToolError("No sector data yet.")
    rows = [{"sector": r.sector, "quadrant": r.quadrant, "rs_ratio": _num(r.rs_ratio, 1), "rs_momentum": _num(r.rs_momentum, 1),
             "ret_5d": _num(r.ret_5d, 1), "ret_21d": _num(r.ret_21d, 1), "pct_above_50d": _num(r.pct_above50, 0),
             "interest": _num(r.interest_score, 0), "sudden_interest": bool(r.sudden_flag)} for r in sd.itertuples()]
    return {"as_of": _date(sd["date"].iloc[0]), "quadrant_counts": sd["quadrant"].value_counts().to_dict(),
            "leading": sd.loc[sd["quadrant"] == "Leading", "sector"].head(6).tolist(),
            "lagging": sd.loc[sd["quadrant"] == "Lagging", "sector"].head(6).tolist(),
            "top_by_interest": rows[: max(1, min(int(limit or 8), 20))]}


def get_scan_board(ctx: Context, limit: int = 10, setup: str | None = None) -> dict:
    from swingdesk.scanboard import runner
    runs = runner.runs(1)
    if runs.empty:
        raise ToolError("No Scan Board run yet. Run a scan on the Scan Board page.")
    run = runs.iloc[0]
    res = runner.results(int(run["id"]))
    if res.empty:
        return {"run_at": str(run["run_at"]), "data_of": str(run["asof"]), "hits": 0, "results": []}
    if setup:
        res = res[res["Setup"].astype(str).str.contains(str(setup), case=False, regex=False)]
    cols = [c for c in ("Symbol", "Setup", "Status", "Score", "Close", "Entry", "Stop", "Risk %", "R:R", "RS Rating", "Industry")
            if c in res.columns]
    top = res.sort_values("Score", ascending=False) if "Score" in res.columns else res
    rows = [{k: (_num(v) if isinstance(v, (int, float)) else v) for k, v in r.items()}
            for r in top[cols].head(max(1, min(int(limit or 10), 20))).to_dict("records")]
    return {"run_at": str(run["run_at"]), "data_of": str(run["asof"]), "universe": str(run["universe"]),
            "hits": len(res), "by_setup": res["Setup"].value_counts().head(12).to_dict() if "Setup" in res.columns else {},
            "results": rows,
            "note": "Scan Board hits are raw pattern matches. They have NOT passed Trade Ideas' release gate or edge check; "
                    "only stocks in get_trade_candidates can be TRADE or PAPER."}


def get_setup_edge(ctx: Context, screen_id: str | None = None) -> dict:
    ctx.ensure_candidates()
    ideas = _ideas()
    names = {**{k: v[0] for k, v in ideas.SETUPS.items()}, **{k: v[0] for k, v in ideas.PULLBACK_SETUPS.items()}}
    out = []
    for sid, h in ctx.histories.items():
        if screen_id and sid != str(screen_id).upper():
            continue
        proven, why = guards.proven_edge(h)
        row = {"screen_id": sid, "setup": names.get(sid, sid), "trades": int(h.get("trades") or 0),
               "win_pct": _num(h.get("win"), 1), "expectancy_r": _num(h.get("exp"), 3), "profit_factor": _num(h.get("pf"), 2),
               "period": h.get("range"), "proven_edge": proven, "verdict": why,
               "experimental": sid in guards.EXPERIMENTAL, "allowed_in_orange": sid in guards.ORANGE_ALLOWED}
        if h.get("long"):
            lg = h["long"]
            row["longer_history"] = {"trades": int(lg.get("trades") or 0), "expectancy_r": _num(lg.get("exp"), 3),
                                     "win_pct": _num(lg.get("win"), 1)}
        out.append(row)
    if not out:
        raise ToolError(f"No backtest history for setup {screen_id}.")
    return {"setups": out, "rule": f"Proven edge = at least {guards.MIN_PROVEN_TRADES} backtest trades AND expectancy > 0R. "
                                    "These are setup-level results on your data, not a win probability for one stock."}


def size_position(ctx: Context, entry: float, stop: float, symbol: str | None = None) -> dict:
    entry, stop = float(entry), float(stop)
    if entry <= 0 or stop <= 0 or stop >= entry:
        raise ToolError("Need entry > stop > 0 for a long position.")
    ctx.ensure_market()
    mult = float((ctx.regime or {}).get("risk_mult", 1.0) or 0.0)
    capital, base = float(config.get("risk.capital")), float(config.get("risk.base_risk_pct"))
    adv = None
    if symbol:
        p = _data().prices(str(symbol).upper(), 25)
        if not p.empty and not pd.isna(p["vol_sma20"].iloc[-1]):
            adv = float(p["vol_sma20"].iloc[-1])
    s = risk.size_position(capital, entry, stop, mult, adv, base)
    return {"capital": capital, "base_risk_pct": base, "market_multiplier": mult, **s.as_dict(),
            "note": "risk_amount = capital x risk% x market multiplier. In RED the multiplier is 0, so size is 0."}


def get_portfolio(ctx: Context) -> dict:
    d = _data()
    capital = float(config.get("risk.capital"))
    tr = d.uq("SELECT symbol, entry, stop, qty, sector, cap_bucket, entry_date, setup FROM trades "
              "WHERE exit_date IS NULL OR exit_date = ''")
    if not tr.empty:
        lp = d.q("SELECT symbol, c FROM prices_adj WHERE date = (SELECT max(date) FROM prices_adj) AND list_contains(?, symbol)",
                 tr["symbol"].tolist())
        tr = tr.merge(lp.rename(columns={"c": "last"}), on="symbol", how="left")
    else:
        tr["last"] = []
    heat = risk.portfolio_heat(tr, capital) if not tr.empty else {"heat_pct": 0.0, "warnings": []}
    ctx.heat = {"heat_pct": heat["heat_pct"], "heat_limit_pct": float(config.get("risk.heat_limit_pct", 6)), "capital": capital,
                "sector_counts": tr.groupby("sector")["symbol"].count().to_dict() if not tr.empty else {},
                "max_per_sector": int(config.get("risk.max_per_sector", 3))}
    wl = d.uq("SELECT symbol, tier FROM watchlist ORDER BY updated_at DESC")
    pos = [{"symbol": r.symbol, "setup": r.setup, "entry": _num(r.entry), "stop": _num(r.stop), "qty": _num(r.qty, 0),
            "last": _num(r.last), "open_pnl": _num((float(r.last) - float(r.entry)) * float(r.qty), 0) if r.last == r.last and r.last is not None else None,
            "sector": r.sector} for r in tr.head(15).itertuples()]
    return {"capital": capital, "open_positions": len(tr), "positions": pos, "heat_pct": heat["heat_pct"],
            "heat_limit_pct": ctx.heat["heat_limit_pct"], "max_per_sector": ctx.heat["max_per_sector"],
            "sector_counts": ctx.heat["sector_counts"], "warnings": heat.get("warnings", []),
            "watchlist": {"count": len(wl), "by_tier": wl["tier"].value_counts().to_dict() if not wl.empty else {},
                          "symbols": wl["symbol"].head(15).tolist()}}


def get_paper_record(ctx: Context, limit: int = 8) -> dict:
    T = _data().uq("SELECT * FROM paper_trades ORDER BY id DESC")
    if T.empty:
        return {"trades": 0, "note": "No paper trades yet. Save a few from Trade Ideas to build a record."}
    st_ = paper.stats(T)
    ready = paper.readiness(T)
    recent = [{"symbol": r.symbol, "setup": r.setup, "status": r.status, "plan_date": r.plan_date,
               "r_multiple": _num(getattr(r, "r_multiple", None)), "exit_reason": getattr(r, "exit_reason", None)}
              for r in T.head(max(1, min(int(limit or 8), 20))).itertuples()]
    return {"stats": {k: (_num(v) if isinstance(v, float) else v) for k, v in st_.items()},
            "ready_for_real_money": ready["ready"], "readiness_passed": f"{ready['passed']}/{ready['total']}",
            "readiness_checks": [{"check": c["check"], "pass": c["pass"], "value": c["value"]} for c in ready["checks"]],
            "recent": recent}


def get_upcoming_earnings(ctx: Context, symbol: str | None = None, days: int = 15) -> dict:
    ctx.ensure_market()
    days = max(1, min(int(days or 15), 60))
    end = pd.Timestamp(ctx.day) + pd.Timedelta(days=int(days * 1.5))
    d = _data()
    if symbol:
        df = d.q("SELECT symbol, date, purpose FROM earnings_calendar WHERE symbol = ? AND date >= ? ORDER BY date LIMIT 3",
                 str(symbol).upper(), ctx.day)
    else:
        df = d.q("SELECT symbol, date, purpose FROM earnings_calendar WHERE date >= ? AND date <= ? ORDER BY date LIMIT 40",
                 ctx.day, end)
    rows = [{"symbol": r.symbol, "date": _date(r.date), "purpose": r.purpose,
             "trading_days_away": len(pd.bdate_range(pd.Timestamp(ctx.day), pd.Timestamp(r.date))) - 1} for r in df.itertuples()]
    if not symbol:
        ctx.ensure_candidates()
        cand = set(ctx.candidates)
        rows = sorted(rows, key=lambda r: (r["symbol"] not in cand, r["date"]))[:25]
    return {"from": _date(ctx.day), "events": rows,
            "rule": "The release gate skips stocks with results within 5 trading days (event risk)."}


def prepare_review(ctx: Context) -> None:
    """Before the rules judge a decision, make sure they see today's full candidate list and the portfolio heat, even if
    the model skipped those tools (plan numbers and limits always come from the app, never from the model)."""
    try:
        ctx.ensure_candidates()
    except Exception:  # noqa: BLE001 - review still runs; every pick is then capped at WATCH
        pass
    if ctx.heat is None:
        called = set(ctx.called)
        try:
            get_portfolio(ctx)
        except Exception:  # noqa: BLE001
            pass
        ctx.called = called  # a silent check is not evidence the model can cite


# ---------------------------------------------------------------------------------- staged actions (need a click)
def _stage(ctx: Context, action: dict) -> dict:
    ctx.pending = [a for a in ctx.pending if not (a["type"] == action["type"] and a["symbol"] == action["symbol"])]
    action["id"] = f"{action['type']}:{action['symbol']}:{datetime.now():%H%M%S%f}"
    ctx.pending.append(action)
    return {"staged": True, "action": action["type"], "symbol": action["symbol"],
            "note": "Nothing is saved yet. The user must click Confirm on the page."}


def propose_watchlist_add(ctx: Context, symbol: str, reason: str = "") -> dict:
    sym = str(symbol or "").strip().upper()
    if _data().q("SELECT 1 FROM universe WHERE symbol = ?", sym).empty:
        raise ToolError(f"{sym} is not in the NSE universe the app tracks.")
    ctx.ensure_candidates()
    cand = ctx.candidates.get(sym)
    return _stage(ctx, {"type": "watchlist", "symbol": sym, "reason": str(reason)[:200],
                        "levels": None if cand is None else {k: cand[k] for k in ("entry", "stop", "t1", "t2", "setup", "screen_id",
                                                                                  "ready", "to_entry_pct")}})


def propose_paper_trade(ctx: Context, symbol: str) -> dict:
    sym = str(symbol or "").strip().upper()
    ctx.ensure_candidates()
    cand = ctx.candidates.get(sym)
    if cand is None:
        raise ToolError(f"{sym} is not in today's Trade Ideas list, so the app has no plan to paper-trade.")
    return _stage(ctx, {"type": "paper", "symbol": sym, "plan": cand, "regime": ctx.state,
                        "warning": f"Market is {ctx.state}: if this fills it counts against the paper record's "
                                   "'respects the market gate' check." if ctx.state in ("ORANGE", "RED") else ""})


def apply_action(action: dict, ctx: Context) -> tuple[bool, str]:
    """Run a staged action. Called ONLY from the page's Confirm button."""
    sym = action["symbol"]
    if action["type"] == "watchlist":
        lv = action.get("levels") or {}
        now = datetime.now().isoformat(timespec="seconds")
        tier = ("TRIGGERED" if lv.get("ready") else "NEAR PIVOT" if (lv.get("to_entry_pct") or 99) <= 3 else "WATCHING") if lv else "WATCHING"
        note = (f"Copilot {now[:10]}: buy {lv['entry']}, stop {lv['stop']}, T1 {lv['t1']}, T2 {lv['t2']}" if lv
                else f"Copilot {now[:10]}: {action.get('reason') or 'watch'}")
        db.user_exec("""INSERT INTO watchlist (symbol, tier, added_on, pivot, stop, target, setup, notes, updated_at)
                        VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(symbol) DO UPDATE SET tier=excluded.tier, pivot=excluded.pivot,
                        stop=excluded.stop, target=excluded.target, setup=excluded.setup, notes=excluded.notes,
                        updated_at=excluded.updated_at""",
                     [sym, tier, now[:10], lv.get("entry"), lv.get("stop"), lv.get("t2"),
                      f"{lv.get('screen_id', '')} {lv.get('setup', '')}".strip() if lv else "", note, now])
        return True, f"{sym} saved to your watchlist ({tier})."
    if action["type"] == "paper":
        c = action["plan"]
        idea = {"symbol": sym, "kind": "pullback" if c["pool"] == "pullback" else "breakout", "ready": c["ready"],
                "qty": c["qty"], "entry": c["entry"], "max_buy": c["max_buy"], "stop": c["stop"], "t1": c["t1"], "t2": c["t2"],
                "screen_id": c["screen_id"], "setup_name": c["setup"], "verdict": c.get("app_verdict"), "score": c.get("score")}
        if idea["qty"] <= 0:  # RED market sizes to 0; a paper trade still needs a share count to measure R
            s = risk.size_position(float(config.get("risk.capital")), c["entry"], c["stop"], 1.0, None,
                                   float(config.get("risk.base_risk_pct")))
            idea["qty"] = s.qty
        return paper.add(idea, ctx.day, action.get("regime") or "GREEN")
    return False, "Unknown action."


# ----------------------------------------------------------------------------------------------- registry & schema
READ_TOOLS = {
    "get_market_regime": get_market_regime, "get_trade_candidates": get_trade_candidates, "analyze_stock": analyze_stock,
    "get_sector_rotation": get_sector_rotation, "get_scan_board": get_scan_board, "get_setup_edge": get_setup_edge,
    "size_position": size_position, "get_portfolio": get_portfolio, "get_paper_record": get_paper_record,
    "get_upcoming_earnings": get_upcoming_earnings,
}
ACTION_TOOLS = {"propose_watchlist_add": propose_watchlist_add, "propose_paper_trade": propose_paper_trade}
FINAL_TOOL = "submit_decision"


def _fn(name: str, desc: str, props: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props or {},
                                                            "required": required or []}}}


SCHEMAS = [
    _fn("get_market_regime", "Market regime (GREEN/YELLOW/ORANGE/RED), its score, size multiplier, breadth, and what the "
        "market gate allows today. Call this first for any buy decision."),
    _fn("get_trade_candidates", "Today's Trade Ideas: stocks that passed the screeners AND the release gate, with the app's "
        "plan (entry, stop, targets, shares), setup edge, and rules_allow_at_most (the hard-rule ceiling).",
        {"pool": {"type": "string", "enum": ["all", "pullback", "breakout"]},
         "limit": {"type": "integer", "minimum": 1, "maximum": 15},
         "only_ready": {"type": "boolean", "description": "Only triggered (READY/CONFIRMED) ideas"}}),
    _fn("analyze_stock", "One stock: trend, returns, distance from averages and 52-week range, RS, stage, ATR, volume, "
        "support/resistance levels, next results date, and the app plan if it is in today's Trade Ideas.",
        {"symbol": {"type": "string", "description": "NSE symbol, e.g. TCS"}}, ["symbol"]),
    _fn("get_sector_rotation", "Sector rotation: quadrant (Leading/Improving/Weakening/Lagging), RS, returns, breadth, interest.",
        {"limit": {"type": "integer", "minimum": 1, "maximum": 20}}),
    _fn("get_scan_board", "Latest Scan Board run: raw pattern hits by setup (not release-gated).",
        {"limit": {"type": "integer", "minimum": 1, "maximum": 20}, "setup": {"type": "string"}}),
    _fn("get_setup_edge", "Backtest edge of each Trade Ideas setup on the user's data: trades, win %, expectancy (R), "
        "profit factor, and whether the edge is proven.", {"screen_id": {"type": "string", "description": "e.g. S14; omit for all"}}),
    _fn("size_position", "Position size from the user's capital and risk settings, scaled by today's market multiplier.",
        {"entry": {"type": "number"}, "stop": {"type": "number"}, "symbol": {"type": "string"}}, ["entry", "stop"]),
    _fn("get_portfolio", "Open positions, portfolio heat (open risk to stops), sector concentration, and the watchlist."),
    _fn("get_paper_record", "The paper-trading record: win rate, expectancy, readiness checks for real money, recent trades.",
        {"limit": {"type": "integer", "minimum": 1, "maximum": 20}}),
    _fn("get_upcoming_earnings", "Upcoming results dates (event risk), for one symbol or the market.",
        {"symbol": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 60}}),
    _fn("propose_watchlist_add", "STAGE adding a stock to the watchlist. Nothing is saved until the user clicks Confirm.",
        {"symbol": {"type": "string"}, "reason": {"type": "string"}}, ["symbol"]),
    _fn("propose_paper_trade", "STAGE saving today's app plan for a Trade Ideas stock as a paper trade (no real money). "
        "Nothing is saved until the user clicks Confirm.", {"symbol": {"type": "string"}}, ["symbol"]),
    _fn(FINAL_TOOL, "Submit the final trade decision. Use it whenever the user asks what to buy / trade / which stocks are good. "
        "The app re-checks every pick against its hard rules and attaches its own plan numbers.",
        {"decision": {"type": "string", "enum": list(guards.VERDICTS)},
         "summary": {"type": "string", "description": "2-4 sentences: market context and why"},
         "picks": {"type": "array", "maxItems": 3, "items": {"type": "object", "properties": {
             "symbol": {"type": "string"}, "verdict": {"type": "string", "enum": list(guards.VERDICTS)},
             "why": {"type": "string", "description": "<= 50 words, cite numbers from tool results"},
             "risks": {"type": "string", "description": "<= 30 words"},
             "invalidation": {"type": "string", "description": "the price/condition that cancels the idea"},
             "evidence": {"type": "array", "items": {"type": "string"}, "description": "names of the tools whose results support this pick"}},
             "required": ["symbol", "verdict", "why", "evidence"]}},
         "next_step": {"type": "string", "description": "one concrete step for the user"}},
        ["decision", "summary", "picks"]),
]


def run_tool(ctx: Context, name: str, args: dict) -> dict:
    """Run one tool. Always returns a dict; failures come back as {"error": ...} so the conversation can continue."""
    fn = READ_TOOLS.get(name) or ACTION_TOOLS.get(name)
    if fn is None:
        return {"error": f"Unknown tool {name}."}
    try:
        out = fn(ctx, **(args or {}))
    except ToolError as exc:
        return {"error": str(exc)}
    except TypeError as exc:
        return {"error": f"Bad arguments for {name}: {exc}"}
    except Exception as exc:  # noqa: BLE001 - a broken engine must not kill the chat; the trace shows it
        name_ = type(exc).__name__
        if name_ == "DatabaseBusy":
            return {"error": "The market database is being updated right now. Try again in a minute."}
        return {"error": f"{name} failed: {name_}: {str(exc)[:200]}"}
    ctx.called.add(name)
    return out
