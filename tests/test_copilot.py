"""AI Copilot: hard-rule guards, every tool, staged actions and the tool loop, with the LLM mocked. Run: pytest -q"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swingdesk.copilot import agent, guards, tools
from swingdesk.core import db

DAY = pd.Timestamp("2026-11-05")
PROVEN = {"trades": 60, "win": 48.0, "exp": 0.31, "pf": 1.6}
UNPROVEN = {"trades": 12, "win": 40.0, "exp": 0.5, "pf": 1.2}


def cand(**kw) -> dict:
    base = {"symbol": "AAA", "screen_id": "S14", "setup": "Breakout retest", "pool": "pullback", "status": "CONFIRMED",
            "ready": True, "rs": 92, "score": 80, "sector": "IT", "entry": 100.0, "max_buy": 101.0, "stop": 94.0,
            "t1": 109.0, "t2": 118.0, "risk_pct": 6.0, "qty": 50, "risk_amount": 300.0, "app_verdict": "TRADE"}
    return {**base, **kw}


# ================================================================================================== guards
@pytest.mark.parametrize("state,sid,rs,score,ok", [
    ("RED", "S14", 99, 99, False), ("RED", "S12", 99, 99, False),
    ("ORANGE", "S14", 90, 80, True), ("ORANGE", "S12", 90, 80, True),
    ("ORANGE", "S6", 99, 99, False), ("ORANGE", "S7", 99, 99, False), ("ORANGE", "S5", 99, 99, False),
    ("YELLOW", "S7", 90, 80, True), ("YELLOW", "S7", 80, 90, False), ("YELLOW", "S7", 90, 70, False),
    ("GREEN", "S7", 50, 10, True), (None, "S7", 99, 99, False),
])
def test_market_gate(state, sid, rs, score, ok):
    assert guards.market_gate(state, sid, rs, score)[0] is ok


def test_proven_edge_needs_30_trades_and_positive_expectancy():
    assert guards.proven_edge(PROVEN)[0]
    assert not guards.proven_edge(UNPROVEN)[0]                       # too few trades, even with a great average
    assert not guards.proven_edge({"trades": 80, "exp": -0.1})[0]    # enough trades, losing
    assert not guards.proven_edge({"trades": 80, "exp": 0})[0]
    assert not guards.proven_edge(None)[0]


def test_ceiling_full_pass_is_trade():
    c = guards.ceiling(cand(), "GREEN", PROVEN)
    assert c.verdict == "TRADE" and c.reasons == []


@pytest.mark.parametrize("candidate,state,hist,heat,want", [
    (None, "GREEN", PROVEN, None, "WATCH"),                                  # not in today's gated list
    (cand(), "RED", PROVEN, None, "WATCH"),                                  # market gate
    (cand(screen_id="S7", setup="Breakout"), "ORANGE", PROVEN, None, "WATCH"),
    (cand(), "GREEN", UNPROVEN, None, "PAPER"),                              # no proven edge
    (cand(screen_id="S6"), "GREEN", PROVEN, None, "PAPER"),                  # experimental
    (cand(ready=False, status="WAIT"), "GREEN", PROVEN, None, "WATCH"),      # not triggered
    (cand(qty=0), "GREEN", PROVEN, None, "WATCH"),                           # zero size
    (cand(), "GREEN", PROVEN, {"heat_pct": 5.9, "heat_limit_pct": 6, "capital": 100000}, "WATCH"),  # heat
    (cand(), "GREEN", PROVEN, {"heat_pct": 0, "heat_limit_pct": 6, "capital": 1e6, "sector_counts": {"IT": 3},
                               "max_per_sector": 3}, "WATCH"),             # sector limit
])
def test_ceiling_caps(candidate, state, hist, heat, want):
    c = guards.ceiling(candidate, state, hist, heat)
    assert c.verdict == want and c.reasons


def test_clamp_never_raises_a_verdict():
    assert guards.clamp("TRADE", "PAPER") == "PAPER"
    assert guards.clamp("WATCH", "TRADE") == "WATCH"
    assert guards.clamp("BUY NOW!!", "TRADE") == "WATCH"


def test_review_uses_app_numbers_and_caps_the_model():
    cands = {"AAA": cand(), "BBB": cand(symbol="BBB", screen_id="S7", setup="Breakout")}
    hist = {"S14": PROVEN, "S7": UNPROVEN}
    raw = {"decision": "TRADE", "summary": "s", "picks": [
        {"symbol": "aaa", "verdict": "TRADE", "why": "RS 92", "evidence": ["get_trade_candidates"], "entry": 1, "stop": 0.5},
        {"symbol": "BBB", "verdict": "TRADE", "why": "x", "evidence": ["get_trade_candidates"]},
        {"symbol": "ZZZ", "verdict": "TRADE", "why": "made up", "evidence": ["get_trade_candidates"]},
    ]}
    v = guards.review(raw, cands, "GREEN", hist, None, {"get_trade_candidates"})
    by = {p["symbol"]: p for p in v["picks"]}
    assert by["AAA"]["verdict"] == "TRADE" and by["AAA"]["plan"]["entry"] == 100.0 and by["AAA"]["plan"]["stop"] == 94.0
    assert by["AAA"]["plan"]["rr_t1"] == 1.5 and by["AAA"]["plan"]["rr_t2"] == 3.0 and by["AAA"]["plan"]["risk_amount"] == 300.0
    assert by["BBB"]["verdict"] == "PAPER" and by["BBB"]["capped"]
    assert by["ZZZ"]["verdict"] == "WATCH" and by["ZZZ"]["plan"] is None
    assert v["decision"] == "TRADE"


def test_review_in_red_market_is_no_trade():
    v = guards.review({"picks": [{"symbol": "AAA", "verdict": "TRADE", "evidence": ["get_trade_candidates"]}]},
                      {"AAA": cand()}, "RED", {"S14": PROVEN}, None, {"get_trade_candidates"})
    assert v["decision"] == "NO TRADE" and v["picks"][0]["verdict"] == "WATCH"


def test_review_without_citation_is_capped():
    v = guards.review({"picks": [{"symbol": "AAA", "verdict": "TRADE", "evidence": ["made_up_tool"]}]},
                      {"AAA": cand()}, "GREEN", {"S14": PROVEN}, None, {"get_trade_candidates"})
    assert v["picks"][0]["verdict"] == "WATCH" and v["picks"][0]["evidence"] == []


# ================================================================================================== fake data
def _cand_df(pool: str) -> pd.DataFrame:
    if pool == "pullback":
        rows = [dict(symbol="AAA", name="Aaa Ltd", sector="IT", screen_id="S14", setup_name="Breakout retest", kind="pullback",
                     score=80.0, ready=True, close=99.0, entry=100.0, stop=94.0, t1=109.0, t2=118.0, max_buy=101.0, risk_pct=6.0,
                     to_entry_pct=1.0, qty=50, qty_full=200, rvol=1.2, ext_atr=0.8, rs=92.0, quadrant="Leading",
                     next_results=pd.Timestamp("2026-12-20"))]
    else:
        rows = [dict(symbol="BBB", name="Bbb Ltd", sector="Auto", screen_id="S7", setup_name="Breakout", score=85.0, ready=False,
                     close=200.0, entry=204.0, stop=190.0, t1=225.0, t2=246.0, max_buy=206.0, risk_pct=6.9, to_entry_pct=2.0,
                     qty=20, qty_full=70, rvol=2.0, ext_atr=1.5, rs=95.0, quadrant="Improving", next_results=None)]
    return pd.DataFrame(rows)


class FakeData:
    def __init__(self):
        self.user = {"trades": pd.DataFrame(columns=["symbol", "entry", "stop", "qty", "sector", "cap_bucket", "entry_date", "setup"]),
                     "watchlist": pd.DataFrame({"symbol": ["CCC"], "tier": ["WATCHING"]}),
                     "paper_trades": pd.DataFrame()}

    def stamp(self):
        return 1.0

    def screen_dates(self):
        return [DAY]

    def regime_row(self, d=None):
        return pd.Series({"date": DAY, "state": "GREEN", "score": 72.0, "risk_mult": 1.0, "c_trend": 15, "c_breadth": 12,
                          "c_leadership": 10, "c_distribution": 8, "c_vol": 9, "c_flow": 8, "c_leaders": 10,
                          "dist_days": 2, "ftd_flag": False})

    def q(self, sql, *params):
        if "market_breadth" in sql:
            return pd.DataFrame([{"adv": 300, "dec": 150, "pct_above50": 61.0, "pct_above200": 70.0, "new_highs": 40,
                                  "new_lows": 3, "stage2_pct": 35.0}])
        if "sector_daily" in sql:
            return pd.DataFrame([
                {"date": DAY, "sector": "IT", "quadrant": "Leading", "rs_ratio": 104, "rs_momentum": 101, "ret_5d": 2.0,
                 "ret_21d": 6.0, "pct_above50": 70, "interest_score": 80, "sudden_flag": False},
                {"date": DAY, "sector": "Metal", "quadrant": "Lagging", "rs_ratio": 95, "rs_momentum": 98, "ret_5d": -1.0,
                 "ret_21d": -4.0, "pct_above50": 30, "interest_score": 20, "sudden_flag": False}])
        if "FROM universe WHERE symbol" in sql and "name" in sql:
            return pd.DataFrame([{"name": "Aaa Ltd", "sector": "IT", "cap_bucket": "mid"}])
        if "FROM universe WHERE symbol" in sql:
            return pd.DataFrame([{"x": 1}]) if params[0] in ("AAA", "BBB", "CCC") else pd.DataFrame()
        if "min(date) d FROM earnings_calendar" in sql:
            return pd.DataFrame([{"d": pd.Timestamp("2026-12-20")}])
        if "earnings_calendar" in sql:
            return pd.DataFrame([{"symbol": "AAA", "date": pd.Timestamp("2026-11-12"), "purpose": "Results"},
                                 {"symbol": "ZZZ", "date": pd.Timestamp("2026-11-10"), "purpose": "Results"}])
        if "prices_adj" in sql:
            return pd.DataFrame([{"symbol": "AAA", "c": 104.0}])
        raise AssertionError(f"unexpected query {sql}")

    def uq(self, sql, *params):
        for name, df in self.user.items():
            if f"FROM {name}" in sql:
                return df.copy()
        raise AssertionError(sql)

    def prices(self, symbol, days=520):
        if symbol not in ("AAA", "BBB"):
            return pd.DataFrame()
        n = 140
        c = pd.Series([80 + i * 0.15 for i in range(n)])
        return pd.DataFrame({"date": pd.bdate_range(end=DAY, periods=n), "o": c - 0.5, "h": c + 1, "l": c - 1, "c": c,
                             "v": 1e5, "prev_c": c.shift(1), "ema21": c - 2, "sma50": c - 5, "sma200": c - 12,
                             "high_52w": c.max(), "low_52w": c.min(), "rs_rating": 92.0, "rs_chg_21": 4.0, "stage": 2,
                             "atr_pct": 2.1, "rvol": 1.3, "liquid": True, "vol_sma20": 1e5})


class FakeIdeas:
    from views import ideas as _real
    SETUPS = _real.SETUPS
    PULLBACK_SETUPS = _real.PULLBACK_SETUPS
    assess = staticmethod(_real.assess)
    rank_score = staticmethod(_real.rank_score)

    @staticmethod
    def _setup_history(_stamp):
        return {"S14": dict(PROVEN), "S7": dict(UNPROVEN)}

    @staticmethod
    def _build_pullback_with_gate(day, capital, risk_pct, mult):
        return _cand_df("pullback"), {"over-extended": 2}, pd.DataFrame(
            [{"symbol": "XXX", "setup": "Breakout retest", "gate_reason": "over-extended", "detail": "3.1 ATR"}])

    @staticmethod
    def _build_breakout_with_gate(day, capital, risk_pct, mult):
        return _cand_df("breakout"), {}, pd.DataFrame()


@pytest.fixture
def fake(monkeypatch):
    fd = FakeData()
    monkeypatch.setattr(tools, "_data", lambda: fd)
    monkeypatch.setattr(tools, "_ideas", lambda: FakeIdeas)
    return fd


# ================================================================================================== tools
def test_get_market_regime(fake):
    out = tools.get_market_regime(tools.Context())
    assert out["regime"] == "GREEN" and out["size_multiplier"] == 1.0 and out["breadth"]["advancers"] == 300
    assert "normal size" in out["rule"]


def test_get_trade_candidates_uses_app_builders_and_ceilings(fake):
    ctx = tools.Context()
    out = tools.get_trade_candidates(ctx)
    syms = {c["symbol"]: c for c in out["candidates"]}
    assert set(syms) == {"AAA", "BBB"} and out["total_candidates"] == 2
    assert syms["AAA"]["rules_allow_at_most"] == "TRADE" and syms["AAA"]["entry"] == 100.0
    assert syms["BBB"]["rules_allow_at_most"] == "WATCH"           # WAIT and unproven
    assert syms["AAA"]["setup_edge"]["trades"] == 60
    assert out["filtered_out_by_release_gate"]["pullback"] == {"over-extended": 2}
    assert out["blocked_examples"][0]["symbol"] == "XXX"
    assert tools.get_trade_candidates(ctx, pool="breakout")["total_candidates"] == 1
    assert tools.get_trade_candidates(ctx, only_ready=True)["total_candidates"] == 1


def test_analyze_stock(fake):
    out = tools.analyze_stock(tools.Context(), "aaa")
    assert out["symbol"] == "AAA" and out["in_todays_trade_ideas"] and out["app_plan"]["stop"] == 94.0
    assert out["rs_rating"] == 92 and out["stage"] == 2 and "support" in out["support_resistance"]
    assert out["rules_allow_at_most"] == "TRADE"


def test_analyze_stock_unknown_symbol_is_a_tool_error(fake):
    assert "No price data" in tools.run_tool(tools.Context(), "analyze_stock", {"symbol": "NOPE"})["error"]


def test_get_sector_rotation(fake):
    out = tools.get_sector_rotation(tools.Context())
    assert out["leading"] == ["IT"] and out["lagging"] == ["Metal"] and len(out["top_by_interest"]) == 2


def test_get_scan_board(fake, monkeypatch):
    from swingdesk.scanboard import runner
    monkeypatch.setattr(runner, "runs", lambda limit=60: pd.DataFrame([{"id": 3, "run_at": "2026-11-05T20:00", "asof": "2026-11-05",
                                                                         "universe": "nifty500"}]))
    monkeypatch.setattr(runner, "results", lambda rid: pd.DataFrame(
        [{"Symbol": "AAA", "Setup": "VCP", "Status": "NEAR", "Score": 80.0, "Close": 99.0, "Entry": 100.0, "Stop": 95.0}] * 30))
    out = tools.get_scan_board(tools.Context(), limit=5)
    assert out["hits"] == 30 and len(out["results"]) == 5 and out["by_setup"] == {"VCP": 30} and "NOT passed" in out["note"]


def test_get_setup_edge(fake):
    out = tools.get_setup_edge(tools.Context())
    by = {s["screen_id"]: s for s in out["setups"]}
    assert by["S14"]["proven_edge"] and not by["S7"]["proven_edge"] and by["S14"]["allowed_in_orange"]
    assert "error" in tools.run_tool(tools.Context(), "get_setup_edge", {"screen_id": "S99"})


def test_size_position(fake):
    out = tools.size_position(tools.Context(), 100, 95, "AAA")
    assert out["market_multiplier"] == 1.0 and out["qty"] > 0 and out["per_share_risk"] == 5
    assert "error" in tools.run_tool(tools.Context(), "size_position", {"entry": 100, "stop": 105})


def test_get_portfolio_sets_heat(fake):
    fake.user["trades"] = pd.DataFrame([{"symbol": "AAA", "entry": 100.0, "stop": 90.0, "qty": 1000, "sector": "IT",
                                         "cap_bucket": "mid", "entry_date": "2026-11-01", "setup": "S14"}])
    ctx = tools.Context()
    out = tools.get_portfolio(ctx)
    assert out["open_positions"] == 1 and out["heat_pct"] == 1.0 and out["positions"][0]["open_pnl"] == 4000
    assert ctx.heat["sector_counts"] == {"IT": 1} and out["watchlist"]["symbols"] == ["CCC"]


def test_get_paper_record(fake):
    assert tools.get_paper_record(tools.Context())["trades"] == 0
    fake.user["paper_trades"] = pd.DataFrame([{"id": 1, "symbol": "AAA", "setup": "S14", "status": "CLOSED", "plan_date": "2026-10-01",
                                               "entry_date": "2026-10-02", "exit_date": "2026-10-10", "r_multiple": 1.2,
                                               "pnl": 1200.0, "regime_state": "GREEN", "exit_reason": "Target 2"}])
    out = tools.get_paper_record(tools.Context())
    assert out["stats"]["closed"] == 1 and out["ready_for_real_money"] is False and out["recent"][0]["symbol"] == "AAA"


def test_get_upcoming_earnings(fake):
    out = tools.get_upcoming_earnings(tools.Context())
    assert out["events"][0]["symbol"] == "AAA"       # today's candidates first
    assert out["events"][0]["trading_days_away"] == 5


def test_run_tool_reports_failures_without_raising(fake, monkeypatch):
    ctx = tools.Context()
    assert "Unknown tool" in tools.run_tool(ctx, "place_order", {})["error"]
    assert "Bad arguments" in tools.run_tool(ctx, "get_portfolio", {"bogus": 1})["error"]
    monkeypatch.setitem(tools.READ_TOOLS, "get_market_regime", lambda ctx: 1 / 0)
    assert "ZeroDivisionError" in tools.run_tool(ctx, "get_market_regime", {})["error"]
    assert "get_market_regime" not in ctx.called


def test_compact_keeps_results_small():
    big = {"rows": [{"symbol": f"S{i}", "note": "x" * 50} for i in range(500)], "regime": "GREEN"}
    text = tools.compact(big, 2000)
    assert len(text) <= 2000 and json.loads(text)["_truncated"] and json.loads(text)["regime"] == "GREEN"


def test_no_tool_can_place_orders():
    names = {t["function"]["name"] for t in tools.SCHEMAS}
    assert not any(w in n for n in names for w in ("order", "buy", "sell", "trade_now"))
    assert set(tools.ACTION_TOOLS) == {"propose_watchlist_add", "propose_paper_trade"}


# ================================================================================================== staged actions
@pytest.fixture
def udb(tmp_path, monkeypatch):
    monkeypatch.setenv("SWINGDESK_USER_DB", str(tmp_path / "u.sqlite"))
    db.user_conn().close()
    return tmp_path


def test_actions_are_staged_not_written(fake, udb):
    ctx = tools.Context()
    assert tools.propose_watchlist_add(ctx, "AAA")["staged"]
    assert tools.propose_paper_trade(ctx, "AAA")["staged"]
    assert len(ctx.pending) == 2
    assert db.user_query("SELECT * FROM watchlist").empty and db.user_query("SELECT * FROM paper_trades").empty
    assert "not in today's Trade Ideas" in tools.run_tool(ctx, "propose_paper_trade", {"symbol": "CCC"})["error"]
    assert "not in the NSE universe" in tools.run_tool(ctx, "propose_watchlist_add", {"symbol": "NOPE"})["error"]


def test_confirmed_actions_write_through_app_code(fake, udb):
    ctx = tools.Context()
    tools.propose_watchlist_add(ctx, "AAA")
    tools.propose_paper_trade(ctx, "AAA")
    for a in list(ctx.pending):
        ok, msg = tools.apply_action(a, ctx)
        assert ok, msg
    wl = db.user_query("SELECT * FROM watchlist")
    pt = db.user_query("SELECT * FROM paper_trades")
    assert wl["symbol"].tolist() == ["AAA"] and wl["pivot"].iloc[0] == 100.0
    assert pt["symbol"].tolist() == ["AAA"] and pt["stop"].iloc[0] == 94.0 and pt["kind"].iloc[0] == "pullback"
    ok, msg = tools.apply_action(ctx.pending[1], ctx)   # paper.add refuses a second active trade
    assert not ok and "already" in msg


# ================================================================================================== agent loop
class Resp:
    def __init__(self, code=200, body=None, headers=None, text=""):
        self.status_code, self._body, self.headers, self.text = code, body, headers or {}, text or json.dumps(body or {})

    def json(self):
        if self._body is None:
            raise ValueError
        return self._body


def tool_msg(*calls, content=""):
    return Resp(body={"choices": [{"message": {"content": content, "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]},
        "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 1000, "completion_tokens": 50,
                                                   "prompt_tokens_details": {"cached_tokens": 800}}})


def text_msg(text, finish="stop"):
    return Resp(body={"choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": {}})


class Script:
    """A fake provider: returns queued responses and records each request body."""

    def __init__(self, *responses):
        self.responses, self.bodies = list(responses), []

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.bodies.append(__import__("copy").deepcopy(json))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


S = agent.Settings(endpoint="https://api.example.com/openai/v1", model="openai/gpt-oss-20b", api_key="k")


def test_missing_api_key_is_a_clear_error():
    with pytest.raises(agent.CopilotError) as e:
        agent.ask(agent.Settings("https://x", "m", ""), [], "hi", tools.Context(), post=Script())
    assert e.value.kind == "no_key" and "AI_API_KEY" in str(e.value)


def test_full_decision_flow_is_guarded(fake):
    post = Script(
        tool_msg(("get_market_regime", {}), ("get_trade_candidates", {"limit": 5})),
        tool_msg(("submit_decision", {"decision": "TRADE", "summary": "GREEN market, one proven setup.", "picks": [
            {"symbol": "AAA", "verdict": "TRADE", "why": "S14 +0.31R over 60 trades, RS 92",
             "evidence": ["get_trade_candidates", "get_market_regime"]},
            {"symbol": "BBB", "verdict": "TRADE", "why": "strong RS", "evidence": ["get_trade_candidates"]}]})))
    ctx = tools.Context()
    res = agent.ask(S, [], "Which stocks are good for a swing trade?", ctx, post=post)
    assert [t["tool"] for t in res.trace] == ["get_market_regime", "get_trade_candidates", "submit_decision"]
    by = {p["symbol"]: p for p in res.verdict["picks"]}
    assert by["AAA"]["verdict"] == "TRADE" and by["AAA"]["plan"]["entry"] == 100.0
    assert by["BBB"]["verdict"] == "WATCH" and by["BBB"]["capped"]
    assert res.usage["cached_tokens"] == 1600 and res.usage["model_calls"] == 2
    first = post.bodies[0]
    assert first["messages"][0]["content"] == agent.SYSTEM_PROMPT and first["tools"] == tools.SCHEMAS  # stable cacheable prefix
    assert first["reasoning_effort"] == "low"
    tool_results = [m for m in post.bodies[1]["messages"] if m["role"] == "tool"]
    assert len(tool_results) == 2 and all(len(m["content"]) <= tools.MAX_RESULT_CHARS for m in tool_results)


def test_failed_tool_is_traced_and_the_chat_continues(fake, monkeypatch):
    monkeypatch.setitem(tools.READ_TOOLS, "get_sector_rotation", lambda ctx, limit=8: (_ for _ in ()).throw(RuntimeError("db gone")))
    post = Script(tool_msg(("get_sector_rotation", {})), text_msg("Sector data is unavailable right now."))
    res = agent.ask(S, [], "Which sectors lead?", tools.Context(), post=post)
    assert res.trace[0]["ok"] is False and "db gone" in res.trace[0]["summary"]
    assert res.answer.startswith("Sector data") and res.verdict is None


def test_round_cap_forces_a_final_answer(fake):
    s = agent.Settings(S.endpoint, S.model, S.api_key, max_rounds=3)
    post = Script(tool_msg(("get_market_regime", {})), tool_msg(("get_market_regime", {})),
                  text_msg("Market is GREEN; I could not finish the full review."))
    res = agent.ask(s, [], "q", tools.Context(), post=post)
    assert res.stopped == "round limit"
    last = post.bodies[-1]
    assert [t["function"]["name"] for t in last["tools"]] == ["submit_decision"]
    assert res.answer.startswith("Market is GREEN")


def test_tool_call_cap(fake):
    s = agent.Settings(S.endpoint, S.model, S.api_key, max_tool_calls=2)
    post = Script(tool_msg(("get_market_regime", {}), ("get_sector_rotation", {}), ("get_portfolio", {})), text_msg("done"))
    res = agent.ask(s, [], "q", tools.Context(), post=post)
    assert [t["ok"] for t in res.trace] == [True, True, False] and "limit" in res.trace[2]["summary"]


@pytest.mark.parametrize("response,kind", [
    (Resp(401, {"error": {"message": "bad key"}}), "auth"),
    (Resp(400, {"error": {"message": "model not found"}}), "request"),
    (requests.Timeout(), "timeout"),
    (requests.ConnectionError(), "network"),
    (Resp(200, None, text="<html>"), "provider"),
])
def test_provider_errors_are_typed(response, kind):
    with pytest.raises(agent.CopilotError) as e:
        agent.ask(S, [], "q", tools.Context(), post=Script(response))
    assert e.value.kind == kind


def test_rate_limit_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    waited = []
    monkeypatch.setattr(agent.time, "sleep", waited.append)
    groq = ("Rate limit reached for model openai/gpt-oss-20b on tokens per minute (TPM): Limit 8000, Used 5225, "
            "Requested 4488. Please try again in 12.8475s.")
    post = Script(Resp(429, {"error": {"message": groq}}, text=groq), text_msg("hello"))
    res = agent.ask(S, [], "q", tools.Context(), post=post)
    assert res.answer == "hello" and waited == [pytest.approx(13.3475)] and res.usage["rate_limit_wait_s"] == 13.3


def test_rate_limit_gives_up(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    post = Script(*[Resp(429, {"error": {}}) for _ in range(agent.RATE_LIMIT_TRIES)])
    with pytest.raises(agent.CopilotError) as e:
        agent.ask(S, [], "q", tools.Context(), post=post)
    assert e.value.kind == "rate_limit"


def test_empty_answer_is_an_error():
    with pytest.raises(agent.CopilotError) as e:
        agent.ask(S, [], "q", tools.Context(), post=Script(text_msg("", finish="length")))
    assert e.value.kind == "empty"


def test_history_is_trimmed_and_text_only():
    hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)]
    post = Script(text_msg("ok"))
    agent.ask(S, hist, "q", tools.Context(), post=post)
    msgs = post.bodies[0]["messages"]
    assert len(msgs) == 1 + agent.HISTORY_TURNS + 1 and msgs[-1]["content"] == "q"
    assert agent.history_text({"decision": "NO TRADE", "picks": [], "summary": "RED"}, "").startswith("Decision: NO TRADE")


BAD_TOOL = Resp(400, {"error": {"message": "Tool call validation failed: attempted to call tool "
                                "'get_market_regime<|channel|>commentary' which was not in request.tools",
                                "code": "tool_use_failed"}})


def test_malformed_tool_call_400_is_retried():
    post = Script(BAD_TOOL, text_msg("ok"))
    assert agent.ask(S, [], "q", tools.Context(), post=post).answer == "ok" and len(post.bodies) == 2


def test_malformed_tool_call_400_gives_a_clear_error():
    with pytest.raises(agent.CopilotError) as e:
        agent.ask(S, [], "q", tools.Context(), post=Script(BAD_TOOL, BAD_TOOL, BAD_TOOL))
    assert e.value.kind == "bad_tool_call" and "gpt-oss-120b" in str(e.value)


def test_leaked_channel_tag_in_tool_name_is_stripped(fake):
    post = Script(tool_msg(("get_market_regime<|channel|>commentary", {})), text_msg("GREEN"))
    res = agent.ask(S, [], "q", tools.Context(), post=post)
    assert res.trace[0]["tool"] == "get_market_regime" and res.trace[0]["ok"]


def test_daily_rate_limit_fails_fast(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda s: pytest.fail("should not wait for a daily limit"))
    text = "Rate limit reached on tokens per day (TPD). Please try again in 7m12s."
    with pytest.raises(agent.CopilotError) as e:
        agent.ask(S, [], "q", tools.Context(), post=Script(Resp(429, {"error": {"message": text}}, text=text)))
    assert e.value.kind == "rate_limit" and "daily" in str(e.value)


def test_request_stays_small_for_free_tier_limits():
    """System prompt + tool list are sent with every request; keep them well under an 8k tokens/minute budget."""
    prefix = len(agent.SYSTEM_PROMPT) + len(json.dumps(tools.SCHEMAS))
    assert prefix / 3.5 < 1800 and tools.MAX_RESULT_CHARS <= 3000
    assert agent._body(S, [], tools.SCHEMAS, "auto")["max_completion_tokens"] <= 1000
