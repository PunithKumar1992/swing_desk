"""The Copilot's tool-calling loop over an OpenAI-compatible chat-completions API (Groq by default).

Production guards: per-request timeout, an overall deadline, a cap on rounds and tool calls, retries for 429/5xx,
clear error types for the page, and a trace of every tool call. The system prompt and tool list are byte-stable and
sent first, so providers with automatic prefix caching (Groq does this for supported models) can reuse them.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import requests

from . import guards, tools

MAX_ROUNDS = 6            # model calls per question
MAX_TOOL_CALLS = 14       # tool executions per question
REQUEST_TIMEOUT = (10, 60)  # (connect, read) seconds per model call
DEADLINE_SEC = 150        # whole question
HISTORY_TURNS = 6         # previous user/assistant messages sent for context

SYSTEM_PROMPT = """You are SwingDesk Copilot, a careful research assistant inside a swing-trading app for NSE (India) stocks.
The app uses END-OF-DAY data. You have tools that run the app's own engines. You have no news, no intraday data,
no web search and no broker access. You can never place an order.

How to work:
- Use tools for every fact. Never invent prices, levels, earnings dates, fundamentals or catalysts.
- For "what should I buy / which stocks are good / best trade" questions: call get_market_regime, get_trade_candidates,
  and get_portfolio (add get_setup_edge or analyze_stock when useful), then call submit_decision.
- The app's hard rules decide the maximum verdict; you may only keep or lower it:
  * Market gate: RED = no new buys. ORANGE = only pullback (S14) and 20 EMA (S12) setups. YELLOW = only RS/score leaders.
  * Release gate: only stocks returned by get_trade_candidates passed it. Scan Board hits and analyze_stock alone are not enough.
  * Edge: TRADE needs a proven positive expectancy on the user's data (>= 30 backtest trades, expectancy > 0R).
    Otherwise at most PAPER. A WAIT (not triggered) idea is at most WATCH.
  * Each candidate's rules_allow_at_most field is that ceiling. Respect it.
- NO TRADE is a good, normal answer when nothing qualifies. Capital preservation comes first.
- In each pick, cite the tools you used in "evidence" and quote their numbers (RS, expectancy, risk %, regime).
  Do not write your own entry/stop/target/share numbers: the app attaches its own plan.
- Never promise profit or state a probability that a stock will rise. Setup win rates are past, setup-level statistics.
- propose_watchlist_add / propose_paper_trade only STAGE an action; say the user must click Confirm. Use them only
  when the user asks to save something.
- Be brief and plain-spoken for a beginner-to-intermediate trader. This is research, not investment advice."""


class CopilotError(Exception):
    """A user-facing failure (missing key, provider rejected the request, timeout ...)."""

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind


@dataclass
class Settings:
    endpoint: str
    model: str
    api_key: str
    reasoning_effort: str = "low"
    timeout: tuple = REQUEST_TIMEOUT
    max_rounds: int = MAX_ROUNDS
    max_tool_calls: int = MAX_TOOL_CALLS
    deadline_sec: float = DEADLINE_SEC


@dataclass
class Result:
    answer: str
    verdict: dict | None = None
    trace: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    stopped: str = ""   # why the loop stopped early, if it did


def check_settings(s: Settings) -> None:
    if not (s.api_key or "").strip():
        raise CopilotError("No API key is set. Add AI_API_KEY to Streamlit Secrets (on Streamlit Cloud) or save a key "
                           "in the Configuration tab.", "no_key")
    if not (s.endpoint or "").strip().startswith(("http://", "https://")):
        raise CopilotError("The API base URL must start with https://", "config")
    if not (s.model or "").strip():
        raise CopilotError("No model is set in the Configuration tab.", "config")


def _detail(resp) -> str:
    try:
        err = resp.json().get("error", {})
        return str(err.get("message") or err)[:300]
    except (ValueError, AttributeError):
        return (resp.text or "")[:300]


def _bad_tool_call(resp) -> bool:
    """Groq's 400 for a model-generated tool call it could not validate (code tool_use_failed)."""
    text = (resp.text or "").lower()
    return "tool_use_failed" in text or "tool call validation failed" in text


RATE_LIMIT_TRIES = 5        # free tiers allow ~8k tokens/minute; a multi-round question can need a pause
RATE_LIMIT_MAX_WAIT = 30    # seconds per pause


def _post(s: Settings, body: dict, post=requests.post, waits: list | None = None) -> dict:
    """One chat-completions call with retries for rate limits and server errors."""
    url = s.endpoint.strip().rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {s.api_key.strip()}", "Content-Type": "application/json"}
    tries = max(3, RATE_LIMIT_TRIES)
    for attempt in range(tries):
        try:
            resp = post(url, headers=headers, json=body, timeout=s.timeout)
        except requests.Timeout as exc:
            raise CopilotError("The model provider did not answer in time. Try again, or ask a narrower question.",
                               "timeout") from exc
        except requests.RequestException as exc:
            raise CopilotError(f"Could not reach the model provider: {type(exc).__name__}.", "network") from exc
        code = resp.status_code
        if code == 200:
            try:
                return resp.json()
            except ValueError as exc:
                raise CopilotError("The provider returned a response that is not JSON.", "provider") from exc
        if code in (401, 403):
            raise CopilotError(f"The provider rejected the API key (HTTP {code}). Check AI_API_KEY.", "auth")
        if code == 429 and attempt < tries - 1:
            wait = resp.headers.get("Retry-After")
            m = re.search(r"try again in\s*([0-9.]+)\s*(ms|s)", resp.text or "", re.IGNORECASE)
            sec = (float(m.group(1)) / (1000 if m.group(2).lower() == "ms" else 1)) if m else float(wait) if wait else 2.0
            if "per day" in (resp.text or "").lower() or sec > RATE_LIMIT_MAX_WAIT:
                raise CopilotError("The provider's daily or long rate limit was reached. Try again later, or use a paid tier.",
                                   "rate_limit")
            sec = min(max(sec + 0.5, 1.0), RATE_LIMIT_MAX_WAIT)
            if waits is not None:
                waits.append(sec)
            time.sleep(sec)
            continue
        if code >= 500 and attempt < 1:
            time.sleep(1.5)
            continue
        if code == 400 and _bad_tool_call(resp):
            # gpt-oss sometimes garbles a tool name (e.g. "name<|channel|>commentary") and Groq rejects the whole
            # generation. The output is sampled, so a fresh attempt usually succeeds.
            if attempt < 2:
                continue
            raise CopilotError("The model kept producing malformed tool calls (a known gpt-oss issue). Try again, or set "
                               "the model to openai/gpt-oss-120b in Configuration / AI_MODEL.", "bad_tool_call")
        if code == 429:
            raise CopilotError("The provider's rate limit was reached. Wait a minute and try again.", "rate_limit")
        raise CopilotError(f"Provider error HTTP {code}: {_detail(resp)}", "provider" if code >= 500 else "request")
    raise CopilotError("The provider kept failing. Try again later.", "provider")


def _body(s: Settings, messages: list, tool_schemas: list | None, tool_choice) -> dict:
    body = {"model": s.model.strip(), "messages": messages, "temperature": 0.2, "max_completion_tokens": 1000}
    if tool_schemas:
        body["tools"] = tool_schemas
        body["tool_choice"] = tool_choice
    if s.model.strip().lower().startswith("openai/gpt-oss-"):
        body["reasoning_effort"] = s.reasoning_effort
        body["include_reasoning"] = False
    return body


def _args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except ValueError:
        return {}


def _short(result: dict) -> str:
    """One line for the trace."""
    if "error" in result:
        return "error: " + str(result["error"])[:160]
    bits = []
    for k in ("regime", "total_candidates", "shown", "symbol", "rules_allow_at_most", "heat_pct", "hits", "staged", "trades"):
        if k in result:
            bits.append(f"{k}={result[k]}")
    if "setups" in result:
        bits.append(f"setups={len(result['setups'])}")
    if "events" in result:
        bits.append(f"events={len(result['events'])}")
    return ", ".join(bits) or "ok"


def history_text(verdict: dict | None, answer: str) -> str:
    """What an earlier turn looks like in the history (no tool dumps, just the outcome)."""
    if not verdict:
        return answer[:1200]
    picks = "; ".join(f"{p['symbol']} {p['verdict']}" for p in verdict["picks"]) or "none"
    return f"Decision: {verdict['decision']}. Picks: {picks}. {verdict.get('summary', '')}"[:1200]


def ask(s: Settings, history: list[dict], question: str, ctx: tools.Context, post=requests.post,
        clock=time.monotonic) -> Result:
    """Answer one question, calling tools as needed. Raises CopilotError for problems the user must fix."""
    check_settings(s)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-HISTORY_TURNS:] if m.get("content")]
    messages.append({"role": "user", "content": question})
    res = Result(answer="")
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "model_calls": 0, "rate_limit_wait_s": 0.0}
    waits: list = []
    start, n_tools = clock(), 0
    final_schema = [t for t in tools.SCHEMAS if t["function"]["name"] == tools.FINAL_TOOL]
    for rnd in range(1, s.max_rounds + 1):
        why = ("time limit" if clock() - start > s.deadline_sec else "tool-call limit" if n_tools >= s.max_tool_calls
               else "round limit" if rnd == s.max_rounds else "")
        if why and rnd > 1:
            res.stopped = res.stopped or why
            messages.append({"role": "user", "content": "Tool budget used up. Decide now with the evidence you have: call "
                                                        "submit_decision if this was a trade question, otherwise answer briefly."})
            body = _body(s, messages, final_schema, "auto")
        else:
            body = _body(s, messages, tools.SCHEMAS, "auto")
        data = _post(s, body, post, waits)
        usage["rate_limit_wait_s"] = round(sum(waits), 1)
        usage["model_calls"] += 1
        u = data.get("usage") or {}
        usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
        usage["cached_tokens"] += int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        try:
            msg = data["choices"][0]["message"]
            finish = data["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise CopilotError("The provider returned an unexpected response shape.", "provider") from exc
        calls = msg.get("tool_calls") or []
        if not calls:
            res.answer = (msg.get("content") or "").strip()
            if not res.answer:
                raise CopilotError(f"The model returned an empty answer (finish reason: {finish}). Try again or pick a "
                                   "larger model.", "empty")
            if finish == "length":
                res.answer += "\n\n*The provider cut this answer off at its token limit.*"
            break
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        finished = False
        for call in calls:
            fn = (call.get("function") or {})
            name, args = str(fn.get("name", "")).split("<|")[0].strip(), _args(fn.get("arguments"))  # drop leaked tags
            t0 = clock()
            if name == tools.FINAL_TOOL:
                tools.prepare_review(ctx)
                res.verdict = guards.review(args, ctx.candidates, ctx.state, ctx.histories, ctx.heat, ctx.called,
                                            *ctx.yellow())
                result = {"accepted": True, "decision_after_rules": res.verdict["decision"]}
                finished = True
            elif n_tools >= s.max_tool_calls:
                result = {"error": "Tool-call limit reached for this question. Answer with what you have."}
            else:
                n_tools += 1
                result = tools.run_tool(ctx, name, args)
            res.trace.append({"round": rnd, "tool": name, "args": args, "ok": "error" not in result,
                              "summary": _short(result) if name != tools.FINAL_TOOL else f"decision={args.get('decision')}",
                              "ms": int((clock() - t0) * 1000)})
            messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": tools.compact(result)})
        if finished:
            res.answer = (msg.get("content") or "").strip() or res.verdict.get("summary", "")
            break
    else:
        res.stopped = res.stopped or "round limit"
        res.answer = res.answer or "I hit the limit of tool rounds before finishing. Ask a narrower question."
    res.usage = usage
    return res
