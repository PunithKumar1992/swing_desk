"""Optional LLM research screen, isolated from SwingDesk's trading logic.

This module reads existing Trade Ideas and asks an OpenAI-compatible chat
completion endpoint to explain one selected candidate. It never computes or
changes entries, stops, targets, quantities, watchlists, or trades.

The page is registered in app.py under the Research navigation group.
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import re
import time
from ctypes import byref, wintypes

import pandas as pd
import requests
import streamlit as st

from swingdesk.core import config
from ui import data
from views import ideas


DEFAULT_ENDPOINT = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"
SETTINGS_PATH = config.ROOT / "data" / "ai_research_settings.json"


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _protect_secret(value: bytes, decrypt: bool = False) -> bytes:
    """Protect the API key with Windows DPAPI, scoped to the current user account."""
    if os.name != "nt":
        raise RuntimeError("Persistent API key storage is currently supported on Windows only.")
    source = (ctypes.c_ubyte * len(value)).from_buffer_copy(value)
    source_blob = _DataBlob(len(value), ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte)))
    result_blob = _DataBlob()
    crypt32 = ctypes.WinDLL("Crypt32", use_last_error=True)
    if decrypt:
        call = crypt32.CryptUnprotectData
        call.argtypes = [ctypes.POINTER(_DataBlob), ctypes.POINTER(wintypes.LPWSTR),
                         ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.c_void_p,
                         wintypes.DWORD, ctypes.POINTER(_DataBlob)]
        ok = call(byref(source_blob), None, None, None, None, 0, byref(result_blob))
    else:
        call = crypt32.CryptProtectData
        call.argtypes = [ctypes.POINTER(_DataBlob), wintypes.LPCWSTR, ctypes.POINTER(_DataBlob),
                         ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_DataBlob)]
        ok = call(byref(source_blob), "SwingDesk AI Research API key", None, None, None, 0, byref(result_blob))
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result_blob.pbData, result_blob.cbData)
    finally:
        kernel32 = ctypes.WinDLL("Kernel32", use_last_error=True)
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        kernel32.LocalFree.restype = ctypes.c_void_p
        kernel32.LocalFree(ctypes.cast(result_blob.pbData, ctypes.c_void_p))


def _from_secrets(settings: dict) -> dict:
    """AI_API_KEY / AI_ENDPOINT / AI_MODEL in Streamlit Secrets (or env) win over the local file. Use these on Streamlit
    Cloud: its disk is wiped on every restart and Windows key encryption is not available there."""
    from swingdesk.core.cloud_sync import _secret
    for key, name in (("api_key", "AI_API_KEY"), ("endpoint", "AI_ENDPOINT"), ("model", "AI_MODEL")):
        v = _secret(name)
        if v:
            settings[key] = v
            settings["from_secrets"] = True
    return settings


def _load_settings() -> tuple[dict, str | None]:
    settings, err = _load_file_settings()
    return _from_secrets(settings), err


def _load_file_settings() -> tuple[dict, str | None]:
    settings = {"endpoint": DEFAULT_ENDPOINT, "model": DEFAULT_MODEL, "api_key": ""}
    if not SETTINGS_PATH.exists():
        return settings, None
    try:
        saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        settings["endpoint"] = saved.get("endpoint") or DEFAULT_ENDPOINT
        settings["model"] = saved.get("model") or DEFAULT_MODEL
        protected = saved.get("api_key_protected")
        if protected:
            settings["api_key"] = _protect_secret(base64.b64decode(protected), decrypt=True).decode("utf-8")
        return settings, None
    except Exception as exc:  # noqa: BLE001 - display recoverable local settings errors in the UI
        return settings, str(exc)


def _save_settings(endpoint: str, model: str, api_key: str) -> None:
    protected = base64.b64encode(_protect_secret(api_key.strip().encode("utf-8"))).decode("ascii") if api_key.strip() else ""
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps({"endpoint": endpoint.strip(), "model": model.strip(),
                                         "api_key_protected": protected}, indent=2), encoding="utf-8")


def _ask_model(endpoint: str, model: str, api_key: str, payload: dict) -> str:
    """Call an OpenAI-compatible chat completions API with saved local settings."""
    url = endpoint.strip().rstrip("/") + "/chat/completions"
    prompt = (
        "Review one swing-trading candidate for a beginner. Use only the supplied "
        "SwingDesk data. The app uses end-of-day data; no intraday chart, live news, "
        "web search, or company financial statements were supplied. Do not claim you "
        "checked them. Do not invent support/resistance levels, catalysts, fundamentals, "
        "upcoming events, or chart patterns. If a value is missing, say 'Not provided'. "
        "Treat prices, setup, regime, sector label, and quantities as reported app data, "
        "not independently verified facts. Do not call this a recommendation or tell "
        "the user to buy/sell. Do not recalculate or alter the supplied entry, stop, "
        "targets, or risk figures.\n\n"
        "Return exactly these short headings: 'What the app detected', 'Risks and "
        "limitations', 'What to verify yourself'. Keep each section to 2-4 bullets. "
        "Distinguish supplied data from interpretation.\n\n"
        "SwingDesk data (JSON):\n" + json.dumps(payload, ensure_ascii=False, default=str)
    )
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"},
        json={
            "model": model.strip(),
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "Be evidence-grounded, concise, and explicit about uncertainty."},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60,
    )
    response.raise_for_status()
    body = response.json()
    return body["choices"][0]["message"]["content"]


def _agent_call(endpoint: str, model: str, api_key: str, system: str, prompt: str,
                max_tokens: int = 320) -> str:
    """One role-specific completion for the Bull / Bear / Judge review."""
    request_body = {
        "model": model.strip(), "temperature": 0.2, "max_completion_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    }
    if model.strip().lower().startswith("openai/gpt-oss-"):
        # GPT-OSS spends completion tokens on reasoning; a low effort leaves room for visible text.
        request_body.update({"reasoning_effort": "low", "include_reasoning": False})
    response = None
    for attempt in range(3):
        response = requests.post(
            endpoint.strip().rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"},
            json=request_body,
            timeout=90,
        )
        if response.status_code != 429 or attempt == 2:
            break
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            wait_seconds = float(retry_after)
        else:
            match = re.search(r"try again in\s*([0-9.]+)\s*(ms|s)", response.text, flags=re.IGNORECASE)
            wait_seconds = (float(match.group(1)) / 1000 if match and match.group(2).lower() == "ms"
                            else float(match.group(1)) if match else 1.0)
        time.sleep(min(max(wait_seconds + 0.1, 0.2), 15))
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    content = choice["message"].get("content")
    if not content or not content.strip():
        finish = choice.get("finish_reason", "unknown")
        raise ValueError(f"The provider returned no visible answer (finish reason: {finish}). Try a lower reasoning effort or another model.")
    if choice.get("finish_reason") == "length":
        content = content.rstrip() + "\n\n*Provider cut off this response at its token limit.*"
    return content


def _candidate_evidence(day, regime, kind: str = "breakout") -> tuple[pd.DataFrame, dict, list[dict]]:
    """Build compact evidence for every current Trade Ideas candidate, in app rank order.

    The returned DataFrame is the same plan Trade Ideas shows (entry/stop/targets/qty/verdict), so the debate
    can never disagree with the plan the user will actually see.
    """
    mult = float(regime["risk_mult"]) if regime is not None else 1.0
    state = regime["state"] if regime is not None else "GREEN"
    build = ideas._build_pullback if kind == "pullback" else ideas._build
    candidates, _ = build(day, float(config.get("risk.capital")), float(config.get("risk.base_risk_pct")), mult)
    histories = ideas._setup_history(data.stamp())
    if candidates.empty:
        return candidates, histories, []
    candidates = ideas.assess(candidates, histories, state)
    candidates["_agent_rank"] = ideas.rank_score(candidates, histories)
    candidates = candidates.sort_values("_agent_rank", ascending=False).reset_index(drop=True)
    records = []
    for rank, row in enumerate(candidates.to_dict("records"), 1):
        h = histories.get(row["screen_id"], {})
        days_to_results = None
        if pd.notna(row.get("next_results")):
            days_to_results = len(pd.bdate_range(pd.Timestamp(day), pd.Timestamp(row["next_results"]))) - 1
        rvol, ext = row.get("rvol"), row.get("ext_atr")
        planned_shares = int(row["qty"])
        loss_at_stop = round(max(0, planned_shares * (float(row["entry"]) - float(row["stop"]))), 0)
        configured_capital = float(config.get("risk.capital"))
        records.append({
            "symbol": row["symbol"], "setup": row["setup_name"], "candidate_rank": rank,
            "status": "READY" if row["ready"] else "WAIT", "verdict": row["verdict"],
            "score": round(row["score"], 1), "sector": row["sector"], "cap_bucket": row["cap"],
            "rotation": row["quadrant"], "RS": row["rs"],
            "close": row["close"], "entry": row["entry"], "stop": row["stop"], "max_buy": row["max_buy"],
            "T1": row["t1"], "T2": row["t2"], "stop_distance_pct": round(row["risk_pct"], 1),
            "planned_shares": planned_shares,
            "estimated_loss_at_stop_rupees": loss_at_stop,
            "account_risk_pct_at_stop": round(loss_at_stop / configured_capital * 100, 3) if configured_capital > 0 else None,
            "configured_capital_rupees": configured_capital,
            "to_entry_pct": round(row["to_entry_pct"], 1),
            "rvol": round(rvol, 1) if rvol is not None and pd.notna(rvol) else None,
            "ext_atr": round(ext, 1) if ext is not None and pd.notna(ext) else None,
            "atr_pct": round(row["atr_pct"], 1),
            "setup_history": {"trades": int(h.get("trades") or 0), "win_pct": h.get("win"),
                              "expectancy_R": h.get("exp"), "profit_factor": h.get("pf"),
                              "expectancy_ci90_low_R": h.get("ci_lo"), "expectancy_ci90_high_R": h.get("ci_hi")},
            "days_to_results": days_to_results,
            "days_since_breakout": _num(row.get("days_since_brk")), "dist_from_zone_pct": _num(row.get("dist_pct"), 1),
            "candle": row.get("candle") if isinstance(row.get("candle"), str) else None,
            "rule_reason": (_plain(row["reason"]) or "")[:100],
        })
    return candidates, histories, records


def _num(v, nd: int = 0):
    """Round a possibly-missing number for the prompt; None when absent."""
    return None if v is None or pd.isna(v) else (int(round(float(v))) if nd == 0 else round(float(v), nd))


_SCHEMA = ["symbol", "setup", "status", "verdict", "score", "RS", "sector", "rotation", "entry", "stop",
           "stop_distance_pct", "estimated_loss_at_stop_rupees", "account_risk_pct_at_stop", "planned_shares", "to_entry_pct", "rvol",
           "ext_atr(ATRs above 21d avg)", "days_to_results", "setup_trades",
           "setup_exp_R", "days_since_breakout", "close_vs_breakout_level_pct", "candle"]


def _row(r: dict) -> list:
    h = r["setup_history"]
    return [r["symbol"], r["setup"], r["status"], r["verdict"], r["score"], r["RS"], r["sector"], r["rotation"],
            r["entry"], r["stop"], r["stop_distance_pct"], r["estimated_loss_at_stop_rupees"],
            r["account_risk_pct_at_stop"], r["planned_shares"],
            r["to_entry_pct"], r["rvol"], r["ext_atr"], r["days_to_results"],
            h.get("trades"), h.get("expectancy_R"), r["days_since_breakout"], r["dist_from_zone_pct"], r["candle"]]


_RULES = (
    "HOUSE RULES: (1) a setup needs at least 100 past trades, positive expectancy, and a positive lower bound of its "
    "90% bootstrap interval before SwingDesk can label it TRADE; otherwise it is PAPER unless negative expectancy is "
    "strongly supported (NO TRADE); (2) stops tighter than 4% "
    "and RS below 80 did worse; (3) ext_atr above 3 means the stock is already stretched; (4) results within ~8 trading "
    "days is event risk; (5) a WAIT status means the buy price has not been reached; (6) regime RED means no new buys. "
)


_PB_RULES = (
    "THIS POOL HOLDS ONLY CONFIRMED BREAKOUT RETESTS: each stock broke out on volume, pulled back to the breakout zone, "
    "and closed a bullish reversal candle there. Entry is a buy-stop one tick above that candle's high and the stop sits "
    "just below its low, so the stop is structural, not an ATR guess. Judge them on: how long ago the breakout was "
    "(days_since_breakout; very fresh or 12+ is weaker in the data), whether the pullback was calm, how far the close is "
    "from the breakout level, whether the market regime is healthy (pullbacks worked in healthy markets and failed in "
    "weak ones), and the setup's own recent expectancy. Status READY here means the reversal candle is confirmed: place "
    "the buy-stop for the next session. "
)


def _parse_judge(text: str, records: list[dict]) -> dict | None:
    """Parse the Judge's JSON and clamp it to what the app's own rules allow. Returns None if unparseable."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        raw = json.loads(match.group(0))
    except ValueError:
        return None
    by_symbol = {r["symbol"]: r for r in records}
    order = {"NO TRADE": 0, "WATCH": 1, "PAPER": 2, "TRADE": 3}
    picks = []
    for p in raw.get("picks") or []:
        rec = by_symbol.get(str(p.get("symbol", "")).strip().upper())
        if not rec:
            continue  # the model named a symbol that is not in the candidate list
        want = str(p.get("verdict", "WATCH")).upper()
        want = want if want in order else "WATCH"
        ceiling = rec["verdict"]  # code, not the model, decides the maximum
        verdict = want if order[want] <= order[ceiling] else ceiling
        if rec["status"] == "WAIT" and verdict in ("TRADE", "PAPER"):
            verdict = "WATCH"  # not triggered yet: nothing to buy today
        picks.append({"symbol": rec["symbol"], "verdict": verdict, "why": str(p.get("why", ""))[:260],
                      "risk": str(p.get("risk", ""))[:200], "invalidation": str(p.get("invalidation", ""))[:200],
                      "capped": verdict != want})
    actionable = [p for p in picks if p["verdict"] in ("TRADE", "PAPER")]
    decision = "NO TRADE" if not actionable else ("TRADE" if any(p["verdict"] == "TRADE" for p in actionable) else "PAPER")
    return {"decision": decision, "picks": picks[:3], "next_step": str(raw.get("next_step", ""))[:300]}


def _multi_review(endpoint: str, model: str, api_key: str, day, regime,
                  candidates: pd.DataFrame, histories: dict, records: list[dict], kind: str = "breakout") -> dict:
    rules = _RULES + (_PB_RULES if kind == "pullback" else "")
    setup_history = {}
    for row in records:
        history = row["setup_history"]
        setup_history.setdefault(row["setup"], [history.get("trades"), history.get("win_pct"),
                                                  history.get("expectancy_R")])
    market = {"date": str(pd.Timestamp(day).date()),
              "regime": regime["state"] if regime is not None else "Unavailable",
              "regime_score": regime["score"] if regime is not None else None,
              "candidate_count": len(candidates), "setup_history_by_setup_[trades,win_pct,exp_R]": setup_history,
              "pool": "confirmed breakout retests" if kind == "pullback" else "breakouts", "row_schema": _SCHEMA, "all_candidates_ranked_best_first": [_row(r) for r in records]}
    base = json.dumps(market, ensure_ascii=False, default=str)
    bull = _agent_call(endpoint, model, api_key,
        "You are the Bull advocate in a swing-trading review. Make the strongest HONEST case for at most three "
        "candidates, citing only supplied facts. " + rules + "Never say success is certain, never invent catalysts "
        "or levels, never treat setup history as stock-specific odds.",
        "Pick at most three symbols, preferring verdict TRADE, then READY status. For each: (a) the two strongest "
        "supplied facts (use numbers: RS, rvol, stop_distance_pct, account_risk_pct_at_stop, sector rotation, setup expectancy), (b) the exact condition "
        "that invalidates it. If every candidate is PAPER or NO TRADE, say so first and argue only for the least-bad. "
        "Compact bullets, no table, maximum 150 words.\nDATA:\n" + base, max_tokens=500)
    bear = _agent_call(endpoint, model, api_key,
        "You are the Bear advocate. Attack each Bull pick with evidence, not mood. " + rules + "Use only supplied "
        "data; call unavailable evidence unknown.",
        "For EACH Bull pick run this checklist and report only failures with the number: setup edge (verdict / trades "
        "/ expectancy), stop distance (stop_distance_pct; % of entry price, NOT % of account), estimated loss "
        "(estimated_loss_at_stop_rupees; app-calculated using planned_shares), stretch (ext_atr), event risk (days_to_results), WAIT vs READY, "
        "regime/sector rotation, low rvol. Then name one better-supported alternative from the full list or say none, "
        "and state what would change your mind. Compact bullets, maximum 150 words.\n"
        "FULL CANDIDATE DATA:\n" + base + "\nBULL OPENING:\n" + bull, max_tokens=500)
    bull_reply = _agent_call(endpoint, model, api_key,
        "You are the Bull advocate making a final rebuttal. Be fair: concede valid criticisms, defend only what the "
        "supplied evidence supports, never promise a winning trade.",
        "For each pick say KEEP, DOWNGRADE or WITHDRAW with one reason that answers the Bear's strongest point. If "
        "none survives, say so. Short bullets, maximum 90 words.\nDEBATE:\n" +
        json.dumps({"bull_opening": bull, "bear_rebuttal": bear}, ensure_ascii=False), max_tokens=300)
    compact = [[r["symbol"], r["setup"], r["status"], r["verdict"], r["RS"], r["stop_distance_pct"],
                r["estimated_loss_at_stop_rupees"], r["account_risk_pct_at_stop"], r["planned_shares"], r["ext_atr"],
                r["days_to_results"]] for r in records]
    debate = {"date": market["date"], "regime": market["regime"],
              "candidates_[symbol,setup,status,verdict,RS,stop_distance_pct,loss_at_stop_rupees,account_risk_pct_at_stop,planned_shares,ext_atr,days_to_results]": compact,
              "bull_opening": bull, "bear_rebuttal": bear, "bull_final": bull_reply}
    judge_raw = _agent_call(endpoint, model, api_key,
        "You are the final conservative Judge. Capital preservation comes first; NO TRADE is a good outcome. "
        + rules + "Decide which Bull cases survived the Bear's checklist and the Bull's rebuttal; do not average or "
        "repeat them. Use only supplied symbols. Never state a probability of winning. You cannot raise a candidate "
        "above its supplied verdict. Reply with ONLY one JSON object, no prose, no code fence.",
        'JSON schema: {"decision": "TRADE|PAPER|NO TRADE", "picks": [{"symbol": "...", "verdict": '
        '"TRADE|PAPER|WATCH|NO TRADE", "why": "<=30 words, why its case survived or failed", "risk": "<=20 words, '
        'main risk", "invalidation": "<=20 words, exact price/condition that cancels the idea"}], "next_step": '
        '"<=30 words, one concrete beginner step"}. At most three picks, best first. Use WATCH for good setups '
        "that have not triggered or lack proof, NO TRADE when the evidence conflicts.\nDEBATE:\n" +
        json.dumps(debate, ensure_ascii=False, default=str), max_tokens=700)
    verdict = _parse_judge(judge_raw, records)
    stat_rows = []
    setup_names = candidates.drop_duplicates("screen_id").set_index("screen_id")["setup_name"].to_dict() if not candidates.empty else {}
    for sid, h in histories.items():
        if sid not in setup_names:
            continue
        n = int(h.get("trades") or 0)
        proven = n >= ideas.MIN_PROVEN_TRADES and (h.get("ci_lo") is not None) and h.get("ci_lo") > 0
        stat_rows.append({"setup": setup_names[sid], "sample trades": n,
                          "historical win rate %": h.get("win"), "expectancy R": h.get("exp"),
                          "expectancy 90% CI R": [h.get("ci_lo"), h.get("ci_hi")],
                          "profit factor": h.get("pf"),
                          "evidence": ("proven edge" if proven and (h.get("exp") or 0) > 0
                                        else "large sample, edge not confirmed" if n >= ideas.MIN_PROVEN_TRADES
                                       else "small sample — insufficient evidence")})
    qty_by_symbol = candidates.set_index("symbol")["qty"].to_dict() if not candidates.empty else {}
    plans = {r["symbol"]: {**{k: r[k] for k in ("status", "setup", "entry", "max_buy", "stop", "T1", "T2", "stop_distance_pct")},
                           "qty": int(qty_by_symbol.get(r["symbol"], 0))} for r in records}
    return {"bull_opening": bull, "bear_rebuttal": bear, "bull_final_rebuttal": bull_reply,
            "judge": judge_raw, "verdict": verdict, "plans": plans, "setup_stats": stat_rows,
            "data_date": str(pd.Timestamp(day).date()), "candidate_count": len(candidates),
            "reviewed_count": len(records), "debate_version": 3, "kind": kind}


def _render_verdict(result: dict) -> None:
    """Show the Judge's picks next to the app's own plan numbers (never numbers written by the model)."""
    verdict = result.get("verdict")
    if not verdict:
        st.markdown(result["judge"])
        st.caption("The Judge did not return structured output, so it is shown as written and no plan is attached.")
        return
    colour = {"TRADE": "green", "PAPER": "orange", "NO TRADE": "red"}[verdict["decision"]]
    st.markdown(f"#### :{colour}[{verdict['decision']}]")
    for p in verdict["picks"]:
        plan = result["plans"].get(p["symbol"], {})
        st.markdown(f"**{p['symbol']}** — {p['verdict']}" + (" *(capped by the app's evidence rules)*" if p["capped"] else ""))
        st.markdown(f"- Why: {p['why']}\n- Main risk: {p['risk']}\n- Cancel if: {p['invalidation']}")
        if plan and p["verdict"] != "NO TRADE":
            st.caption(f"App plan · {plan['status']} · {plan['setup']} · buy ₹{plan['entry']:,.2f} (not above ₹{plan['max_buy']:,.2f}) · "
                       f"stop ₹{plan['stop']:,.2f} ({plan['stop_distance_pct']}% below entry) · T1 ₹{plan['T1']:,.2f} · T2 ₹{plan['T2']:,.2f} · "
                       f"shares {plan['qty']:,} (already scaled for market and evidence)")
    if verdict["next_step"]:
        st.info(verdict["next_step"])
    if verdict["decision"] == "NO TRADE":
        st.success("No trade is a valid result: skipping setups without proven edge protects capital.")


def _plain(value) -> str | None:
    if value is None or pd.isna(value):
        return None
    return re.sub(r"<[^>]*>", "", str(value)).strip()


def _stock_context(symbol: str, day) -> dict:
    """Read extra end-of-day evidence for the selected candidate; never writes data."""
    df = data.q("""
        SELECT a.o, a.h, a.l, a.v, a.deliv_pct,
               i.ema21, i.sma50, i.sma200, i.atr14, i.rvol, i.vol_sma20,
               i.turnover_sma20, i.liquid, i.stage
        FROM prices_adj a JOIN indicators i USING (symbol, date)
        WHERE a.symbol = ? AND a.date = ?
    """, symbol, day)
    if df.empty:
        return {"ohlcv_and_indicators": "Not available for this symbol/date"}
    row = df.iloc[0]
    keys = ("open", "high", "low", "volume", "delivery_pct", "ema21", "sma50", "sma200",
            "atr14", "relative_volume", "volume_sma20", "turnover_sma20", "liquid", "stage")
    cols = ("o", "h", "l", "v", "deliv_pct", "ema21", "sma50", "sma200", "atr14", "rvol",
            "vol_sma20", "turnover_sma20", "liquid", "stage")
    return {k: _plain(row[c]) for k, c in zip(keys, cols)}


def render() -> None:
    """Render an optional AI explanation for existing Trade Ideas candidates."""
    st.title("AI Research")
    st.caption(
        "AI research over SwingDesk's own data and rules. It never places orders and cannot override the app's "
        "trade plans or hard rules; independently verify every claim. Not investment advice."
    )

    settings, settings_error = _load_settings()
    copilot_tab_, analyze_tab, agents_tab, config_tab = st.tabs(["AI Copilot", "Analyze ideas", "Bull / Bear / Judge", "Configuration"])
    with copilot_tab_:
        from views import copilot_tab
        copilot_tab.render(settings)
    with st.sidebar:
        pool = st.radio("AI Research candidate pool", ["Pullback · confirmed retest", "Breakout"], key="ai_pool",
                        help="Used by the Analyze ideas and Bull / Bear / Judge tabs. Pullback lists only stocks that broke "
                             "out, pulled back to the zone and printed a reversal candle. Breakout is the original list.")
    kind = "pullback" if pool.startswith("Pullback") else "breakout"
    with config_tab:
        st.subheader("LLM provider settings")
        st.caption("Settings are saved locally. On Windows, the API key is encrypted for your Windows user account.")
        if settings.get("from_secrets"):
            st.info("Using settings from Streamlit Secrets (AI_API_KEY / AI_ENDPOINT / AI_MODEL). They override anything saved here.")
        else:
            st.caption("On Streamlit Cloud, put AI_API_KEY (and optionally AI_ENDPOINT, AI_MODEL) in the app's Settings → Secrets "
                       "instead: the cloud disk is wiped on every restart.")
        endpoint = st.text_input("OpenAI-compatible API base URL", value=settings["endpoint"], key="ai_cfg_endpoint")
        model = st.text_input("Model", value=settings["model"], key="ai_cfg_model")
        api_key = st.text_input("API key", value=settings["api_key"], type="password", key="ai_cfg_api_key")
        if settings_error:
            st.warning(f"Could not load saved settings: {settings_error}. Enter the settings again and save.")
        if st.button("Save configuration", type="primary", key="ai_cfg_save"):
            try:
                _save_settings(endpoint, model, api_key)
                st.success("Configuration saved locally.")
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - present local storage errors without crashing the page
                st.error(f"Could not save configuration: {exc}")
        if st.button("Clear saved API key", key="ai_cfg_clear"):
            try:
                _save_settings(endpoint, model, "")
                st.session_state["ai_cfg_api_key"] = ""
                st.success("Saved API key cleared.")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not clear saved API key: {exc}")

    with analyze_tab:
        _render_analysis(settings, kind)

    with agents_tab:
        _render_multi_agent(settings, kind)


def _render_multi_agent(settings: dict, kind: str = "breakout") -> None:
    """Run three independent LLM roles over the current Trade Ideas shortlist."""
    st.subheader("Three-agent trade review")
    st.caption(
        "Bull and Bear review every current candidate, ordered by SwingDesk's existing Trade Ideas ranking; "
        "the Judge ranks the evidence. "
        "This is a research shortlist, not a promise of profit or a per-stock win probability."
    )
    st.markdown("**Debate flow:** Bull makes the strongest case → Bear challenges it → Bull replies → Judge decides which cases survive.")
    if not settings.get("api_key"):
        st.info("Add and save your Groq endpoint, model, and API key in the Configuration tab first.")
        return

    dates = data.screen_dates()
    if not dates:
        st.info("No screener results are available. Run the normal market data update first.")
        return
    day = dates[0]
    regime = data.regime_row(day)
    candidates, _ = (ideas._build_pullback if kind == "pullback" else ideas._build)(
        day, float(config.get("risk.capital")), float(config.get("risk.base_risk_pct")),
        float(regime["risk_mult"]) if regime is not None else 1.0,
    )
    if candidates.empty:
        st.info(f"No {'confirmed breakout retests' if kind == 'pullback' else 'candidates'} passed the Trade Ideas filters "
                f"for {pd.Timestamp(day):%d %b %Y}.")
        st.write("The Judge should return no trade when there is no qualifying evidence.")
        return

    st.write(
        f"**Market data date:** {pd.Timestamp(day):%d %b %Y} · "
        f"**Regime:** {regime['state'] if regime is not None else 'Unavailable'} · "
        f"**Candidates:** {len(candidates)}"
    )
    with st.expander("Current candidate evidence", expanded=False):
        cols = [c for c in ("symbol", "setup_name", "ready", "score", "sector", "rs", "close",
                            "entry", "stop", "t1", "t2", "risk_pct") if c in candidates.columns]
        view = candidates[cols].rename(columns={"risk_pct": "stop distance % of entry"})
        st.dataframe(view, hide_index=True, width="stretch")
    st.caption(
        f"The review sends all {len(candidates)} candidates in compact form, with setup history, to your "
        "configured provider only after you click Run. Setup win rate is not a per-stock prediction."
    )
    if st.button(f"Run three-agent review of all {len(candidates)} candidates", type="primary", key="ai_multi_run"):
        try:
            with st.spinner(f"Bull and Bear are reviewing all {len(candidates)} candidates; the Judge will compare their cases…"):
                full_candidates, histories, records = _candidate_evidence(day, regime, kind)
                result = _multi_review(settings["endpoint"], settings["model"], settings["api_key"],
                                       day, regime, full_candidates, histories, records, kind)
            st.session_state["ai_multi_review_result"] = result
            st.session_state["ai_multi_review_key"] = f"{pd.Timestamp(day).date()}|{kind}"
        except requests.HTTPError as exc:
            response = exc.response
            detail = ""
            if response is not None:
                try:
                    detail = response.json().get("error", {}).get("message", "")
                except (ValueError, AttributeError):
                    detail = response.text[:500]
            st.error(f"Provider returned HTTP {response.status_code if response is not None else '?'}: {detail or exc}")
        except requests.RequestException as exc:
            st.error(f"Could not contact the model provider: {exc}")
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            st.error(f"Could not complete the review: {exc}")

    result = st.session_state.get("ai_multi_review_result")
    if (result and result.get("debate_version") == 3
            and result.get("reviewed_count") == result.get("candidate_count")
            and st.session_state.get("ai_multi_review_key") == f"{pd.Timestamp(day).date()}|{kind}"):
        st.markdown(f"### Bull vs Bear debate · {result['data_date']}")
        st.caption(f"Reviewed all {result['reviewed_count']} candidates, ordered by SwingDesk's existing ranking.")
        left, right = st.columns(2)
        with left:
            with st.expander("Bull opening case", expanded=True):
                st.markdown(result["bull_opening"])
        with right:
            with st.expander("Bear rebuttal", expanded=True):
                st.markdown(result["bear_rebuttal"])
        with st.expander("Bull's final rebuttal", expanded=True):
            st.markdown(result["bull_final_rebuttal"])
        st.markdown("### Judge's conclusion")
        _render_verdict(result)
        st.warning(
            "Use this as a review aid only. Historical win rate and expectancy describe the setup's "
            "past sample; they do not establish the probability that a particular stock will win."
        )
        if result["setup_stats"]:
            st.markdown("#### Historical setup evidence")
            st.dataframe(pd.DataFrame(result["setup_stats"]), hide_index=True, width="stretch")
            st.caption("Setup-level backtest history; it is not stock-specific or a guaranteed win rate.")


def _render_analysis(settings: dict, kind: str = "breakout") -> None:

    dates = data.screen_dates()
    if not dates:
        st.info("No screener results are available. Run the normal market data update first.")
        return

    day = dates[0]
    regime = data.regime_row(day)
    market_factor = float(regime["risk_mult"]) if regime is not None else 1.0
    capital = float(config.get("risk.capital"))
    risk_pct = float(config.get("risk.base_risk_pct"))
    candidates, _skipped = (ideas._build_pullback if kind == "pullback" else ideas._build)(day, capital, risk_pct, market_factor)
    if candidates.empty:
        st.info(f"No Trade Ideas passed SwingDesk's existing filters for {pd.Timestamp(day):%d %b %Y}.")
        return

    st.write(
        f"**Market data date:** {pd.Timestamp(day):%d %b %Y}  ·  "
        f"**Market regime:** {regime['state'] if regime is not None else 'Unavailable'}  ·  "
        f"**Candidates:** {len(candidates)}"
    )
    summary_cols = [
        "symbol", "setup_name", "ready", "score", "sector", "rs", "close",
        "entry", "stop", "t1", "t2", "risk_pct",
    ]
    st.dataframe(candidates[summary_cols], hide_index=True, width="stretch")
    selected_symbol = st.selectbox("Choose a candidate to review", candidates["symbol"].tolist())
    selected = candidates[candidates["symbol"] == selected_symbol].iloc[0]
    risk_per_share = float(selected["entry"] - selected["stop"])
    risk_amount = risk_per_share * int(selected["qty"])
    rr_t1 = (float(selected["t1"]) - float(selected["entry"])) / risk_per_share if risk_per_share > 0 else None
    rr_t2 = (float(selected["t2"]) - float(selected["entry"])) / risk_per_share if risk_per_share > 0 else None
    st.markdown("#### SwingDesk plan values (calculated by the app)")
    st.write(
        f"Entry ₹{selected['entry']:,.2f} · Stop ₹{selected['stop']:,.2f} · "
        f"Risk/share ₹{risk_per_share:,.2f} ({selected['risk_pct']:.2f}%) · "
        f"Quantity {int(selected['qty'])} · Planned stop risk ₹{risk_amount:,.2f} · "
        f"T1 {rr_t1:.1f}R / T2 {rr_t2:.1f}R" if rr_t1 is not None and rr_t2 is not None else
        f"Entry ₹{selected['entry']:,.2f} · Stop ₹{selected['stop']:,.2f} · Quantity {int(selected['qty'])}"
    )
    st.caption("These are calculations from the displayed plan, not a prediction. Actual fills, slippage, and gaps can change losses.")

    st.caption("Provider and API key come from the Configuration tab. Candidate data is sent only when you analyze it.")
    endpoint = settings["endpoint"]
    model = settings["model"]
    api_key = settings["api_key"]

    if st.button("Analyze selected idea", type="primary", disabled=not api_key or not model.strip()):
        payload = {
            "data_date": str(pd.Timestamp(day).date()),
            "market_regime": regime["state"] if regime is not None else None,
            "regime_score": regime["score"] if regime is not None else None,
            "symbol": selected["symbol"],
            "company_name": selected["name"],
            "sector": selected["sector"],
            "sector_rotation": selected["quadrant"],
            "setup_id": selected["screen_id"],
            "setup_name": selected["setup_name"],
            "screen_score": selected["score"],
            "ready_or_wait": "READY" if selected["ready"] else "WAIT",
            "rule_based_reason": selected["reason"],
            "trend_context": selected["trend"],
            "relative_strength_rating": selected["rs"],
            "close": selected["close"],
            "suggested_entry": selected["entry"],
            "stop": selected["stop"],
            "target_1": selected["t1"],
            "target_2": selected["t2"],
            "risk_percent_of_entry": selected["risk_pct"],
            "calculated_quantity": selected["qty"],
            "upcoming_results_date": selected["next_results"],
            "daily_chart_context": _stock_context(selected_symbol, day),
            "support_resistance_levels": "Not provided by this screen; do not infer exact levels",
            "intraday_timeframes": "Not available; source data is end-of-day",
            "company_fundamentals_and_live_news": "Not provided; no web search is connected",
            "risk_per_share": risk_per_share,
            "planned_stop_risk_for_quantity": risk_amount,
            "reward_risk_t1": rr_t1,
            "reward_risk_t2": rr_t2,
        }
        try:
            with st.spinner("Requesting an evidence-based explanation…"):
                analysis = _ask_model(endpoint, model, api_key, payload)
            st.markdown("### AI review")
            st.markdown(analysis.replace("\\<br>", "\n").replace("<br>", "\n"))
            st.warning("This is an AI-generated explanation, not a verified recommendation. Check the source data and chart yourself.")
        except requests.HTTPError as exc:
            response = exc.response
            detail = ""
            if response is not None:
                try:
                    detail = response.json().get("error", {}).get("message", "")
                except (ValueError, AttributeError):
                    detail = response.text[:500]
            st.error(f"Provider returned HTTP {response.status_code if response is not None else '?'}: "
                     f"{detail or exc}")
        except requests.RequestException as exc:
            st.error(f"Could not contact the model provider: {exc}")
        except (KeyError, IndexError, ValueError) as exc:
            st.error(f"The provider returned an unexpected response: {exc}")

