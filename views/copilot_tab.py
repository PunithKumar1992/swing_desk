"""AI Copilot tab of the AI Research page: a tool-using chat over SwingDesk's own engines.

The model can read the app (regime, Trade Ideas with the release gate, stock analysis, sectors, Scan Board, setup edge,
sizing, portfolio heat, paper record, earnings). It can only STAGE two actions (watchlist, paper trade); each needs a
click here. Every trade verdict is re-checked by swingdesk.copilot.guards, and plan numbers come from the app.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from swingdesk.copilot import agent, tools

TURNS, CTX = "copilot_turns", "copilot_ctx"
SUGGESTIONS = ["Which stocks are good for a swing trade today?", "How healthy is the market right now?",
               "How is my paper-trading record?", "Which sectors are leading?"]
COLOUR = {"TRADE": "green", "PAPER": "orange", "WATCH": "blue", "NO TRADE": "red"}


def _ctx() -> tools.Context:
    ctx = st.session_state.get(CTX)
    if ctx is None:
        ctx = st.session_state[CTX] = tools.Context()
    return ctx


def _reset() -> None:
    st.session_state[TURNS] = []
    st.session_state[CTX] = tools.Context()


def _rupees(v) -> str:
    return "–" if v is None or pd.isna(v) else f"₹{float(v):,.2f}"


def _render_verdict(v: dict) -> None:
    st.markdown(f"#### :{COLOUR[v['decision']]}[{v['decision']}]" + (f" · market {v['market_state']}" if v.get("market_state") else ""))
    if v.get("summary"):
        st.markdown(v["summary"])
    for p in v["picks"]:
        capped = f" *(asked {p['requested']}, capped by the app's rules)*" if p["capped"] else ""
        st.markdown(f"**{p['symbol']}** — :{COLOUR[p['verdict']]}[{p['verdict']}]{capped}"
                    + (f" · {p['setup']} · {p['status']}" if p.get("setup") else ""))
        plan = p.get("plan")
        if plan and p["verdict"] in ("TRADE", "PAPER", "WATCH"):
            rr = lambda x: f" ({x:.1f}R)" if x is not None else ""
            st.caption(f"App plan · buy {_rupees(plan['entry'])} (not above {_rupees(plan['max_buy'])}) · stop {_rupees(plan['stop'])}"
                       f" ({plan['risk_pct']}%) · T1 {_rupees(plan['t1'])}{rr(plan['rr_t1'])} · T2 {_rupees(plan['t2'])}{rr(plan['rr_t2'])}"
                       f" · {plan['qty']:,} shares · money at risk {_rupees(plan['risk_amount'])}")
        lines = []
        if p["why"]:
            lines.append(f"- **Why:** {p['why']}")
        if p["risks"]:
            lines.append(f"- **Risks:** {p['risks']}")
        if p["invalidation"]:
            lines.append(f"- **Cancel if:** {p['invalidation']}")
        lines.append(f"- **Evidence:** {', '.join(p['evidence']) or 'none cited'}")
        st.markdown("\n".join(lines))
        if p["rule_notes"]:
            st.caption("Rules: " + " · ".join(p["rule_notes"]))
    if v.get("next_step"):
        st.info(v["next_step"])
    if v["decision"] == "NO TRADE":
        st.success("No trade is a valid result: skipping setups without proven edge protects capital.")


def _render_trace(turn: dict) -> None:
    trace = turn.get("trace") or []
    u = turn.get("usage") or {}
    label = f"Tools used ({len(trace)})" + (f" · stopped early: {turn['stopped']}" if turn.get("stopped") else "")
    with st.expander(label, expanded=False):
        if trace:
            st.dataframe(pd.DataFrame([{"round": t["round"], "tool": t["tool"], "ok": "✓" if t["ok"] else "✗",
                                        "arguments": ", ".join(f"{k}={v}" for k, v in t["args"].items() if k != "picks") or "–",
                                        "result": t["summary"], "ms": t["ms"]} for t in trace]),
                         hide_index=True, width="stretch")
        else:
            st.caption("No tools were called for this answer.")
        if u:
            st.caption(f"{u.get('model_calls', 0)} model calls · {u.get('prompt_tokens', 0):,} prompt tokens "
                       f"({u.get('cached_tokens', 0):,} served from the provider's cache) · {u.get('completion_tokens', 0):,} output tokens"
                       + (f" · waited {u['rate_limit_wait_s']:g}s for the provider's rate limit" if u.get("rate_limit_wait_s") else ""))


def _render_pending(ctx: tools.Context) -> None:
    if not ctx.pending:
        return
    st.markdown("##### Waiting for your confirmation")
    for a in list(ctx.pending):
        with st.container(border=True):
            if a["type"] == "watchlist":
                lv = a.get("levels")
                st.markdown(f"**Add {a['symbol']} to the watchlist**" + (f" with the app's levels: buy {_rupees(lv['entry'])}, "
                                                                          f"stop {_rupees(lv['stop'])}, T2 {_rupees(lv['t2'])}" if lv else ""))
            else:
                c = a["plan"]
                st.markdown(f"**Save {a['symbol']} as a paper trade** (no real money) · {c['setup']} · buy {_rupees(c['entry'])} · "
                            f"stop {_rupees(c['stop'])} · T1 {_rupees(c['t1'])} · T2 {_rupees(c['t2'])}")
                if a.get("warning"):
                    st.caption(a["warning"])
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button("Confirm", key=f"cp_ok_{a['id']}", type="primary"):
                try:
                    ok, msg = tools.apply_action(a, ctx)
                except Exception as exc:  # noqa: BLE001 - show the failure, keep the chat alive
                    ok, msg = False, f"Could not save: {exc}"
                ctx.pending.remove(a)
                (st.toast if ok else st.warning)(msg)
                st.rerun()
            if b2.button("Discard", key=f"cp_no_{a['id']}"):
                ctx.pending.remove(a)
                st.rerun()


def render(settings: dict) -> None:
    st.subheader("AI Copilot")
    st.caption("Ask about the market, today's Trade Ideas, a stock, your portfolio or paper record. The Copilot calls the app's "
               "own engines, and the app's hard rules (market gate, release gate, proven edge, portfolio heat) decide the most "
               "any pick can be. It never places orders. Research only, not investment advice; profits are never guaranteed.")
    turns = st.session_state.setdefault(TURNS, [])
    ctx = _ctx()
    s = agent.Settings(endpoint=settings.get("endpoint", ""), model=settings.get("model", ""), api_key=settings.get("api_key", ""))
    no_key = None
    try:
        agent.check_settings(s)
    except agent.CopilotError as exc:
        no_key = str(exc)
        st.warning(no_key, icon=":material/key_off:")

    top = st.columns([4, 1])
    top[0].caption(f"Model: `{s.model or '–'}` · up to {agent.MAX_ROUNDS} rounds and {agent.MAX_TOOL_CALLS} tool calls per question")
    if top[1].button("New conversation", key="cp_reset", width="stretch"):
        _reset()
        st.rerun()

    for t in turns:
        with st.chat_message("user"):
            st.markdown(t["q"])
        with st.chat_message("assistant"):
            if t.get("error"):
                st.error(t["error"])
            else:
                if t.get("answer") and not (t.get("verdict") and t["answer"] == t["verdict"].get("summary")):
                    st.markdown(t["answer"])
                if t.get("verdict"):
                    _render_verdict(t["verdict"])
                _render_trace(t)
    _render_pending(ctx)

    picked = None
    if not turns:
        cols = st.columns(len(SUGGESTIONS))
        for c, text in zip(cols, SUGGESTIONS):
            if c.button(text, key=f"cp_sug_{text[:12]}", disabled=bool(no_key), width="stretch"):
                picked = text
    typed = st.chat_input("Ask the Copilot…" if not no_key else "Add an API key to use the Copilot", disabled=bool(no_key),
                          key="cp_input")
    question = (typed or picked or "").strip()
    if not question:
        return
    history = []
    for t in turns[-agent.HISTORY_TURNS // 2:]:
        if t.get("error"):
            continue
        history += [{"role": "user", "content": t["q"]},
                    {"role": "assistant", "content": agent.history_text(t.get("verdict"), t.get("answer", ""))}]
    turn = {"q": question[:2000]}
    with st.spinner("The Copilot is checking the app's data… (on a free API tier it may pause for the rate limit)"):
        try:
            res = agent.ask(s, history, turn["q"], ctx)
            turn.update(answer=res.answer, verdict=res.verdict, trace=res.trace, usage=res.usage, stopped=res.stopped)
        except agent.CopilotError as exc:
            turn["error"] = str(exc)
        except Exception as exc:  # noqa: BLE001 - never crash the page on an unexpected failure
            turn["error"] = f"Unexpected error: {type(exc).__name__}: {exc}"
    turns.append(turn)
    st.rerun()
