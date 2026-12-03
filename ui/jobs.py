"""Status banner for background jobs (swingdesk.core.bgjobs). It reads the job's status file, so it survives a page
refresh; it polls every few seconds and reloads the page once when the job finishes."""
from __future__ import annotations

import time
from datetime import datetime

import streamlit as st

from swingdesk.core import bgjobs
from . import components as ui
from .theme import C

STATE = {"running": ("RUNNING", C["yellow"]), "starting": ("STARTING", C["yellow"]), "done": ("DONE", C["green"]),
         "failed": ("FAILED", C["red"]), "stopped": ("STOPPED", C["orange"])}


def _fmt(secs: float) -> str:
    m, s = divmod(int(secs), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


def banner(name: str, show_log: bool = False, done_hint: str = "", on_done=None) -> dict | None:
    """Render the job's state. Returns the status dict (or None if the job never ran)."""

    @st.fragment(run_every=4)
    def _poll():
        s = bgjobs.status(name)
        key = f"_job_seen_{name}"
        prev = st.session_state.get(key)
        if s is None:
            return
        st.session_state[key] = s["state"]
        if prev in ("running", "starting") and s["state"] not in ("running", "starting"):
            if on_done:
                on_done()
            st.cache_data.clear()  # fresh results are on disk: drop cached queries and redraw the whole page once
            st.rerun(scope="app")
        lab, col = STATE.get(s["state"], (s["state"].upper(), C["grey"]))
        when = datetime.fromtimestamp(s["started"]).strftime("%d %b %H:%M")
        if s["state"] in ("running", "starting"):
            msg = f"started {when} · running for {_fmt(s['seconds'])}"
        elif s["state"] == "stopped":
            msg = f"started {when} · stopped after {_fmt(s['seconds'])} without finishing (app or PC restarted?)"
        else:
            ago = _fmt(time.time() - (s.get("ended") or time.time()))
            msg = f"started {when} · took {_fmt(s['seconds'])} · finished {ago} ago" + (f" · exit code {s.get('rc')}" if s["state"] == "failed" else "")
        ui.html_block(f"<div class='sd-info' style='display:flex;gap:10px;align-items:center;flex-wrap:wrap'>{ui.tag(lab, col)}"
                      f"<b>{ui.esc(s.get('label') or name)}</b><span class='mut'>{ui.esc(msg)}</span></div>")
        if s.get("last_line") and s["state"] in ("running", "starting", "failed", "stopped"):
            st.caption(s["last_line"][:220])
        if s["state"] == "done" and done_hint:
            st.caption(done_hint)
        if show_log and s.get("log"):
            from pathlib import Path
            p = Path(s["log"])
            if p.exists():
                st.code("\n".join(p.read_text(encoding="utf-8", errors="ignore").splitlines()[-18:]) or "…", language=None)

    _poll()
    return bgjobs.status(name)
