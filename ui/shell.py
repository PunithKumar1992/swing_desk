"""Global shell on every page: logo + date, key-number band, command line, hotkeys, bottom ticker."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from swingdesk.core import db

from . import components as ui
from . import data

PAGE_KEYS = {"1": "pulse", "2": "sectors", "3": "radar", "4": "screens", "5": "stock", "6": "plan", "7": "lab", "8": "data"}
CODES = {"PULSE": "pulse", "PULS": "pulse", "SECT": "sectors", "SECTORS": "sectors", "RDAR": "radar", "RADAR": "radar",
         "SCRN": "screens", "SCREENS": "screens", "STCK": "stock", "STOCK": "stock", "PLAN": "plan", "LABX": "lab",
         "LAB": "lab", "DATA": "data", "FOCUS": "focus", "/FOCUS": "focus", "ENTRY": "entry", "/ENTRY": "entry", "GATE": "pulse",
         "/GATE": "pulse", "GYM": "gym", "/GYM": "gym", "BRIEF": "briefing", "BRIEFING": "briefing", "IDEAS": "ideas",
         "SCANBOARD": "scanboard", "BOARD": "scanboard"}

KEYS_HELP = [("1 – 8", "Pulse, Sectors, Radar, Screens, Stock, Plan, Lab, Data"), ("9 / 0", "Trade Ideas / Entry Tickets"), ("/ or `", "Focus the command line"),
             ("← / →", "Stock page: previous / next stock in the scan"), ("[ / ]", "Screens: previous / next scan"),
             ("W", "Add / remove the open stock from the watchlist"), ("N", "Jump into the personal note box"),
             ("T", "Open the trade planner for the open stock"), ("E", "Export the current table (CSV)"),
             ("?", "Show this key list"), ("Esc", "Leave a box")]
CMD_HELP = [("VERTEX", "Open a stock (partial text lists matches)"), ("SCAN VCP · SCAN IPO · SCAN EP · SCAN INSIDE", "Open a scan on Screens"),
            ("SEC DEFENCE", "Sector drill-down"), ("CMP VERTEX NIFTY500", "Compare chart, normalised to 100"),
            ("FIND text", "Search personal notes"), ("FOCUS · ENTRY · GATE · GYM · BRIEF", "V2 pages"), ("PULS SECT RDAR SCRN STCK PLAN LABX DATA", "Function codes"),
            ("HELP", "Key list")]


def go(page: str, **state) -> None:
    """Queue a page switch (handled in app.py right after navigation is built)."""
    st.session_state["_goto"] = page
    for k, v in state.items():
        st.session_state[k] = v


def _match_screen(word: str) -> str | None:
    from swingdesk.engines.screeners import SCREENS

    w = word.upper().replace(" ", "")
    alias = {"BREAKOUT": "S7", "BRK": "S7", "PP": "S6", "POCKET": "S6", "IPOBASE": "S11", "IPO": "S11", "EP": "S13",
             "20EMA": "S12", "EMA": "S12", "RETEST": "S14", "PULLBACK": "S14", "PB": "S14", "SHORT": "S9", "SHORTS": "S9", "STAGE2": "S4", "MR": "S10", "EXT": "S8"}
    if w in alias:
        return alias[w]
    for s in SCREENS:
        if w in (s.id, s.tab.replace(" ", ""), s.name.upper().replace(" ", "")):
            return s.id
    for s in SCREENS:
        if w in s.name.upper().replace(" ", "") or w in s.tab.replace(" ", ""):
            return s.id
    return None


def run_command() -> None:
    raw = (st.session_state.get("cmd") or "").strip()
    st.session_state["cmd"] = ""
    if not raw:
        return
    up = raw.upper()
    parts = up.split()
    st.session_state.pop("_cmd_msg", None)
    if up in ("HELP", "?"):
        st.session_state["_show_help"] = True
    elif up in CODES:
        go(CODES[up])
    elif up in PAGE_KEYS:
        go(PAGE_KEYS[up])
    elif parts[0] == "SCAN" and len(parts) > 1:
        sid = _match_screen(" ".join(parts[1:]))
        if sid:
            go("screens", scr_tab=sid)
        else:
            st.session_state["_cmd_msg"] = f"unknown scan: {' '.join(parts[1:])}"
    elif parts[0] in ("SEC", "SECTOR") and len(parts) > 1:
        want = " ".join(parts[1:])
        try:
            secs = data.q("SELECT DISTINCT sector FROM sector_daily")["sector"].tolist()
        except db.DatabaseBusy:
            secs = []
        hit = next((s for s in secs if s.upper() == want), None) or next((s for s in secs if want in s.upper()), None)
        if hit:
            go("sectors", sec_selected=hit)
        else:
            st.session_state["_cmd_msg"] = f"no sector matches {want}"
    elif parts[0] == "CMP" and len(parts) >= 2:
        go("stock", compare=parts[1:])
    elif parts[0] == "FIND" and len(parts) > 1:
        st.session_state["_find"] = raw[5:].strip()
    else:
        try:
            syms = data.symbols()
        except db.DatabaseBusy:
            return
        exact = syms[syms["symbol"] == up]
        if not exact.empty:
            go("stock", stock_symbol=up, stock_list=None)
            return
        m = syms[syms["symbol"].str.contains(up, regex=False) | syms["name"].fillna("").str.upper().str.contains(up, regex=False)]
        if len(m) == 1:
            go("stock", stock_symbol=m["symbol"].iloc[0], stock_list=None)
        elif len(m) > 1:
            st.session_state["_matches"] = m["symbol"].head(30).tolist()
        else:
            st.session_state["_cmd_msg"] = f"no symbol or command matches '{raw}'"


@st.dialog("SWINGDESK KEYS")
def help_dialog() -> None:
    ui.section("Hotkeys (ignored while typing in a box)")
    ui.table(pd.DataFrame(KEYS_HELP, columns=["key", "action"]))
    ui.section("Command line")
    ui.table(pd.DataFrame(CMD_HELP, columns=["command", "result"]))


@st.dialog("MATCHES")
def matches_dialog(items: list[str]) -> None:
    cols = st.columns(4)
    for i, s in enumerate(items):
        if cols[i % 4].button(s, key=f"m_{s}", width="stretch"):
            st.session_state.pop("_matches", None)
            go("stock", stock_symbol=s, stock_list=None)
            st.rerun()


@st.dialog("NOTE SEARCH", width="large")
def find_dialog(text: str) -> None:
    res = data.uq("SELECT symbol, text, updated_at FROM notes WHERE text LIKE ? ORDER BY updated_at DESC", f"%{text}%")
    if res.empty:
        ui.empty(f"no notes contain '{text}'")
        return
    for r in res.itertuples():
        c1, c2 = st.columns([1, 5])
        if c1.button(r.symbol, key=f"f_{r.symbol}"):
            st.session_state.pop("_find", None)
            go("stock", stock_symbol=r.symbol, stock_list=None)
            st.rerun()
        c2.markdown(f"<span class='mut'>{ui.esc(r.updated_at)}</span> {ui.esc(r.text[:300])}", unsafe_allow_html=True)


QUOTES = (("NIFTY 50", "Nifty 50"), ("NIFTY 500", "Nifty 500"), ("NIFTY BANK", "Bank Nifty"),
          ("NIFTY MIDCAP 100", "Midcap 100"), ("INDIA VIX", "India VIX"))


def _is_demo() -> bool:
    try:
        dm = data.q("SELECT value FROM meta WHERE key = 'demo'")
        return not dm.empty and dm["value"].iloc[0] == "1"
    except Exception:  # noqa: BLE001
        return False


BEGINNER_PAGES = [("Start here", ["ideas", "copilot"]), ("Market", ["pulse"]), ("Research", ["analysis"]),
                  ("Trade", ["plan"]), ("Review", ["lab", "gym", "data"])]


def simple_mode() -> bool:
    """Beginner mode: on by default; saved in the user store so it survives restarts."""
    if "simple_mode" not in st.session_state:
        try:
            st.session_state["simple_mode"] = (db.user_setting("simple_mode", "1") == "1")
        except Exception:  # noqa: BLE001
            st.session_state["simple_mode"] = True
    return bool(st.session_state["simple_mode"])


def _save_simple() -> None:
    db.set_user_setting("simple_mode", "1" if st.session_state.get("simple_mode") else "0")


def simple_menu(pages: dict, box) -> None:
    """The short beginner menu (st.navigation is hidden in beginner mode, but every page stays reachable by link)."""
    with box:
        for head, keys in BEGINNER_PAGES:
            ui.html_block(f"<div class='mut' style='font:600 11px var(--sans);letter-spacing:.08em;margin:10px 0 2px 4px'>"
                          f"{head.upper()}</div>")
            for k in keys:
                st.page_link(pages[k])


def mode_and_glossary() -> None:
    from .glossary import TERMS
    with st.sidebar:
        st.toggle("Beginner mode", key="simple_mode", on_change=_save_simple,
                  help="Shows a shorter set of pages for beginners. Turn off to see every page.")
        with st.popover("Words explained", icon=":material/menu_book:", width="stretch"):
            for term, text in TERMS.items():
                st.markdown(f"**{term}** — {text}")


def sidebar() -> None:
    """Brand, data status and shortcut hints in the sidebar (navigation is added by st.navigation)."""
    busy = is_busy()
    d = rg = None
    if not busy:
        try:
            d = data.latest_date()
            rg = data.regime_row()
        except db.DatabaseBusy:
            busy = True
    assets = Path(__file__).parent / "assets"
    st.logo(str(assets / "logo.svg"), size="large", icon_image=str(assets / "icon.svg"))
    with st.sidebar:
        if busy:
            ui.html_block("<div class='sd-warn'>Update running — data will refresh when it finishes.</div>")
        else:
            date_s = d.strftime("%d %b %Y") if d is not None else "No data yet"
            demo = " <span class='sd-tag' style='color:#F97316;background:#F973161F'>DEMO</span>" if _is_demo() else ""
            reg = ""
            if rg is not None:
                reg = (f"<div style='margin-top:8px;display:flex;align-items:center;justify-content:space-between'>"
                       f"{ui.state_pill(rg['state'])}<span class='num' style='color:var(--muted);font-size:12px'>"
                       f"score <b style='color:var(--text)'>{rg['score']:.0f}</b> · risk {rg['risk_mult']:g}x</span></div>")
            ui.html_block(f"<div class='sd-side-card'><div class='k'>Market data as of</div><div class='v'>{date_s}{demo}</div>{reg}</div>")
    mode_and_glossary()


def _sidebar_footer() -> None:
    with st.sidebar:
        keys = "".join(f"<div style='display:flex;justify-content:space-between;padding:2px 0'><span>{t}</span><span>{k}</span></div>"
                       for k, t in (("<span class='sd-kbd'>1</span>–<span class='sd-kbd'>9</span>", "Switch page"),
                                    ("<span class='sd-kbd'>/</span>", "Search / command"),
                                    ("<span class='sd-kbd'>←</span><span class='sd-kbd'>→</span>", "Prev / next stock"),
                                    ("<span class='sd-kbd'>W</span>", "Watchlist"), ("<span class='sd-kbd'>T</span>", "Trade planner"),
                                    ("<span class='sd-kbd'>?</span>", "All shortcuts")))
        ui.html_block(f"<div class='sd-side-card' style='margin-top:14px;font-size:12.5px;color:var(--muted)'>"
                      f"<div class='k' style='margin-bottom:4px;font-weight:600'>Keyboard</div>{keys}</div>")
        if st.button("Shortcuts & commands", key="keys_btn", icon=":material/keyboard:", width="stretch"):
            st.session_state["_show_help"] = True
        if st.button("Refresh data", key="refresh_btn", icon=":material/refresh:", width="stretch",
                     help="Reload everything from the database (after an update finishes)"):
            st.cache_data.clear()
            st.rerun()
        ui.html_block("<div style='color:var(--faint);font-size:11px;margin-top:10px;padding:0 4px'>Research tool, not investment advice. "
                      "End-of-day data from NSE public files.</div>")


def is_busy() -> bool:
    """Quick probe: True while backfill / update holds the database write lock."""
    try:
        db.connect(read_only=True, retries=1).close()
        return False
    except db.DatabaseBusy:
        return True


def _progress() -> tuple[str, float | None]:
    """Last progress line from the running backfill / task log."""
    import re

    from swingdesk.core import config as _cfg
    for name in ("backfill.log", "last_task.log", "update_log.txt"):
        p = _cfg.ROOT / "data" / "exports" / name
        try:
            if not p.exists() or time.time() - p.stat().st_mtime > 600:
                continue
            tail = p.read_bytes()[-4000:].decode("utf-8", "ignore").replace(chr(13), chr(10)).splitlines()
        except OSError:
            continue
        lines = [ln.strip() for ln in tail if ln.strip() and "yfinance" not in ln and "Failed download" not in ln
                 and not ln.strip().startswith("[")]
        if not lines:
            continue
        last = lines[-1]
        m = re.search(r"(\d+)/(\d+)", last)
        frac = int(m.group(1)) / max(int(m.group(2)), 1) if m and "%|" in last else None
        return last[:160], frac
    return "", None


STEPS = [("bhavcopy", "Daily price files"), ("indices", "Index history"), ("fno", "F&O open interest"),
         ("adjustments", "Split & bonus adjustment"), ("universe", "Sectors & cap buckets"), ("indicators", "Indicators"),
         ("extension", "Stretch calibration"), ("rs", "RS ratings"), ("stage", "Trend stages"), ("breadth", "Market breadth"),
         ("interest", "Interest radar"), ("sectors", "Sector rotation"), ("regime", "Market regime"), ("screeners", "Screeners S1–S20")]


# daily update (last_task.log): the pipeline's steps grouped into the stages a user cares about
DAILY_GROUPS = [
    ("Download NSE files", ["bhavcopy", "fno_oi", "participant_oi", "deals", "fii_dii", "indices", "earnings", "global_cues", "events",
                            "special_sessions"]),
    ("Adjustments & indicators", ["adjustments", "indicators", "extension", "rs", "stage"]),
    ("Breadth, sectors & regime", ["breadth", "interest", "sectors", "regime"]),
    ("Quality & screeners", ["v2 market_gate", "v2 swing_profile", "v2 stock_quality", "screeners"]),
    ("Setups, focus list & tickets", ["v2 focus_list", "v2 setups", "v2 setup_sequence", "v2 verify_orders", "v2 streak", "v2 edge_stats", "v2 factor_scores",
                                      "v2 unified_score", "v2 validation", "v2 entry_cards", "v2 ladder_actions", "v2 analogs", "v2 market_gate_refresh",
                                      "v2 digest", "v2 weekly_review", "v2 telegram", "watchlist_tiers"]),
    ("Fundamentals", ["fundamentals"]),
    ("Scan Board & report", ["scan board", "report"]),
]
_STEP_RE = None


def _active_log() -> tuple[str, str]:
    """(kind, text) of the log being written right now: 'backfill' or 'daily'; ('', '') when neither is recent."""
    from swingdesk.core import config as _cfg
    best = None
    for name, kind in (("backfill.log", "backfill"), ("last_task.log", "daily")):
        p = _cfg.ROOT / "data" / "exports" / name
        try:
            if p.exists() and time.time() - p.stat().st_mtime < 3600 and (best is None or p.stat().st_mtime > best[0]):
                best = (p.stat().st_mtime, kind, p)
        except OSError:
            continue
    if best is None:
        return "", ""
    try:
        return best[1], best[2].read_bytes()[-200000:].decode("utf-8", "ignore")
    except OSError:
        return "", ""


def _log_steps(text: str) -> list[dict]:
    """Every finished step in a pipeline log: time, name, OK/FAIL, rows, seconds."""
    import re
    global _STEP_RE
    if _STEP_RE is None:
        _STEP_RE = re.compile(r"^(\d\d:\d\d:\d\d)\s+\w+\s+swingdesk: \[(OK|FAIL)\] (.+?) rows=(\d+) ([\d.]+)s(.*)$")
    out = []
    for ln in text.replace(chr(13), chr(10)).splitlines():
        m = _STEP_RE.match(ln.strip())
        if m:
            out.append({"time": m.group(1), "step": m.group(3), "ok": m.group(2) == "OK", "rows": int(m.group(4)),
                        "secs": float(m.group(5)), "err": m.group(6).strip()})
        elif "swingdesk.pipeline: scan board:" in ln:
            out.append({"time": ln[:8], "step": "scan board", "ok": True, "rows": 0, "secs": 0.0, "err": ""})
        elif "report written" in ln:
            out.append({"time": ln[:8], "step": "report", "ok": True, "rows": 0, "secs": 0.0, "err": ""})
    return out


def _daily_progress(text: str) -> None:
    """Grouped checklist + table of completed steps for the nightly update."""
    steps = _log_steps(text)
    names = [s["step"] for s in steps]

    def finished(key: str) -> bool:
        return any(n == key or n.startswith(key + " ") for n in names)

    total = sum(len(k) for _, k in DAILY_GROUPS)
    done_n = sum(finished(k) for _, keys in DAILY_GROUPS for k in keys)
    current = next((g for g, keys in DAILY_GROUPS if not all(finished(k) for k in keys)), None)
    st.progress(min(done_n / total, 1.0), text=f"{done_n} of {total} steps done" + (f" · now: {current}" if current else " · finishing up"))
    rows = []
    for g, keys in DAILY_GROUPS:
        n = sum(finished(k) for k in keys)
        if n == len(keys):
            icon, col, extra = "✓", "var(--green)", ""
        elif g == current:
            icon, col, extra = "●", "var(--accent)", " <span class='mut' style='font-weight:400'>— working…</span>"
        else:
            icon, col, extra = "○", "var(--faint)", ""
        rows.append(f"<div style='display:flex;gap:10px;align-items:center;padding:3px 0;color:{'var(--text)' if g == current else col};"
                    f"font-weight:{600 if g == current else 500}'><span style='color:{col};width:14px;text-align:center'>{icon}</span>"
                    f"{g} <span class='mut' style='font-weight:400;font-size:12px'>{n}/{len(keys)}</span>{extra}</div>")
    st.markdown(f"<div class='sd-card' style='columns:2;padding:12px 16px'>{''.join(rows)}</div>", unsafe_allow_html=True)
    fails = [s for s in steps if not s["ok"]]
    for s in fails:
        st.warning(f"Step **{s['step']}** failed at {s['time']}: {s['err'] or 'see the Data & Settings log'} — the update continues.")
    if steps:
        import pandas as pd
        with st.expander(f"Completed steps ({len(steps)})", expanded=True):
            df = pd.DataFrame(steps[::-1])
            df["status"] = df["ok"].map({True: "✓ OK", False: "✗ FAIL"})
            st.dataframe(df[["time", "step", "status", "rows", "secs"]], hide_index=True, width="stretch", height=min(38 + 35 * len(df), 420),
                         column_config={"secs": st.column_config.NumberColumn("seconds", format="%.1f"),
                                        "rows": st.column_config.NumberColumn(format="%d")})


def _done_steps(text: str | None = None) -> set[str]:
    if text is None:
        kind, text = _active_log()
        if kind != "backfill":
            return set()
    done = set()
    for key, _ in STEPS:
        if f"] {key}" in text or f"] {key} " in text or (key == "bhavcopy" and "bhavcopy backfill" in text)                 or (key == "fno" and "] fno backfill" in text):
            done.add(key)
    return done


def busy_screen() -> None:
    """Shown while an update or backfill is writing. Checks every 15 s and reloads when the lock is released."""
    st.markdown("<div class='sd-page'><div class='eyebrow'>Data update in progress</div>"
                "<div class='h'>Preparing your market data…</div><div class='q'>SwingDesk is downloading and processing NSE files. "
                "Pages open automatically as soon as it finishes — no need to refresh.</div></div>", unsafe_allow_html=True)

    @st.fragment(run_every=15)
    def _poll() -> None:
        if not is_busy():
            st.rerun(scope="app")
        kind, text = _active_log()
        done = _done_steps(text) if kind == "backfill" else set()
        line, frac = _progress()
        if kind == "daily":
            _daily_progress(text)
        elif done:
            current = next((k for k, _ in STEPS if k not in done), None)
            rows = []
            for k, lab in STEPS:
                if k in done:
                    icon, col = "✓", "var(--green)"
                elif k == current:
                    icon, col = "●", "var(--accent)"
                else:
                    icon, col = "○", "var(--faint)"
                weight = "600" if k == current else "500"
                text_col = "var(--text)" if k == current else col
                extra = " <span class='mut' style='font-weight:400'>— working…</span>" if k == current else ""
                rows.append(f"<div style='display:flex;gap:10px;align-items:center;padding:3px 0;color:{text_col};"
                            f"font-weight:{weight}'><span style='color:{col};width:14px;text-align:center'>{icon}</span>{lab}{extra}</div>")
            st.progress(len(done) / len(STEPS), text=f"Step {min(len(done) + 1, len(STEPS))} of {len(STEPS)}")
            st.markdown(f"<div class='sd-card' style='columns:2;padding:12px 16px'>{''.join(rows)}</div>", unsafe_allow_html=True)
            if current == "universe":
                st.caption("First run looks up sectors for unmapped liquid stocks (about 9 minutes, cached afterwards).")
        elif frac is not None:
            st.progress(frac, text=f"Downloading daily files · {frac:.0%}")
        if line:
            st.caption(line)
        st.caption("Checking again every 15 seconds.")

    _poll()


def header() -> None:
    """Search / command bar and market quote cards."""
    _sidebar_footer()
    if is_busy():
        busy_screen()
        st.stop()
    try:
        b = data.band()
    except db.DatabaseBusy:
        busy_screen()
        st.stop()
    st.text_input("Search", key="cmd", placeholder="Search a stock (e.g. TATAMOTORS) or type a command: SCAN VCP · SEC IT · CMP A B · HELP",
                  label_visibility="collapsed", on_change=run_command)
    cards = []
    idx = b["idx"]
    for name, lab in QUOTES:
        if idx is not None and not idx.empty and name in idx.index:
            r = idx.loc[name]
            dec = 2 if name == "INDIA VIX" else 0
            cards.append(f"<div class='sd-q'><div class='n'>{lab}</div><div class='v'>{r['close']:,.{dec}f}</div>"
                         f"<div class='c'>{ui.updown(r['chg'])}</div></div>")
    f = b["flows"]
    if f is not None:
        for k, lab in (("fii_net", "FII net (Cr)"), ("dii_net", "DII net (Cr)")):
            cards.append(f"<div class='sd-q'><div class='n'>{lab}</div><div class='v'>{ui.updown(f[k], 0, False)}</div>"
                         f"<div class='c mut'>{pd.Timestamp(f['date']):%d %b}</div></div>")
    if cards:
        ui.html_block(f"<div class='sd-strip'>{''.join(cards)}</div>")
    msg = st.session_state.pop("_cmd_msg", None)
    if msg:
        st.toast(msg, icon=":material/info:")
    if st.session_state.pop("_show_help", False):
        help_dialog()
    if st.session_state.get("_matches"):
        matches_dialog(st.session_state.pop("_matches"))
    if st.session_state.get("_find"):
        find_dialog(st.session_state.pop("_find"))


def ticker() -> None:
    try:
        items = data.ticker_items(data.latest_date())
    except db.DatabaseBusy:
        items = []
    if not items:
        items = ["no signals yet — run the update from Data & Settings"]
    ui.html_block(f"<div class='sd-ticker'><div class='lbl'><i></i>SIGNALS</div>"
                  f"<div class='run'>{''.join(f'<span>{x}</span>' for x in items * 2)}</div></div>")


HOTKEY_JS = r"""
(function(){
  if (window.__sdKeys) return; window.__sdKeys = true;
  const D = document;
  function clickBtn(txt){
    const b = Array.from(D.querySelectorAll('button')).find(x => (x.innerText||'').trim().toUpperCase().startsWith(txt));
    if (b) { b.click(); return true; } return false;
  }
  function clickExact(txt){
    const b = Array.from(D.querySelectorAll('button')).find(x => (x.innerText||'').trim() === txt);
    if (b) { b.click(); return true; } return false;
  }
  D.addEventListener('keydown', function(e){
    const t = e.target; const tag = (t && t.tagName || '').toLowerCase();
    const typing = tag === 'input' || tag === 'textarea' || (t && t.isContentEditable);
    if (e.key === 'Escape') { if (typing) t.blur(); return; }
    if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    const paths = {"1": "pulse", "2": "sectors", "3": "radar", "4": "screens", "5": "stock", "6": "plan", "7": "lab", "8": "data", "9": "ideas", "0": "entry"};
    if (paths[k] && k.length === 1) {
      const links = Array.from(D.querySelectorAll('[data-testid="stSidebarNav"] a, a[data-testid="stSidebarNavLink"]'));
      const want = paths[k];
      const a = links.find(x => {
        let p = ''; try { p = new URL(x.href).pathname.replace(/\/+$/, ''); } catch (err) { return false; }
        return p.endsWith('/' + want) || (want === 'pulse' && p === '');
      });
      if (a) { a.click(); e.preventDefault(); }
      return;
    }
    if (k === '/' || k === '`') { const c = D.querySelector('input[aria-label="Search"]'); if (c) { c.focus(); e.preventDefault(); } return; }
    if (k === '?') { clickBtn('SHORTCUTS'); e.preventDefault(); return; }
    if (k === 'ArrowLeft') { if (clickBtn('◀ PREV')) e.preventDefault(); return; }
    if (k === 'ArrowRight') { if (clickBtn('NEXT ▶')) e.preventDefault(); return; }
    if (k === '[') { clickExact('◀'); return; }
    if (k === ']') { clickExact('▶'); return; }
    const up = k.toUpperCase();
    if (up === 'W') { clickBtn('★') || clickBtn('☆'); return; }
    if (up === 'T') { clickBtn('TRADE PLAN'); return; }
    if (up === 'E') { clickBtn('EXPORT'); return; }
    if (up === 'N') { const n = D.querySelector('textarea[aria-label="Personal note"]'); if (n) { n.focus(); e.preventDefault(); } return; }
  }, true);
})();
"""


def hotkeys() -> None:
    """Install the keyboard layer into the main page (not the component iframe, which is
    destroyed on every page switch), once per browser tab."""
    st.iframe(f"""<script>
      const P = window.parent;
      if (!P.__sdKeys) {{ const s = P.document.createElement('script'); s.textContent = {json.dumps(HOTKEY_JS)}; P.document.head.appendChild(s); }}
    </script>""", width=1, height=1, tab_index=-1, alt="SwingDesk keyboard shortcuts")
