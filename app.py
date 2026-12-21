"""SwingDesk - Streamlit entry point.  Run:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="SwingDesk", page_icon=":material/candlestick_chart:", layout="wide",
                   initial_sidebar_state="expanded")

from swingdesk.core import cloud_sync  # noqa: E402

# A single deployed entry point offers two workspaces. Intraday dispatches into
# its isolated app before SwingDesk's market DB, sync, or page modules are loaded.
cloud_sync.check_password()
workspace = st.sidebar.radio("Workspace", ["Swing", "Intraday"], horizontal=True, key="workspace_mode")
if workspace == "Intraday":
    intraday_nav = st.navigation(
        [st.Page("intraday_terminal/app.py", title="Intraday Desk", url_path="intraday")],
        position="hidden",
    )
    intraday_nav.run()
    st.stop()

from swingdesk.core import db, user_sync  # noqa: E402
from ui import shell, theme  # noqa: E402
from views import analysis, briefing, copilot, dashboard, data_page, entry, focus, gym, ideas, lab, plan, pulse, radar, scanboard, screens, sectors, stock, ai_research  # noqa: E402

theme.inject()
cloud_sync.ensure_cloud_data()
user_sync.restore()  # before anything opens data/user.sqlite (cloud disks start empty)


@st.cache_resource
def _init() -> bool:
    db.init_market()
    db.user_conn().close()
    return True


if not shell.is_busy():  # while an update holds the lock, skip schema setup (it already exists)
    try:
        _init()
    except db.DatabaseBusy:
        pass

PAGES = {
    "dashboard": st.Page(dashboard.render, title="Market Dashboard", icon=":material/space_dashboard:", url_path="dashboard"),
    "pulse": st.Page(pulse.render, title="Market Pulse", icon=":material/monitor_heart:", url_path="pulse", default=True),
    "sectors": st.Page(sectors.render, title="Sector Rotation", icon=":material/donut_large:", url_path="sectors"),
    "radar": st.Page(radar.render, title="Interest Radar", icon=":material/radar:", url_path="radar"),
    "screens": st.Page(screens.render, title="Screeners", icon=":material/filter_alt:", url_path="screens"),
    "stock": st.Page(stock.render, title="Stock Workspace", icon=":material/candlestick_chart:", url_path="stock"),
    "plan": st.Page(plan.render, title="Trade Plan", icon=":material/assignment:", url_path="plan"),
    "lab": st.Page(lab.render, title="Backtest & Journal", icon=":material/science:", url_path="lab"),
    "data": st.Page(data_page.render, title="Data & Settings", icon=":material/settings:", url_path="data"),
    "ideas": st.Page(ideas.render, title="Trade Ideas", icon=":material/lightbulb:", url_path="ideas"),
    "briefing": st.Page(briefing.render, title="Morning Briefing", icon=":material/wb_sunny:", url_path="briefing"),
    "focus": st.Page(focus.render, title="Focus List", icon=":material/center_focus_strong:", url_path="focus"),
    "entry": st.Page(entry.render, title="Entry Tickets", icon=":material/confirmation_number:", url_path="entry"),
    "gym": st.Page(gym.render, title="Chart Gym", icon=":material/fitness_center:", url_path="gym"),
    "scanboard": st.Page(scanboard.render, title="Scan Board", icon=":material/dashboard:", url_path="scanboard"),
    "analysis": st.Page(analysis.render, title="Stock Analysis", icon=":material/query_stats:", url_path="analysis"),
    "ai_research": st.Page(ai_research.render, title="AI Research", icon=":material/psychology:", url_path="ai-research"),
    "copilot": st.Page(copilot.render, title="AI Copilot", icon=":material/assistant:", url_path="copilot"),
}
simple = shell.simple_mode()
menu_box = st.sidebar.container() if simple else None  # filled after st.navigation so page links resolve
shell.sidebar()
nav = st.navigation({
    "Start here": [PAGES["ideas"], PAGES["briefing"]],
    "Market": [PAGES["dashboard"], PAGES["pulse"], PAGES["sectors"], PAGES["radar"]],
    "Research": [PAGES["scanboard"], PAGES["analysis"], PAGES["ai_research"], PAGES["copilot"]],
    "Trade": [PAGES["focus"], PAGES["entry"], PAGES["screens"], PAGES["stock"], PAGES["plan"]],
    "Review": [PAGES["lab"], PAGES["gym"], PAGES["data"]],
}, position="hidden" if simple else "sidebar")
if simple:
    shell.simple_menu(PAGES, menu_box)

goto = st.session_state.pop("_goto", None)
if goto and goto in PAGES and PAGES[goto].url_path != nav.url_path:
    st.switch_page(PAGES[goto])

shell.header()
try:
    nav.run()
except db.DatabaseBusy:
    st.warning("The database is busy because an update is running. This page will load when it finishes — press R to retry.")
finally:  # also runs on st.rerun / st.stop, so a write followed by a rerun is still backed up
    user_sync.after_run()
shell.ticker()
shell.hotkeys()
