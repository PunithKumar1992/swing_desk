"""SwingDesk design system: a modern dark trading-desk theme.

Surfaces are layered navy-charcoal cards with soft borders and rounded corners. Text is Inter, numbers
use JetBrains Mono (tabular). Gold is the single brand accent; green/red mean up/down only.
"""
from __future__ import annotations

import streamlit as st

C = {
    "bg": "#0B0F17", "panel": "#121826", "panel2": "#161E2E", "grid": "#232D40", "line": "#1C2434",
    "amber": "#F5A524", "white": "#E7EBF3", "text": "#E7EBF3", "grey": "#8A94A8", "faint": "#5C667A",
    "green": "#22C55E", "red": "#F04452", "yellow": "#EAB308", "orange": "#F97316", "blue": "#4F8CFF",
    "violet": "#A78BFA", "teal": "#2DD4BF", "maroon": "#121826", "bar": "#0F1520",
    "dim_green": "#1B5E3A", "dim_red": "#6B2330", "pink": "#8A94A8",
}
STATE_COLOR = {"GREEN": C["green"], "YELLOW": C["yellow"], "ORANGE": C["orange"], "RED": C["red"]}
HEAT_COLOR = {"COOL": C["green"], "WARM": C["yellow"], "HOT": C["orange"], "OVERHEATED": C["red"],
              "SAFE": C["green"], "WATCH": C["yellow"], "STRETCH": C["orange"], "TRAP": C["red"]}
QUAD_COLOR = {"Leading": C["green"], "Improving": C["blue"], "Weakening": C["yellow"], "Lagging": C["red"]}
MONEY_COLOR = {"BIG BUY": C["green"], "BIG SELL": C["red"], "RETAIL CHURN": C["yellow"], "MIXED": C["grey"]}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
:root {{
  --bg:{C['bg']}; --panel:{C['panel']}; --panel2:{C['panel2']}; --grid:{C['grid']}; --line:{C['line']};
  --accent:{C['amber']}; --amber:{C['amber']}; --text:{C['text']}; --muted:{C['grey']}; --faint:{C['faint']};
  --green:{C['green']}; --red:{C['red']}; --yellow:{C['yellow']}; --orange:{C['orange']}; --blue:{C['blue']};
  --grey:{C['grey']}; --barbg:{C['bar']};
  --mono:'JetBrains Mono', ui-monospace, Consolas, monospace;
  --sans:'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --cond:'Inter', system-ui, sans-serif;
  --r:12px; --r-sm:8px;
  --shadow:0 1px 0 rgba(255,255,255,0.03) inset, 0 8px 24px -12px rgba(0,0,0,0.6);
}}
html, body, .stApp, [data-testid="stAppViewContainer"] {{ background:var(--bg) !important; color:var(--text); }}
.stApp {{ background:radial-gradient(1200px 500px at 15% -10%, rgba(79,140,255,0.07), transparent 60%),
                     radial-gradient(900px 400px at 100% 0%, rgba(245,165,36,0.05), transparent 60%), var(--bg) !important; }}
.stApp, .stMarkdown, p, li, label, input, textarea, button, .stTextInput, .stSelectbox {{ font-family:var(--sans) !important; }}
p, li, label {{ font-size:14px; }}
h1,h2,h3,h4,h5 {{ font-family:var(--sans) !important; color:var(--text) !important; letter-spacing:-0.01em; }}
[data-testid="stHeader"] {{ background:transparent !important; }}
.block-container {{ padding:1.4rem 1.6rem 3.6rem 1.6rem !important; max-width:1680px !important; }}
[data-testid="stVerticalBlock"] {{ gap:0.75rem; }}
[data-testid="stHorizontalBlock"] {{ gap:0.9rem; }}

/* ---------- sidebar navigation ---------- */
[data-testid="stSidebar"] {{ background:linear-gradient(180deg, #0E1320 0%, #0B0F17 100%) !important; border-right:1px solid var(--line); }}
[data-testid="stSidebarNavLink"] {{ border-radius:var(--r-sm) !important; margin:1px 6px; }}
[data-testid="stSidebarNavLink"] span {{ color:var(--muted) !important; font-weight:500; font-size:14px; }}
[data-testid="stSidebarNavLink"]:hover {{ background:rgba(255,255,255,0.04) !important; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background:rgba(245,165,36,0.12) !important; }}
[data-testid="stSidebarNavLink"][aria-current="page"] span {{ color:var(--text) !important; font-weight:600; }}
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {{ color:var(--accent) !important; }}
[data-testid="stNavSectionHeader"], [data-testid="stNavSectionHeader"] * {{ color:var(--faint) !important; font-size:11px !important;
   letter-spacing:.08em; text-transform:uppercase; }}
.sd-brand {{ display:flex; align-items:center; gap:10px; padding:2px 4px 6px 4px; }}
.sd-brand .mark {{ width:36px; height:36px; border-radius:10px; display:grid; place-items:center; font:800 17px var(--sans);
                   color:#1A1205; background:linear-gradient(135deg, #FFC857 0%, #F5A524 55%, #E08A00 100%); box-shadow:0 6px 18px -6px rgba(245,165,36,.6); }}
.sd-brand .name {{ font:700 17px var(--sans); color:var(--text); line-height:1.15; }}
.sd-brand .sub {{ font:500 11.5px var(--sans); color:var(--muted); }}
.sd-side-card {{ background:var(--panel); border:1px solid var(--line); border-radius:var(--r); padding:10px 12px; margin:4px 0; }}
.sd-side-card .k {{ color:var(--muted); font-size:11.5px; font-weight:500; }}
.sd-side-card .v {{ color:var(--text); font:600 13px var(--mono); }}
.sd-kbd {{ display:inline-block; min-width:18px; text-align:center; padding:0 5px; border:1px solid var(--grid); border-bottom-width:2px;
           border-radius:5px; font:600 11px var(--mono); color:var(--text); background:#0F1522; margin-right:4px; }}

/* ---------- cards (panels) ---------- */
[class*="st-key-panel"] {{ background:linear-gradient(180deg, var(--panel2) 0%, var(--panel) 100%); border:1px solid var(--line);
                          border-radius:var(--r); padding:14px 16px; box-shadow:var(--shadow); }}
.sd-bar {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; margin:0 0 6px 0; }}
.sd-bar .t {{ font:650 15px var(--sans); color:var(--text); letter-spacing:-0.01em; }}
.sd-bar .s {{ font:400 12.5px var(--sans); color:var(--muted); margin-top:2px; }}
.sd-bar .code {{ font:600 10.5px var(--mono); color:var(--faint); border:1px solid var(--grid); border-radius:6px; padding:1px 6px; white-space:nowrap; }}

/* ---------- page header ---------- */
.sd-page {{ margin:0 0 2px 0; }}
.sd-page .eyebrow {{ font:600 11.5px var(--sans); color:var(--accent); letter-spacing:.1em; text-transform:uppercase; }}
.sd-page .h {{ font:750 26px var(--sans); color:var(--text); margin:2px 0 2px 0; letter-spacing:-0.02em; }}
.sd-page .q {{ color:var(--muted); font-size:14px; }}

/* ---------- market strip ---------- */
.sd-strip {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(122px, 1fr)); gap:10px; }}
.sd-q {{ background:var(--panel); border:1px solid var(--line); border-radius:var(--r); padding:8px 12px; min-width:0; }}
.sd-q .n {{ color:var(--muted); font:600 10.5px var(--sans); letter-spacing:.06em; text-transform:uppercase; white-space:nowrap; }}
.sd-q .v {{ color:var(--text); font:650 15.5px var(--mono); margin-top:1px; white-space:nowrap; }}
.sd-q .c {{ font:600 12px var(--mono); }}

/* ---------- inputs ---------- */
.stTextInput input, .stNumberInput input, .stDateInput input, textarea {{ background:#0E1420 !important; color:var(--text) !important;
   border-radius:var(--r-sm) !important; font-family:var(--sans) !important; }}
.stTextInput > div > div, .stNumberInput > div > div, .stDateInput > div > div, .stTextArea > div > div {{ border-radius:var(--r-sm) !important;
   border-color:var(--grid) !important; background:#0E1420 !important; }}
.st-key-cmd input {{ height:44px; font-size:14.5px !important; padding-left:40px !important;
   background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' fill='none' stroke='%238A94A8' stroke-width='2' stroke-linecap='round' viewBox='0 0 24 24'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E") !important;
   background-repeat:no-repeat !important; background-position:14px center !important; }}
[data-baseweb="select"] > div {{ background:#0E1420 !important; border-radius:var(--r-sm) !important; border-color:var(--grid) !important; }}
[data-baseweb="tag"] {{ background:rgba(245,165,36,.14) !important; border-radius:6px !important; }}
[data-baseweb="tag"] span {{ color:#FFD58A !important; }}
.stButton button, .stDownloadButton button, .stFormSubmitButton button, .stLinkButton a, [data-testid="stPopover"] > div > button {{
   border-radius:var(--r-sm) !important; background:#172033 !important; color:var(--text) !important; border:1px solid var(--grid) !important;
   font-weight:600 !important; min-height:36px; transition:all .12s ease; }}
.stButton button p, .stDownloadButton button p, .stLinkButton a p {{ font-size:13px !important; font-weight:600; }}
.stButton button:hover, .stDownloadButton button:hover, .stLinkButton a:hover {{ border-color:#3A4760 !important; background:#1B2640 !important; }}
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] {{ background:linear-gradient(180deg, #FFB938, #F5A524) !important;
   color:#1A1205 !important; border-color:#F5A524 !important; box-shadow:0 6px 16px -8px rgba(245,165,36,.7); }}
.stButton button[kind="primary"] *, .stFormSubmitButton button[kind="primary"] * {{ color:#1A1205 !important; }}
[data-testid="stBaseButton-segmented_control"], [data-testid="stBaseButton-pills"] {{ font-family:var(--sans) !important;
   background:#121A29 !important; border-color:var(--grid) !important; }}
[data-testid="stBaseButton-segmented_controlActive"], [data-testid="stBaseButton-pillsActive"] {{
   background:rgba(245,165,36,.16) !important; border-color:rgba(245,165,36,.55) !important; }}
[data-testid="stBaseButton-segmented_controlActive"] *, [data-testid="stBaseButton-pillsActive"] * {{ color:var(--accent) !important; font-weight:600; }}
.stTabs [data-baseweb="tab-list"] {{ gap:4px; border-bottom:1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ padding:8px 14px; }}
.stTabs [data-baseweb="tab"] p {{ font-weight:600; color:var(--muted); }}
.stTabs [aria-selected="true"] p {{ color:var(--text) !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:var(--accent) !important; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:var(--r-sm); overflow:hidden; }}
[data-testid="stExpander"] details {{ border-radius:var(--r-sm); border-color:var(--line); background:rgba(255,255,255,0.015); }}
[data-testid="stExpander"] summary p {{ font-weight:600; }}
[data-testid="stAlert"] {{ border-radius:var(--r-sm); }}
[data-testid="stWidgetLabel"] p {{ color:var(--muted) !important; font-size:12.5px !important; font-weight:500; }}
hr {{ border-color:var(--line) !important; margin:8px 0 !important; }}
code {{ color:#FFD58A !important; background:#161E2E !important; border-radius:5px; }}
[data-testid="stMarkdownContainer"]:has(> div, > table, > span) {{ margin-bottom:0 !important; }}

/* ---------- ticker ---------- */
.sd-ticker {{ position:fixed; bottom:0; left:0; right:0; z-index:999; background:rgba(11,15,23,.94); backdrop-filter:blur(8px);
             border-top:1px solid var(--line); height:30px; overflow:hidden; white-space:nowrap; font:500 12.5px var(--sans); }}
.sd-ticker .lbl {{ position:absolute; left:0; top:0; bottom:0; z-index:2; display:flex; align-items:center; gap:7px; padding:0 14px;
                   background:var(--bg); color:var(--accent); font:700 11px var(--sans); letter-spacing:.1em; border-right:1px solid var(--line); }}
.sd-ticker .lbl i {{ width:7px; height:7px; border-radius:50%; background:var(--green); box-shadow:0 0 8px var(--green); display:inline-block; }}
.sd-ticker .run {{ display:inline-block; padding-left:100%; animation:sdscroll 110s linear infinite; line-height:30px; }}
.sd-ticker .run span {{ margin-right:46px; color:var(--muted); }}
.sd-ticker:hover .run {{ animation-play-state:paused; }}
@keyframes sdscroll {{ 0% {{ transform:translateX(0); }} 100% {{ transform:translateX(-100%); }} }}

/* ---------- text utilities ---------- */
.up {{ color:var(--green) !important; }} .down {{ color:var(--red) !important; }} .key {{ color:var(--yellow) !important; }}
.am {{ color:var(--muted) !important; }} .mut {{ color:var(--muted) !important; }} .or {{ color:var(--orange) !important; }}
.num {{ font-family:var(--mono); font-variant-numeric:tabular-nums; }}
.sd-big {{ font:800 48px var(--mono); color:var(--text); line-height:1; letter-spacing:-0.03em; }}
.sd-state {{ display:inline-flex; align-items:center; gap:7px; border-radius:999px; padding:5px 13px; font:700 13px var(--sans); letter-spacing:.06em; }}
.sd-state i {{ width:8px; height:8px; border-radius:50%; background:currentColor; box-shadow:0 0 10px currentColor; }}
.sd-tag {{ display:inline-flex; align-items:center; border-radius:999px; padding:1px 9px; font:600 11px var(--sans); line-height:19px; margin-right:4px;
          white-space:nowrap; }}

/* ---------- KPI tiles ---------- */
.sd-tiles {{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:10px; }}
.sd-tiles.c3 {{ grid-template-columns:repeat(3, minmax(0,1fr)); }} .sd-tiles.c4 {{ grid-template-columns:repeat(4, minmax(0,1fr)); }}
.sd-tiles.c6 {{ grid-template-columns:repeat(6, minmax(0,1fr)); }} .sd-tiles.c5 {{ grid-template-columns:repeat(5, minmax(0,1fr)); }}
.sd-tiles.c7 {{ grid-template-columns:repeat(7, minmax(0,1fr)); }} .sd-tiles.c8 {{ grid-template-columns:repeat(8, minmax(0,1fr)); }}
@media (max-width: 1100px) {{ .sd-tiles.c8, .sd-tiles.c7, .sd-tiles.c6, .sd-tiles.c5, .sd-tiles.c4 {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
.sd-tile {{ position:relative; background:#0F1522; border:1px solid var(--line); border-radius:10px; padding:10px 12px 10px 15px; min-width:0; overflow:hidden; }}
.sd-tile::before {{ content:""; position:absolute; left:0; top:10px; bottom:10px; width:3px; border-radius:3px; background:var(--tile-c, var(--accent)); }}
.sd-tile .cap {{ color:var(--muted); font:600 10.5px var(--sans); letter-spacing:.06em; text-transform:uppercase; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sd-tile .val {{ color:var(--text); font:700 18px var(--mono); margin-top:3px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sd-tile .sub {{ color:var(--muted); font-size:12px; margin-top:1px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

/* ---------- tables ---------- */
table.sd {{ border-collapse:separate; border-spacing:0; width:100%; }}
table.sd th {{ color:var(--faint); text-transform:uppercase; text-align:left; border-bottom:1px solid var(--line);
             font:600 10.5px var(--sans); padding:7px 8px; letter-spacing:.06em; position:sticky; top:0; background:var(--panel); z-index:1; }}
table.sd td {{ border-bottom:1px solid var(--line); padding:7px 8px; font:500 13px var(--mono); font-variant-numeric:tabular-nums;
             white-space:nowrap; color:var(--text); }}
table.sd td.txt {{ font-family:var(--sans); }}
table.sd td.n, table.sd th.n {{ text-align:right; }}
table.sd tbody tr:last-child td {{ border-bottom:0; }}
table.sd tbody tr:hover td {{ background:rgba(255,255,255,0.025); }}
.sd-meter {{ position:relative; display:inline-block; vertical-align:middle; height:7px; width:100%; min-width:64px; border-radius:99px; background:#1C2536; overflow:hidden; }}
.sd-meter i {{ position:absolute; left:0; top:0; bottom:0; border-radius:99px; }}
.sd-ad {{ display:flex; height:7px; width:100%; min-width:80px; border-radius:99px; overflow:hidden; background:#1C2536; gap:2px; }}
.sd-ad .a {{ background:var(--green); border-radius:99px; }} .sd-ad .d {{ background:var(--red); border-radius:99px; }}
.sd-card {{ background:#0F1522; border:1px solid var(--line); border-radius:10px; padding:10px 12px; margin-bottom:8px; transition:border-color .12s; }}
.sd-card:hover {{ border-color:#344057; }}
.sd-card.lit {{ border-color:rgba(245,165,36,.55); background:linear-gradient(180deg, rgba(245,165,36,.07), #0F1522); }}
.sd-card .t {{ font:700 14px var(--sans); color:var(--text); }}
.sd-empty {{ border:1px dashed var(--grid); border-radius:var(--r); color:var(--muted); padding:22px; text-align:center; font-size:14px;
            background:rgba(255,255,255,0.01); }}
.sd-empty b {{ color:var(--text); display:block; font-size:15px; margin-bottom:4px; }}
.sd-warn {{ border:1px solid rgba(249,115,22,.35); background:rgba(249,115,22,.08); color:#FDBA74; border-radius:var(--r-sm); padding:8px 12px; font-size:13px; }}
.sd-info {{ border:1px solid rgba(79,140,255,.3); background:rgba(79,140,255,.07); color:#BFD3FF; border-radius:var(--r-sm); padding:8px 12px; font-size:13px; }}
.sd-section {{ color:var(--muted); font:600 11px var(--sans); text-transform:uppercase; letter-spacing:.08em; margin:14px 0 6px 0;
              display:flex; align-items:center; gap:8px; }}
.sd-section::after {{ content:""; flex:1; height:1px; background:var(--line); }}
.sd-kv .k {{ color:var(--muted); font:500 11.5px var(--sans); }}
.sd-kv .v {{ color:var(--text); font:600 13.5px var(--mono); }}
::-webkit-scrollbar {{ width:10px; height:10px; }} ::-webkit-scrollbar-thumb {{ background:#263046; border-radius:10px; border:2px solid var(--bg); }}
::-webkit-scrollbar-track {{ background:transparent; }}
#MainMenu, footer {{ visibility:hidden; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
