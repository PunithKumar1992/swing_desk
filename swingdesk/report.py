"""Daily report: self-contained terminal-style HTML + Excel workbook in data/exports (Part 8.7)."""
from __future__ import annotations

import html
import logging
from pathlib import Path

import pandas as pd

from .core import config, db

log = logging.getLogger("swingdesk.report")

CSS = """body{background:#000;color:#fff;font:13px/1.4 'IBM Plex Mono',Consolas,monospace;margin:16px}
h1{color:#FFA028;font:700 20px 'IBM Plex Sans Condensed',Arial Narrow,sans-serif;margin:0 0 12px}
.panel{border:1px solid #2B2B2B;background:#0A0A0A;margin:0 0 14px}
.bar{background:#8B1A2B;color:#fff;font-weight:700;padding:3px 8px;display:flex;justify-content:space-between}
.bar span:last-child{color:#f1c9cf;font-weight:400}
table{border-collapse:collapse;width:100%}th{color:#FFA028;text-transform:uppercase;text-align:left;
border-bottom:1px solid #2B2B2B;padding:3px 8px;font-size:12px}td{border-bottom:1px solid #151515;padding:3px 8px}
td.n{text-align:right}.big{font-size:36px;font-weight:700;color:#FFD60A}
.GREEN{color:#3DDC6A}.YELLOW{color:#FFD60A}.ORANGE{color:#FF8A1F}.RED{color:#FF4D4D}"""


def _table(df: pd.DataFrame) -> str:
    if df.empty:
        return "<div style='padding:8px;color:#8A8A8A'>no rows</div>"
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = []
    for r in df.itertuples(index=False):
        cells = []
        for v in r:
            num = isinstance(v, (int, float)) and not isinstance(v, bool)
            txt = f"{v:,.2f}" if isinstance(v, float) else html.escape(str(v))
            cells.append(f"<td class='{'n' if num else ''}'>{txt}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def _panel(title: str, code: str, inner: str) -> str:
    return f"<div class='panel'><div class='bar'><span>{html.escape(title)}</span><span>{code}</span></div>{inner}</div>"


def collect() -> dict[str, pd.DataFrame]:
    n = int(config.get("report.top_n", 20))
    d = db.query("SELECT max(date) d FROM regime")["d"].iloc[0]
    out = {
        "regime": db.query("SELECT * FROM regime WHERE date = ?", [d]),
        "sectors": db.query("""SELECT sector, quadrant, round(ret_1d,2) ret_1d, round(ret_21d,2) ret_21d, adv, dec,
                                      round(turnover_ratio,2) turnover_x, interest_score, sudden_flag
                               FROM sector_daily WHERE date = ? ORDER BY interest_score DESC""", [d]),
        "radar": db.query(f"""SELECT symbol, signal_type, dormant_days, round(rvol,2) rvol, money_type, oi_signal, score
                              FROM interest_signals WHERE date = ? ORDER BY score DESC LIMIT {n}""", [d]),
        "hits": db.query(f"""SELECT screen_id, symbol, setup, score, round("pivot",2) AS "pivot", round(stop,2) stop FROM (
                               SELECT *, row_number() OVER (PARTITION BY screen_id ORDER BY score DESC) rk
                               FROM screen_results WHERE date = ?) WHERE rk <= {n} ORDER BY screen_id, score DESC""", [d]),
    }
    wl = db.user_query("SELECT symbol, tier, pivot, stop, setup FROM watchlist ORDER BY tier")
    out["watchlist"] = wl
    out["date"] = d
    return out


def generate() -> Path | None:
    data = collect()
    d = data.pop("date")
    if d is None or pd.isna(d):
        return None
    folder = config.path("exports")
    folder.mkdir(parents=True, exist_ok=True)
    ds = pd.Timestamp(d).strftime("%Y%m%d")
    rg = data["regime"]
    big = ""
    if not rg.empty:
        r = rg.iloc[0]
        big = (f"<div style='padding:10px'><span class='big'>{r['score']:.0f}</span> "
               f"<span class='{r['state']}' style='font-size:22px;font-weight:700'>{r['state']}</span> "
               f"&nbsp; risk x{r['risk_mult']} &nbsp; <span style='color:#8A8A8A'>{html.escape(str(r['notes'] or ''))}</span></div>")
    parts = [f"<h1>SWINGDESK DAILY REPORT  {pd.Timestamp(d):%d-%b-%Y}</h1>", _panel("Market Regime", "PULS", big),
             _panel("Sectors by interest", "SECT", _table(data["sectors"])),
             _panel("Interest radar (top)", "RDAR", _table(data["radar"])),
             _panel("Screener hits (top per screen)", "SCRN", _table(data["hits"])),
             _panel("Watchlist", "PLAN", _table(data["watchlist"]))]
    page = f"<!doctype html><meta charset='utf-8'><title>SwingDesk {ds}</title><style>{CSS}</style>{''.join(parts)}"
    out = folder / f"report_{ds}.html"
    out.write_text(page, encoding="utf-8")
    with pd.ExcelWriter(folder / f"report_{ds}.xlsx") as xw:
        for k, v in data.items():
            v.to_excel(xw, sheet_name=k[:30], index=False)
    if config.get("report.telegram_enabled"):
        _telegram(rg, data, d)
    log.info("report written: %s", out)
    return out


def _telegram(rg: pd.DataFrame, data: dict, d) -> None:
    import requests

    tok, chat = config.get("report.telegram_token"), config.get("report.telegram_chat_id")
    if not tok or not chat:
        return
    r = rg.iloc[0] if not rg.empty else None
    lines = [f"SwingDesk {pd.Timestamp(d):%d-%b}", f"Regime {r['state']} {r['score']:.0f}" if r is not None else ""]
    lines += [f"{h.screen_id} {h.symbol} {h.score:.0f}" for h in data["hits"].head(10).itertuples()]
    requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", data={"chat_id": chat, "text": "\n".join(lines)}, timeout=20)

