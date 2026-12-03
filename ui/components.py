"""UI building blocks: page headers, card panels, KPI tiles, clean HTML tables, meters,
advance/decline bars and status pills."""
from __future__ import annotations

import html
import math
import re
from contextlib import contextmanager
from typing import Callable, Iterator

import numpy as np
import pandas as pd
import streamlit as st

from .theme import C, HEAT_COLOR, MONEY_COLOR, QUAD_COLOR, STATE_COLOR

def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def isnum(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and not (isinstance(x, float) and math.isnan(x))


def fmt(x, d: int = 2, pct: bool = False, sign: bool = False, dash: str = "–") -> str:
    if x is None:
        return dash
    try:
        if pd.isna(x):
            return dash
    except (TypeError, ValueError):
        pass
    if not isnum(x):
        return str(x)
    s = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    return s + ("%" if pct else "")


def crore(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{x / 1e7:,.1f} Cr"


def updown(x, d: int = 2, pct: bool = True) -> str:
    if x is None or pd.isna(x):
        return "<span class='mut'>–</span>"
    cls = "up" if x > 0 else ("down" if x < 0 else "mut")
    return f"<span class='{cls}'>{fmt(x, d, pct, sign=True)}</span>"


def colored(text, color: str | None) -> str:
    return f"<span style='color:{color or C['white']}'>{esc(text)}</span>"


def tag(text, color: str | None = None) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)) or text == "":
        return ""
    col = color or C["amber"]
    return f"<span class='sd-tag' style='color:{col};background:{col}1F;box-shadow:inset 0 0 0 1px {col}40'>{esc(text)}</span>"


def state_tag(s: str | None) -> str:
    return tag(s, STATE_COLOR.get(s or "", C["grey"]))


def quad_tag(q: str | None) -> str:
    return tag(q, QUAD_COLOR.get(q or "", C["grey"]))


def money_tag(m: str | None) -> str:
    return tag(m, MONEY_COLOR.get(m or "", C["grey"])) if m and m != "MIXED" else f"<span class='mut'>{esc(m or '–')}</span>"


def heat_tag(h: str | None) -> str:
    return tag(h, HEAT_COLOR.get(h or "", C["grey"]))


def sigma_status(s) -> tuple[str, str]:
    if s is None or pd.isna(s):
        return "–", C["grey"]
    a = abs(s)
    lab = "TRAP" if a >= 3 else "STRETCH" if a >= 2 else "WATCH" if a >= 1 else "SAFE"
    return lab, HEAT_COLOR[lab]


@contextmanager
def panel(title: str, code: str = "", key: str | None = None, height: int | None = None, sub: str = "") -> Iterator:
    """A card with a title, optional one-line explanation and a small function-code badge."""
    k = "panel_" + re.sub(r"[^a-z0-9]+", "_", (key or f"{code}_{title}"[:40]).lower()).strip("_")
    box = st.container(key=k, height=height or "content", border=False)
    with box:
        badge = f"<span class='code'>{esc(code)}</span>" if code else ""
        subtitle = f"<div class='s'>{esc(sub)}</div>" if sub else ""
        st.markdown(f"<div class='sd-bar'><div><div class='t'>{esc(title)}</div>{subtitle}</div>{badge}</div>",
                    unsafe_allow_html=True)
        yield box


def page_header(eyebrow: str, title: str, question: str) -> None:
    """Top of every page: section label, page title and the question the page answers."""
    html_block(f"<div class='sd-page'><div class='eyebrow'>{esc(eyebrow)}</div><div class='h'>{esc(title)}</div>"
               f"<div class='q'>{esc(question)}</div></div>")


def html_block(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def empty(msg: str, title: str | None = None) -> None:
    head = f"<b>{esc(title)}</b>" if title else ""
    html_block(f"<div class='sd-empty'>{head}{esc(msg)}</div>")


def info(msg_html: str) -> None:
    html_block(f"<div class='sd-info'>{msg_html}</div>")


def tile(caption: str, value: str, sub: str = "", color: str = C["amber"], tip: str | None = None) -> str:
    from .glossary import tip as _gloss
    t = _gloss(caption) if tip is None else tip
    cap = (f"<div class='cap' title='{esc(t)}' style='cursor:help;text-decoration:underline dotted;text-underline-offset:3px'>"
           f"{esc(caption)}</div>") if t else f"<div class='cap'>{esc(caption)}</div>"
    return (f"<div class='sd-tile' style='--tile-c:{color}'>{cap}"
            f"<div class='val'>{value}</div><div class='sub'>{sub}</div></div>")


def tiles(items: list[str], cols: int = 2) -> None:
    html_block(f"<div class='sd-tiles c{cols}'>{''.join(items)}</div>")


def block_bar(frac: float | None, width: int = 20, color: str | None = None) -> str:
    """Rounded meter. Green >70%, yellow 45-70%, red below (unless color given). `width` sets min width."""
    if frac is None or pd.isna(frac):
        return f"<span class='sd-meter' style='min-width:{width * 5}px'></span>"
    f = float(np.clip(frac, 0, 1))
    col = color or (C["green"] if f > 0.70 else C["yellow"] if f >= 0.45 else C["red"])
    return (f"<span class='sd-meter' style='min-width:{width * 5}px'><i style='width:{f * 100:.1f}%;"
            f"background:linear-gradient(90deg,{col}AA,{col})'></i></span>")


def ad_bar(adv, dec) -> str:
    a, d = int(adv or 0), int(dec or 0)
    tot = max(a + d, 1)
    return (f"<div style='display:flex;align-items:center;gap:8px;font:600 12px var(--mono)'><span class='up' style='min-width:28px;text-align:right'>{a}</span>"
            f"<div class='sd-ad'><div class='a' style='width:{a / tot * 100:.1f}%'></div><div class='d' style='width:{d / tot * 100:.1f}%'></div></div>"
            f"<span class='down' style='min-width:28px'>{d}</span></div>")


def table(df: pd.DataFrame, fmts: dict[str, Callable] | None = None, numeric: set[str] | None = None,
          height: int | None = None, max_rows: int = 500) -> None:
    """Dense terminal table. fmts maps column -> f(value, row) returning HTML."""
    if df is None or df.empty:
        empty("no rows")
        return
    fmts = fmts or {}
    numeric = numeric or {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in fmts}
    head = "".join(f"<th class='{'n' if c in numeric else ''}'>{esc(str(c).replace('_', ' '))}</th>" for c in df.columns)
    rows = []
    for _, r in df.head(max_rows).iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in fmts:
                txt = fmts[c](v, r)
            elif isnum(v):
                txt = fmt(v, 0 if float(v).is_integer() else 2)
            else:
                txt = esc("–" if v is None or (isinstance(v, float) and math.isnan(v)) else v)
            cls = "n" if c in numeric else ("" if isnum(v) else "txt")
            cells.append(f"<td class='{cls}'>{txt}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    style = f"max-height:{height}px;overflow:auto" if height else "overflow-x:auto"
    html_block(f"<div style='{style}'><table class='sd'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def kv(pairs: list[tuple[str, str]], cols: int = 1) -> None:
    """Label / value grid."""
    cells = "".join(f"<div class='sd-kv'><div class='k'>{esc(k)}</div><div class='v'>{v}</div></div>" for k, v in pairs)
    html_block(f"<div style='display:grid;grid-template-columns:repeat({cols},minmax(0,1fr));gap:8px 14px'>{cells}</div>")


def section(title: str) -> None:
    html_block(f"<div class='sd-section'>{esc(title)}</div>")


def state_pill(state: str | None) -> str:
    col = STATE_COLOR.get(state or "", C["grey"])
    return f"<span class='sd-state' style='color:{col};background:{col}1F;box-shadow:inset 0 0 0 1px {col}55'><i></i>{esc(state or '–')}</span>"
