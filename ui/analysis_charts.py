"""Plotly charts for the Stock Analysis page: pro chart (price + MAs + trade levels, volume, RSI, MACD) and quant charts."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .charts import _rangebreaks, base_layout
from .theme import C

MA_STYLE = (("EMA21", C["violet"], 1.2), ("SMA50", C["blue"], 1.5), ("SMA150", "#f472b6", 1.2), ("SMA200", C["amber"], 1.6))
LEVELS = (("Entry", C["blue"], "dash"), ("Stop", C["red"], "dash"), ("T1 (2R)", C["green"], "dot"), ("T2 (3R)", C["green"], "dot"),
          ("T3 (Measured)", "#16a34a", "dot"))


def pro_chart(d: pd.DataFrame, bars: int, plan: dict | None = None, height: int = 760) -> go.Figure:
    v = d.iloc[-bars:]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.58, 0.14, 0.14, 0.14])
    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"], close=v["Close"], name="Price",
                                 increasing=dict(line=dict(color=C["green"]), fillcolor=C["green"]),
                                 decreasing=dict(line=dict(color=C["red"]), fillcolor=C["red"])), 1, 1)
    for col, color, w in MA_STYLE:
        if col in v:
            fig.add_trace(go.Scatter(x=v.index, y=v[col], name=col, mode="lines", line=dict(color=color, width=w)), 1, 1)
    if plan:
        for key, color, dash in LEVELS:
            if plan.get(key):
                fig.add_hline(y=plan[key], line=dict(color=color, width=1, dash=dash), row=1, col=1,
                              annotation_text=f"{key.split(' ')[0]} {plan[key]:,.2f}", annotation_position="right",
                              annotation_font=dict(color=color, size=10))
    vc = [C["green"] if c >= o else C["red"] for o, c in zip(v["Open"], v["Close"])]
    fig.add_trace(go.Bar(x=v.index, y=v["Volume"], marker_color=vc, opacity=0.6, name="Volume", showlegend=False), 2, 1)
    if "VolSMA50" in v:
        fig.add_trace(go.Scatter(x=v.index, y=v["VolSMA50"], line=dict(color=C["grey"], width=1), name="Vol 50d", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=v.index, y=v["RSI"], line=dict(color=C["blue"], width=1.3), name="RSI", showlegend=False), 3, 1)
    for y in (70, 30):
        fig.add_hline(y=y, line=dict(color=C["faint"], width=1, dash="dot"), row=3, col=1)
    hc = [C["green"] if x >= 0 else C["red"] for x in v["MACDhist"].fillna(0)]
    fig.add_trace(go.Bar(x=v.index, y=v["MACDhist"], marker_color=hc, opacity=0.6, name="MACD hist", showlegend=False), 4, 1)
    fig.add_trace(go.Scatter(x=v.index, y=v["MACD"], line=dict(color=C["blue"], width=1.2), name="MACD", showlegend=False), 4, 1)
    fig.add_trace(go.Scatter(x=v.index, y=v["MACDsig"], line=dict(color=C["amber"], width=1.2), name="Signal", showlegend=False), 4, 1)
    base_layout(fig, height, legend=True)
    fig.update_xaxes(rangebreaks=_rangebreaks(pd.Series(v.index)))
    fig.update_yaxes(title_text="RSI", row=3, col=1, range=[0, 100])
    fig.update_yaxes(title_text="MACD", row=4, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, margin=dict(l=4, r=70, t=24, b=4))
    return fig


def growth_chart(close: pd.Series, bench: pd.Series, name: str, height: int = 280) -> go.Figure:
    j = pd.concat([close, bench.reindex(close.index).ffill()], axis=1).dropna()
    j.columns = [name, "NIFTY 50"]
    j = j / j.iloc[0] * 100
    fig = go.Figure()
    for col, color in ((name, C["green"]), ("NIFTY 50", C["grey"])):
        fig.add_trace(go.Scatter(x=j.index, y=j[col], name=col, line=dict(color=color, width=1.5)))
    return base_layout(fig, height, legend=True)


def drawdown_chart(dd: pd.Series, height: int = 200) -> go.Figure:
    fig = go.Figure(go.Scatter(x=dd.index, y=dd * 100, fill="tozeroy", line=dict(color=C["red"], width=1), name="Drawdown %"))
    return base_layout(fig, height)


def returns_hist(r: pd.Series, height: int = 220) -> go.Figure:
    fig = go.Figure(go.Histogram(x=r * 100, nbinsx=60, marker_color=C["blue"], name="Daily return %"))
    return base_layout(fig, height)
