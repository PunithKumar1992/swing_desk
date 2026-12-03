"""Plotly charts in the terminal style: black background, dark grid, green/red candles."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .theme import C, QUAD_COLOR, STATE_COLOR

FONT = "Inter, Segoe UI, sans-serif"
MONO = "JetBrains Mono, Consolas, monospace"
CONFIG = {"displaylogo": False, "scrollZoom": True,
          "modeBarButtonsToAdd": ["drawline", "drawrect", "eraseshape"],
          "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def base_layout(fig: go.Figure, height: int = 360, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        margin=dict(l=4, r=4, t=10, b=4), font=dict(family=FONT, size=11.5, color=C["grey"]),
        showlegend=legend, legend=dict(orientation="h", y=1.02, x=0, font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified", hoverlabel=dict(bgcolor="#161E2E", bordercolor="#2A3550", font=dict(family=MONO, size=11.5, color=C["text"])),
        dragmode="pan", newshape=dict(line=dict(color=C["yellow"], width=1)),
        xaxis_rangeslider_visible=False,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.04)", zeroline=False, showspikes=True, spikecolor="#3A4760", spikethickness=1,
                     spikedash="dot", spikemode="across", linecolor="rgba(0,0,0,0)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", zeroline=False, side="right", linecolor="rgba(0,0,0,0)", tickfont=dict(family=MONO))
    return fig


def _rangebreaks(dates: pd.Series) -> list:
    """Hide weekends and missing sessions so candles sit next to each other."""
    d = pd.to_datetime(dates)
    if d.empty:
        return []
    allb = pd.bdate_range(d.min(), d.max())
    missing = allb.difference(pd.DatetimeIndex(d))
    return [dict(bounds=["sat", "mon"]), dict(values=[x.strftime("%Y-%m-%d") for x in missing])]


def stock_chart(df: pd.DataFrame, show_emas: bool = True, cloud: bool = True, pivot: float | None = None,
                stop: float | None = None, earnings: list | None = None, height: int = 640) -> go.Figure:
    """Candles + MAs + extension cloud + pivot/stop, volume, RS line, delivery % and rvol panels."""
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.012, row_heights=[0.58, 0.14, 0.14, 0.14])
    x = df["date"]
    if cloud and "composite" in df:
        above = df["c"] > df["sma50"]
        comp = df["composite"].fillna(0)
        cols = np.select([comp >= 2.5, comp >= 1.8, comp >= 1.0], [C["red"], C["orange"], C["yellow"]], "#666666")
        fig.add_trace(go.Bar(x=x[above], y=(df["c"] - df["sma50"])[above], base=df["sma50"][above],
                             marker=dict(color=list(cols[above.to_numpy()]), line=dict(width=0)), opacity=0.22,
                             hoverinfo="skip", name="ext cloud", showlegend=False), 1, 1)
    fig.add_trace(go.Candlestick(x=x, open=df["o"], high=df["h"], low=df["l"], close=df["c"], name="price",
                                 increasing=dict(line=dict(color=C["green"], width=1), fillcolor=C["green"]),
                                 decreasing=dict(line=dict(color=C["red"], width=1), fillcolor=C["red"]),
                                 whiskerwidth=0), 1, 1)
    if show_emas:
        for col, color, w, dash in (("ema10", C["blue"], 1, "solid"), ("ema21", C["amber"], 1.3, "solid"),
                                    ("sma50", C["white"], 1.2, "solid"), ("sma200", C["grey"], 1.2, "solid")):
            if col in df:
                fig.add_trace(go.Scatter(x=x, y=df[col], mode="lines", name=col.upper(), line=dict(color=color, width=w, dash=dash),
                                         hovertemplate="%{y:,.2f}"), 1, 1)
    for lvl, color, label, dash in ((pivot, C["yellow"], "PIVOT", "dash"), (stop, C["red"], "STOP", "dot")):
        if lvl and not pd.isna(lvl):
            fig.add_hline(y=lvl, line=dict(color=color, width=1, dash=dash), row=1, col=1,
                          annotation=dict(text=f"{label} {lvl:,.2f}", font=dict(color=color, size=10.5), bgcolor="#0B0F17"),
                          annotation_position="top left")
    for e in earnings or []:
        fig.add_vline(x=pd.Timestamp(e), line=dict(color="#7d5cff", width=1, dash="dot"), row=1, col=1)
    vcol = np.where(df["c"] >= df["o"], C["dim_green"], C["dim_red"])
    fig.add_trace(go.Bar(x=x, y=df["v"], marker=dict(color=list(vcol), line=dict(width=0)), name="volume",
                         hovertemplate="%{y:,.0f}"), 2, 1)
    if "vol_sma50" in df:
        fig.add_trace(go.Scatter(x=x, y=df["vol_sma50"], mode="lines", line=dict(color=C["amber"], width=1), name="vol 50"), 2, 1)
    if "rs_line" in df and df["rs_line"].notna().any():
        fig.add_trace(go.Scatter(x=x, y=df["rs_line"], mode="lines", line=dict(color="#4fc3f7", width=1.2), name="RS line"), 3, 1)
        hi = df["rs_line_high_flag"].fillna(False).astype(bool)
        fig.add_trace(go.Scatter(x=x[hi], y=df["rs_line"][hi], mode="markers", marker=dict(color=C["yellow"], size=4),
                                 name="RS new high"), 3, 1)
    fig.add_trace(go.Bar(x=x, y=df["deliv_pct"], marker=dict(color="#2B4C7E", line=dict(width=0)), name="deliv %",
                         hovertemplate="%{y:.1f}%"), 4, 1)
    if "rvol" in df:
        fig.add_trace(go.Scatter(x=x, y=df["rvol"] * 20, mode="lines", line=dict(color=C["orange"], width=1),
                                 name="rvol x20", customdata=df["rvol"], hovertemplate="rvol %{customdata:.2f}"), 4, 1)
    base_layout(fig, height)
    fig.update_xaxes(rangebreaks=_rangebreaks(x))
    for r, t in ((2, "VOL"), (3, "RS"), (4, "DLV% / RVOL")):
        fig.update_yaxes(title=dict(text=t, font=dict(size=9, color=C["grey"])), row=r, col=1)
    fig.update_layout(bargap=0.15)
    return fig


def line_chart(df: pd.DataFrame, x: str, ys: dict[str, str], height: int = 260, area: str | None = None,
               bands: pd.DataFrame | None = None, legend: bool = True, ytitle: str | None = None) -> go.Figure:
    fig = go.Figure()
    for col, color in ys.items():
        if col not in df:
            continue
        fig.add_trace(go.Scatter(x=df[x], y=df[col], mode="lines", name=col.upper(), line=dict(color=color, width=1.4),
                                 fill="tozeroy" if col == area else None,
                                 fillcolor="rgba(245,165,36,0.10)" if col == area else None))
    if bands is not None and not bands.empty:
        # regime colour strip along the bottom
        fig.add_trace(go.Bar(x=bands["date"], y=[1] * len(bands), marker=dict(color=[STATE_COLOR.get(s, C["grey"]) for s in bands["state"]],
                             line=dict(width=0)), yaxis="y2", opacity=0.55, hovertext=bands["state"], hoverinfo="text", name="regime",
                             showlegend=False))
        fig.update_layout(yaxis2=dict(domain=[0, 0.05], visible=False, range=[0, 1]), yaxis=dict(domain=[0.08, 1]), bargap=0)
    base_layout(fig, height, legend)
    if ytitle:
        fig.update_yaxes(title=dict(text=ytitle, font=dict(size=9, color=C["grey"])))
    return fig


def rrg(df: pd.DataFrame, trails: pd.DataFrame | None = None, height: int = 460, highlight: str | None = None) -> go.Figure:
    """Rotation map: RS-Ratio (x) vs RS-Momentum (y) with dark quadrant shading and 5-point trails."""
    fig = go.Figure()
    if df.empty:
        return base_layout(fig, height)
    xr = max(4.0, float((df["rs_ratio"] - 100).abs().max() * 1.25))
    yr = max(3.0, float((df["rs_momentum"] - 100).abs().max() * 1.25))
    if trails is not None and not trails.empty:
        xr = max(xr, float((trails["rs_ratio"] - 100).abs().max() * 1.1))
        yr = max(yr, float((trails["rs_momentum"] - 100).abs().max() * 1.1))
    for (x0, x1, y0, y1, col, name) in ((100, 100 + xr, 100, 100 + yr, "rgba(61,220,106,0.07)", "LEADING"),
                                         (100, 100 + xr, 100 - yr, 100, "rgba(255,214,10,0.06)", "WEAKENING"),
                                         (100 - xr, 100, 100 - yr, 100, "rgba(255,77,77,0.07)", "LAGGING"),
                                         (100 - xr, 100, 100, 100 + yr, "rgba(255,255,255,0.04)", "IMPROVING")):
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=col, line=dict(width=0), layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=y1 if y1 > 100 else y0, text=name, showarrow=False,
                           font=dict(size=10, color="#5C667A"), yshift=-10 if y1 > 100 else 10)
    fig.add_hline(y=100, line=dict(color="#2A3550", width=1))
    fig.add_vline(x=100, line=dict(color="#2A3550", width=1))
    if trails is not None and not trails.empty:
        for sec, t in trails.groupby("sector"):
            t = t.sort_values("date")
            col = QUAD_COLOR.get(df.loc[df["sector"] == sec, "quadrant"].iloc[0] if (df["sector"] == sec).any() else "", C["grey"])
            fig.add_trace(go.Scatter(x=t["rs_ratio"], y=t["rs_momentum"], mode="lines+markers", line=dict(color=col, width=1),
                                     marker=dict(size=3, color=col), opacity=0.45 if sec != highlight else 0.95,
                                     hoverinfo="skip", showlegend=False))
    colors = [QUAD_COLOR.get(q, C["grey"]) for q in df["quadrant"]]
    sizes = [14 if s == highlight else 9 for s in df["sector"]]
    fig.add_trace(go.Scatter(x=df["rs_ratio"], y=df["rs_momentum"], mode="markers+text", text=df["sector"],
                             textposition="top center", textfont=dict(size=10.5, color=C["text"]),
                             marker=dict(size=sizes, color=colors, line=dict(color="#0B0F17", width=1.5)),
                             customdata=np.stack([df["quadrant"].fillna(""), df["ret_21d"].fillna(0)], axis=1),
                             hovertemplate="<b>%{text}</b><br>RS-Ratio %{x:.2f}<br>RS-Mom %{y:.2f}<br>%{customdata[0]}<br>21D %{customdata[1]:.1f}%<extra></extra>",
                             showlegend=False))
    base_layout(fig, height)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title=dict(text="RS-RATIO", font=dict(size=10, color=C["amber"])), range=[100 - xr, 100 + xr], showspikes=False)
    fig.update_yaxes(title=dict(text="RS-MOMENTUM", font=dict(size=10, color=C["amber"])), range=[100 - yr, 100 + yr], side="left", showspikes=False)
    return fig


def bars(df: pd.DataFrame, x: str, y: str, height: int = 220, color_by_sign: bool = True, color: str | None = None,
         horizontal: bool = False) -> go.Figure:
    vals = df[y]
    cols = [C["green"] if v >= 0 else C["red"] for v in vals] if color_by_sign else (color or C["amber"])
    tr = go.Bar(y=df[x], x=vals, orientation="h", marker=dict(color=cols)) if horizontal else go.Bar(x=df[x], y=vals, marker=dict(color=cols))
    fig = go.Figure(tr)
    base_layout(fig, height)
    if horizontal:
        fig.update_yaxes(side="left", autorange="reversed")
    return fig


def histogram(values: pd.Series, height: int = 220, nbins: int = 30, color: str = C["amber"]) -> go.Figure:
    fig = go.Figure(go.Histogram(x=values, nbinsx=nbins, marker=dict(color=color, line=dict(color="#0B0F17", width=1))))
    base_layout(fig, height)
    fig.add_vline(x=0, line=dict(color=C["grey"], width=1, dash="dot"))
    return fig


def stacked_counts(df: pd.DataFrame, height: int = 220) -> go.Figure:
    """Hits per screener over time (df: date, screen_id, n)."""
    fig = go.Figure()
    palette = [C["amber"], C["green"], "#4fc3f7", C["yellow"], C["orange"], "#b388ff", C["red"], "#80cbc4",
               "#f48fb1", "#aed581", "#ffcc80", "#90a4ae", "#ce93d8"]
    for k, (sid, g) in enumerate(df.groupby("screen_id")):
        fig.add_trace(go.Bar(x=g["date"], y=g["n"], name=sid, marker=dict(color=palette[k % len(palette)], line=dict(width=0))))
    base_layout(fig, height, legend=True)
    fig.update_layout(barmode="stack", bargap=0.05)
    return fig
