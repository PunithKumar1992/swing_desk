"""Scan Board charts ported from the earlier Swing Desk app: lightweight-charts trade chart with entry / stop / targets,
pattern drawings, market structure (swings, trendlines, zones, FVG) and market-cycle phase bands; TradingView embed."""
import json

import pandas as pd
import streamlit as st
GREEN, RED, BLUE, AMBER, MUTED = "#22c55e", "#ef4444", "#3b82f6", "#f59e0b", "#94a3b8"



def tv_symbol(symbol, exchange="NSE"):
    s = symbol.upper().replace("&", "_").replace("-", "_")
    return f"{exchange}:{s}"


CHART_SIZES = {"M": 600, "L": 760, "XL": 920}


def chart_size_picker(key="chart_size"):
    """Shared S/M/L chart-height control; remembers the choice for the session."""
    size = st.segmented_control("Chart size", list(CHART_SIZES), default=st.session_state.get("_chart_size", "L"),
                                key=key) or "L"
    st.session_state["_chart_size"] = size
    return CHART_SIZES[size]


def tradingview_chart(symbol, exchange="BSE", interval="D", height=760, theme="dark", studies=None):
    """TradingView free Advanced Chart widget. It fills the whole iframe and resizes with the page width."""
    cfg = {
        "autosize": True, "symbol": tv_symbol(symbol, exchange), "interval": interval,
        "timezone": "Asia/Kolkata", "theme": theme, "style": "1", "locale": "en", "withdateranges": True,
        "allow_symbol_change": True, "hide_side_toolbar": False, "details": False, "calendar": False,
        "studies": studies or ["STD;SMA", "STD;RSI", "Volume@tv-basicstudies"],
        "support_host": "https://www.tradingview.com",
    }
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<style>html,body{{margin:0;padding:0;height:100%;width:100%;overflow:hidden;background:#0b1220}}
.tradingview-widget-container,.tradingview-widget-container__widget{{height:100%;width:100%}}</style></head>
<body><div class="tradingview-widget-container"><div class="tradingview-widget-container__widget"></div>
<script type="text/javascript" src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js"
 async>{json.dumps(cfg)}</script></div></body></html>"""
    st.iframe(html, height=height)
    url = f"https://www.tradingview.com/chart/?symbol={tv_symbol(symbol, 'NSE')}"
    st.caption(f"Embedded TradingView chart: {exchange}:{symbol}. Its price can differ from SwingDesk's stored NSE end-of-day data. "
               f"[Open NSE:{symbol} full-screen on TradingView ↗]({url})")


# ------------------------------------------------------------------ TradingView Lightweight Charts (levels)
_LWC_PATH = __import__("pathlib").Path(__file__).parent / "vendor" / "lightweight-charts.standalone.production.js"
_LWC_CDN = "https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"


@st.cache_resource
def _lwc_script():
    if _LWC_PATH.exists():
        return "<script>" + _LWC_PATH.read_text(encoding="utf-8") + "</script>"
    return f'<script src="{_LWC_CDN}"></script>'


def _series(s: pd.Series):
    s = s.dropna()
    return [{"time": t.strftime("%Y-%m-%d"), "value": round(float(v), 2)} for t, v in s.items()]


def _pattern_lines(extra, start):
    """Pattern geometry from a detector -> line series (dates sorted & unique, clipped to the chart window)."""
    out = []
    for ln in extra.get("lines", []):
        pts = {}
        for t, p in ln["pts"]:
            if t >= start:
                pts[t] = p
        if len(pts) >= 2:
            out.append({"name": ln.get("label") or "Pattern", "color": ln.get("color", "#7dd3fc"),
                        "width": 2, "dash": bool(ln.get("dash")),
                        "data": [{"time": t, "value": round(float(p), 2)} for t, p in sorted(pts.items())]})
    return out


def _fallback_setup_drawing(d, setup):
    """Give signals without stored detector geometry a visible, relevant price drawing."""
    name = str(setup or "")
    if d.empty:
        return [], []
    boxes, lines = [], []
    n = len(d)
    end = n - 1
    dates = [t.strftime("%Y-%m-%d") for t in d.index]

    def box(start, stop, color="#fbbf24"):
        w = d.iloc[start:stop + 1]
        if w.empty:
            return
        boxes.append({"from": dates[start], "to": dates[stop], "low": float(w["Low"].min()),
                      "high": float(w["High"].max()), "color": color})

    def level(start, price, color="#7dd3fc"):
        lines.append({"name": "", "color": color, "width": 2, "dash": True,
                      "data": [{"time": dates[start], "value": round(float(price), 2)},
                               {"time": dates[end], "value": round(float(price), 2)}]})

    if name == "Bullish Engulfing":
        box(max(0, end - 1), end)
    elif name in {"Morning Star", "Three White Soldiers"}:
        box(max(0, end - 2), end)
    elif name in {"Hammer", "Piercing Line", "Bullish Harami", "Bullish Marubozu", "Dragonfly Doji",
                  "Open = Low", "RSI Oversold Reversal", "Stochastic Bullish Cross"}:
        box(end, end)
    elif "Breakout" in name or name in {"Weekly High Breakout", "Monthly High Breakout", "3-Month High Breakout",
                                        "Multi-Year High Breakout"}:
        lookback = 5 if "Weekly" in name else 21 if "Monthly" in name else 63 if "3-Month" in name else \
                   min(252, n - 1) if "52W" in name or "52-week" in name else n - 1
        start = max(0, n - lookback - 1)
        highs = d["High"].iloc[start:end]
        if not highs.empty:
            pos = start + int(highs.to_numpy().argmax())
            level(pos, d["High"].iloc[pos], "#38bdf8")
            box(max(start, end - min(4, end)), end, "#38bdf8")
    elif "DMA" in name or "EMA" in name or name == "Golden Cross":
        columns = [col for col in ("SMA20", "SMA50", "SMA200", "EMA9", "EMA21") if col in d]
        selected = (["SMA20"] if "20 DMA" in name else ["SMA50"] if "50 DMA" in name else
                    ["SMA200"] if "200 DMA" in name else ["EMA9", "EMA21"] if "EMA 9/21" in name else
                    ["SMA50", "SMA200"] if name == "Golden Cross" else [])
        selected = [col for col in selected if col in columns]
        for col in selected:
            s = d[col].dropna().iloc[-min(60, len(d[col].dropna())):]
            lines.append({"name": "", "color": "#a78bfa" if "EMA" in col else "#38bdf8", "width": 2,
                          "dash": False, "data": [{"time": t.strftime("%Y-%m-%d"), "value": round(float(p), 2)}
                                                   for t, p in s.items()]})
        box(end, end)
    elif "Momentum" in name or name in {"RSI Crossed 60", "MACD Bullish Crossover", "MACD Zero-Line Cross",
                                        "ADX Trend Strength"}:
        box(end, end, "#38bdf8")
        start = max(0, n - 21)
        level(start, d["High"].iloc[start:end].max() if end > start else d["High"].iloc[end], "#38bdf8")
    else:
        start = max(0, end - 9)
        box(start, end)
        level(start, d["High"].iloc[start:end + 1].max(), "#38bdf8")
    return lines, boxes


def levels_chart(d: pd.DataFrame, plan: dict | None = None, setup: dict | None = None, height=760, bars=180,
                 title="", mode="trade", overlay: dict | None = None):
    """TradingView Lightweight Charts candlestick chart. Fully responsive (autoSize).
    mode="trade":   moving averages + entry/stop/T1/T2/T3 lines + pattern markers.
    mode="pattern": plain candles + volume + detector geometry, with no chart labels.
    mode="structure": plain candles + volume + trendlines, zones, FVG and BOS/CHoCH.
    mode="cycle": plain candles + volume + trendlines and estimated market-cycle phase bands.
    mode="custom": candles + volume + the caller's `overlay` (lines / boxes / labels / markers) + plan levels."""
    v = d.iloc[-500:]
    candles = [{"time": t.strftime("%Y-%m-%d"), "open": round(r.Open, 2), "high": round(r.High, 2),
                "low": round(r.Low, 2), "close": round(r.Close, 2)} for t, r in v.iterrows()]
    vol = [{"time": t.strftime("%Y-%m-%d"), "value": float(r.Volume),
            "color": "rgba(34,197,94,.45)" if r.Close >= r.Open else "rgba(239,68,68,.45)"} for t, r in v.iterrows()]
    extra = (setup or {}).get("extra", {})
    markers = []
    boxes = []
    if mode == "custom":
        ov = overlay or {}
        lines, boxes, labels, markers = list(ov.get("lines", [])), list(ov.get("boxes", [])), list(ov.get("labels", [])),             list(ov.get("markers", []))
        zones = []
        level_spec = (("ENTRY", "Entry", BLUE, 0), ("STOP", "Stop", RED, 0), ("T1 2R", "T1 (2R)", "#4ade80", 2),
                      ("T2 3R", "T2 (3R)", GREEN, 2), ("T3", "T3 (Measured)", "#16a34a", 2))
    elif mode == "pattern":
        lines = _pattern_lines(extra, candles[0]["time"])
        if (setup or {}).get("setup") == "VCP":
            pivots = []
            contractions = extra.get("contractions", [])
            if not contractions and not extra.get("lines"):
                from swingdesk.scanboard.patterns import zigzag
                w = v.iloc[-bars:]
                swings = zigzag(w["High"].to_numpy(), w["Low"].to_numpy(), 0.035)
                prior_highs = [p for p in swings[:-1] if p.kind == "H"]
                if not prior_highs:
                    prior_highs = [p for p in swings if p.kind == "H"]
                if prior_highs:
                    peak = max(prior_highs, key=lambda p: p.price)
                    swings = [p for p in swings if p.i >= peak.i]
                    pivots.extend((w.index[p.i].strftime("%Y-%m-%d"), p.price) for p in swings)
            for contraction in contractions:
                pivots.extend(((contraction["hi_date"], contraction["hi"]),
                               (contraction["lo_date"], contraction["lo"])))
            pivots = [(t, p) for t, p in pivots if t >= candles[0]["time"]]
            if pivots:
                lines.append({"name": "", "color": "#a3e635", "width": 2, "dash": False,
                              "data": [{"time": t, "value": round(float(p), 2)} for t, p in pivots]})
                markers.extend([{"time": t, "position": "aboveBar" if i % 2 == 0 else "belowBar",
                                 "shape": "circle", "color": "#a3e635"} for i, (t, _) in enumerate(pivots)])
        for box in extra.get("boxes", []):
            boxes.append({"from": box["from"], "to": box["to"], "low": box["low"], "high": box["high"],
                          "color": box.get("color", "#fbbf24")})
        if not lines and not boxes:
            lines, boxes = _fallback_setup_drawing(v.iloc[-bars:], (setup or {}).get("setup"))
        zones = []
        level_spec = ()
    elif mode == "structure":
        from swingdesk.scanboard.market_structure import chart_overlays
        overlays = chart_overlays(v, bars)
        lines = overlays["lines"]
        zones = overlays["zones"]
        markers = [m for m in overlays["markers"] if m.get("text") in ("BOS", "CHoCH")]
        boxes = zones
        labels = [{"time": line["data"][0]["time"], "price": line["data"][0]["value"],
                   "text": "High trendline" if "High Trendline" in line["name"] else "Low trendline",
                   "color": line["color"]}
                  for line in lines if "Trendline" in line.get("name", "") and line.get("data")]
        level_spec = ()
    elif mode == "cycle":
        from swingdesk.scanboard.market_structure import chart_overlays, market_cycle_zones
        overlays = chart_overlays(v, bars)
        lines = [line for line in overlays["lines"] if "Trendline" in line.get("name", "")]
        zones = []
        boxes = market_cycle_zones(v, bars)
        labels = [{"time": line["data"][0]["time"], "price": line["data"][0]["value"],
                   "text": "High trendline" if "High Trendline" in line["name"] else "Low trendline",
                   "color": line["color"]}
                  for line in lines if line.get("data")]
        level_spec = ()
    else:
        zones = []
        boxes = []
        labels = []
        lines = [{"name": n, "color": c, "width": w, "dash": False, "data": _series(v[n])}
                 for n, c, w in (("EMA21", "#a78bfa", 1), ("SMA50", BLUE, 2), ("SMA200", AMBER, 2)) if n in v]
        level_spec = (("ENTRY", "Entry", BLUE, 0), ("STOP", "Stop", RED, 0), ("T1 2R", "T1 (2R)", "#4ade80", 2),
                      ("T2 3R", "T2 (3R)", GREEN, 2), ("T3", "T3 (Measured)", "#16a34a", 2))
    levels = []
    if plan:
        for title_, key, color, style in level_spec:
            if plan.get(key):
                levels.append({"price": float(plan[key]), "color": color, "style": style, "title": title_})
    for k, c in enumerate(extra.get("contractions", []) if mode == "trade" else [], 1):
        markers.append({"time": c["hi_date"], "position": "aboveBar", "color": AMBER, "shape": "arrowDown",
                        "text": f"C{k}"})
        markers.append({"time": c["lo_date"], "position": "belowBar", "color": AMBER, "shape": "arrowUp",
                        "text": f"-{c['depth']:.1f}%"})
    for label, (t, _p) in zip("ABCD", extra.get("points", []) if mode == "trade" else []):
        markers.append({"time": t, "position": "aboveBar" if label in "AC" else "belowBar", "color": AMBER,
                        "shape": "circle", "text": label})
    markers.sort(key=lambda m: m["time"])
    if mode == "pattern":
        labels = []
    payload = json.dumps({"candles": candles, "volume": vol, "lines": lines, "zones": zones, "boxes": boxes,
                          "labels": labels,
                          "levels": levels, "markers": markers, "mode": mode, "bars": bars, "title": title})
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<style>html,body{{margin:0;height:100%;width:100%;overflow:hidden;background:#0b1220;
font-family:-apple-system,Segoe UI,Roboto,sans-serif}}#c{{position:absolute;inset:0}}
#overlay{{position:absolute;inset:0;width:100%;height:100%;z-index:4;pointer-events:none}}
#lg{{position:absolute;left:12px;top:8px;z-index:5;color:#cbd5e1;font-size:13px;pointer-events:none}}
#lg b{{color:#f8fafc;font-size:15px;margin-right:8px}} .k{{opacity:.6;margin-left:8px}}
.sw{{display:inline-block;width:10px;height:3px;margin:0 4px 2px 10px;vertical-align:middle}}</style>
{_lwc_script()}</head><body><div id="c"></div><canvas id="overlay"></canvas><div id="lg"></div><script>
const D={payload};
const chart=LightweightCharts.createChart(document.getElementById('c'),{{autoSize:true,
 layout:{{background:{{type:'solid',color:'#0b1220'}},textColor:'#cbd5e1',fontSize:12}},
 grid:{{vertLines:{{color:'rgba(148,163,184,.07)'}},horzLines:{{color:'rgba(148,163,184,.07)'}}}},
 rightPriceScale:{{borderColor:'#1e293b',scaleMargins:{{top:0.08,bottom:0.22}}}},
 timeScale:{{borderColor:'#1e293b',rightOffset:8}},crosshair:{{mode:0}}}});
const lvl=D.levels.map(l=>l.price);
const c=chart.addCandlestickSeries({{upColor:'#22c55e',downColor:'#ef4444',borderVisible:false,
 wickUpColor:'#22c55e',wickDownColor:'#ef4444',
 autoscaleInfoProvider:orig=>{{const r=orig();if(!r||!lvl.length)return r;  // keep all trade levels on screen
  r.priceRange.minValue=Math.min(r.priceRange.minValue,...lvl);r.priceRange.maxValue=Math.max(r.priceRange.maxValue,...lvl);return r;}}}});
c.setData(D.candles);
const v=chart.addHistogramSeries({{priceScaleId:'vol',priceFormat:{{type:'volume'}},lastValueVisible:false,priceLineVisible:false}});
chart.priceScale('vol').applyOptions({{scaleMargins:{{top:0.82,bottom:0}}}});
v.setData(D.volume);
for(const l of D.lines){{const s=chart.addLineSeries({{color:l.color,lineWidth:l.width,lineStyle:l.dash?2:0,priceLineVisible:false,
 lastValueVisible:false,crosshairMarkerVisible:false}});s.setData(l.data);}}
for(const p of D.levels){{c.createPriceLine({{price:p.price,color:p.color,lineWidth:2,lineStyle:p.style,
 axisLabelVisible:true,title:p.title+'  '+p.price.toFixed(2)}});}}
if(D.markers.length&&D.mode!=='structure')c.setMarkers(D.markers);
const n=D.candles.length;const fit=()=>chart.timeScale().setVisibleLogicalRange({{from:Math.max(0,n-D.bars),to:n+8}});
const canvas=document.getElementById('overlay'),ctx=canvas.getContext('2d');
function drawBoxes(){{const rect=canvas.getBoundingClientRect(),ratio=window.devicePixelRatio||1;
 canvas.width=Math.max(1,Math.round(rect.width*ratio));canvas.height=Math.max(1,Math.round(rect.height*ratio));
 ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,rect.width,rect.height);
 const tags=[];
 for(const b of D.boxes){{const x1=chart.timeScale().timeToCoordinate(b.from),x2=chart.timeScale().timeToCoordinate(b.to);
  const y1=c.priceToCoordinate(b.high),y2=c.priceToCoordinate(b.low);if(x1===null||x2===null||y1===null||y2===null)continue;
  const left=Math.min(x1,x2),top=Math.min(y1,y2),width=Math.max(6,Math.abs(x2-x1)),height=Math.max(2,Math.abs(y2-y1));
  ctx.globalAlpha=.14;ctx.fillStyle=b.color;ctx.fillRect(left,top,width,height);ctx.globalAlpha=.9;
  ctx.strokeStyle=b.color;ctx.lineWidth=1.5;ctx.setLineDash([]);ctx.strokeRect(left,top,width,height);
  if(b.kind==='phase')tags.push({{x:left+width/2,y:top+8,text:b.name,color:b.color,priority:3,center:true}});
  else if(b.name&&b.name.includes('FVG'))tags.push({{x:left+3,y:top+2,text:b.name.replace(' (filled)',''),color:b.color,priority:1}});}}
 for(const a of D.labels){{const x=chart.timeScale().timeToCoordinate(a.time),y=c.priceToCoordinate(a.price);
  if(x!==null&&y!==null)tags.push({{x:x+5,y:y-14,text:a.text,color:a.color,priority:2}});}}
 if(D.mode==='structure')for(const m of D.markers){{const bar=D.candles.find(b=>b.time===m.time);
  const x=chart.timeScale().timeToCoordinate(m.time),price=bar?((m.position==='aboveBar')?bar.high:bar.low):null;
  const y=price===null?null:c.priceToCoordinate(price);if(x!==null&&y!==null)tags.push({{x:x+5,y:y+(m.position==='aboveBar'?-18:5),
   text:m.text,color:m.color,priority:0}});}}
 tags.sort((a,b)=>a.priority-b.priority);
 const placed=[];ctx.font='11px Segoe UI, sans-serif';
 for(const tag of tags){{const w=ctx.measureText(tag.text).width+8,h=16;
  const rawX=tag.center?tag.x-w/2:tag.x;const x=Math.max(2,Math.min(rawX,chart.timeScale().width()-w-2));let y=tag.y;
  for(const offset of [0,-18,18,-36,36,-54,54,-72,72]){{const cy=Math.max(2,Math.min(rect.height-h-2,y+offset));
   if(!placed.some(p=>x<p.x+p.w+3&&x+w+3>p.x&&cy<p.y+p.h+2&&cy+h+2>p.y)){{y=cy;placed.push({{x,y,w,h}});break;}}}}
  ctx.globalAlpha=.88;ctx.fillStyle='#0b1220';ctx.fillRect(x,y,w,h);ctx.strokeStyle=tag.color;ctx.lineWidth=1;
  ctx.strokeRect(x,y,w,h);ctx.globalAlpha=1;ctx.fillStyle=tag.color;ctx.textBaseline='middle';ctx.fillText(tag.text,x+4,y+h/2);}}
}}
let touched=false;['mousedown','wheel','touchstart'].forEach(ev=>document.addEventListener(ev,()=>{{touched=true;}},{{passive:true}}));
// charts in a hidden tab start at width 0: keep re-fitting the zoom on resize until the user pans/zooms
const refit=()=>{{if(!touched){{fit();}}drawBoxes();}};
new ResizeObserver(()=>{{requestAnimationFrame(refit);setTimeout(refit,80);setTimeout(refit,300);}}).observe(document.getElementById('c'));
new IntersectionObserver(es=>{{if(es.some(e=>e.isIntersecting)){{setTimeout(refit,60);setTimeout(refit,250);}}}}).observe(document.getElementById('c'));
document.addEventListener('visibilitychange',()=>setTimeout(refit,60));
chart.timeScale().subscribeVisibleTimeRangeChange(drawBoxes);chart.timeScale().subscribeSizeChange(drawBoxes);fit();requestAnimationFrame(drawBoxes);
const lg=document.getElementById('lg');
if(D.title==='')lg.style.display='none';
const zoneLegend=[...new Map(D.zones.map(z=>[z.name,z])).values()]
 .map(z=>`<span class="sw" style="background:${{z.color}}"></span>${{z.name}}`).join('');
const swatch=[...new Map(D.lines.filter(l=>l.name).map(l=>[l.name.split(' ')[0],l])).values()]
 .map(l=>`<span class="sw" style="background:${{l.color}}"></span>${{l.name.split(' ')[0]}}`).join('')+zoneLegend;
function show(b){{if(!b){{lg.innerHTML=`<b>${{D.title}}</b>`+swatch;return;}}
 lg.innerHTML=`<b>${{D.title}}</b><span class="k">O</span> ${{b.open}}<span class="k">H</span> ${{b.high}}`+
 `<span class="k">L</span> ${{b.low}}<span class="k">C</span> ${{b.close}}`+swatch;}}
show(D.candles[n-1]);
chart.subscribeCrosshairMove(p=>{{const b=p&&p.seriesData?p.seriesData.get(c):null;show(b||D.candles[n-1]);}});
</script></body></html>"""
    st.iframe(html, height=height)


# ------------------------------------------------------------------ Plotly pro chart
