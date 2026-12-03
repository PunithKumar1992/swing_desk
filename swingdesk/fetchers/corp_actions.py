"""Corporate-action adjustment (splits, bonus, consolidation).

Sources, in order of trust:
1. NSE corporate-actions feed: "Bonus a:b" -> factor b/(a+b); face-value split "From Rs 10 To Rs 2" -> 2/10;
   consolidation "From Rs 1 To Rs 10" -> 10. Cached per month in data/raw/corp_actions.
2. PREV_CLOSE method (blueprint): ratio = PREV_CLOSE_today / CLOSE_yesterday, kept only for large ratios on
   normal days. NSE's sec_bhavdata_full does NOT adjust PREV_CLOSE on ex-dates, so this rarely fires there.
3. Gap fallback for months the feed could not be fetched: a gap that matches a standard split/bonus ratio within 4%.
Days where many stocks disagree at once are skipped: that signals a missed special session, not an action.
Adjusted price for an earlier date = raw price * product of factors dated after it; volume is divided by the
same product so a split never looks like a volume surge.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from ..core import config
from .net import NotPublished, client, raw_path

log = logging.getLogger("swingdesk.adjust")

CA_URL = "https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date={a}&to_date={b}"
STD_FACTORS = sorted({1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10, 2 / 3, 3 / 4, 4 / 5, 2 / 5, 1 / 6, 1 / 20, 1 / 25, 1 / 50})
BONUS_RE = re.compile(r"BONUS\s*(\d+)\s*:\s*(\d+)")
FV_RE = re.compile(r"(SPLIT|SUB-?DIVISION|CONSOLIDATION).*?(?:RS|RE)\.?\s*([\d.]+).*?TO\s*(?:RS|RE)\.?\s*([\d.]+)")


def parse_subject(subject: str) -> float | None:
    """Price factor for a corporate-action subject line (None when the share count does not change)."""
    s = (subject or "").upper().replace(",", " ")
    f, hit = 1.0, False
    for a, b in BONUS_RE.findall(s):
        a, b = int(a), int(b)
        if a > 0 and b > 0:
            f *= b / (a + b)
            hit = True
    m = FV_RE.search(s)
    if m:
        old, new = float(m.group(2).rstrip(".")), float(m.group(3).rstrip("."))
        if old > 0 and new > 0 and old != new:
            f *= new / old
            hit = True
    return f if hit and 0.01 < f < 100 and abs(f - 1) > 0.005 else None


def fetch_feed(start: date, end: date) -> tuple[pd.DataFrame, set[str]]:
    """Bonus / split / consolidation events between start and end. Returns (events, months that failed)."""
    rows, failed = [], set()
    for m in pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M"):
        a, b = m.start_time.date(), min(m.end_time.date(), end)
        cache = raw_path("corp_actions", f"{m.strftime('%Y%m')}.json")
        closed = (date.today() - b).days > 7  # closed months never change
        recent = cache.exists() and (pd.Timestamp.now() - pd.Timestamp(cache.stat().st_mtime, unit="s")).days < 1
        if cache.exists() and (closed or recent):
            data = json.loads(cache.read_text(encoding="utf-8"))
        else:
            try:
                body = client().get(CA_URL.format(a=a.strftime("%d-%m-%Y"), b=b.strftime("%d-%m-%Y")), needs_cookies=True)
                data = json.loads(body)
                cache.write_text(json.dumps(data), encoding="utf-8")
            except (NotPublished, ConnectionError, ValueError) as e:
                log.warning("corporate actions %s unavailable: %s", m, e)
                failed.add(m.strftime("%Y-%m"))
                continue
        for r in data or []:
            f = parse_subject(r.get("subject", ""))
            ex = pd.to_datetime(r.get("exDate"), format="%d-%b-%Y", errors="coerce")
            if f and pd.notna(ex):
                rows.append({"symbol": str(r.get("symbol", "")).strip(), "ex_date": ex, "factor": f, "subject": r.get("subject")})
    df = pd.DataFrame(rows, columns=["symbol", "ex_date", "factor", "subject"])
    return df.drop_duplicates(["symbol", "ex_date", "subject"]), failed


def mass_dates(con: duckdb.DuckDBPyConnection, share: float = 0.2) -> list:
    """Dates where many symbols' PREV_CLOSE disagrees with the last loaded close: a session is missing before them."""
    return [r[0] for r in con.execute(f"""
        WITH p AS (SELECT date, prev_close, lag(close) OVER (PARTITION BY symbol ORDER BY date) y FROM prices_raw)
        SELECT date FROM p WHERE y > 0 GROUP BY date
        HAVING avg(CASE WHEN abs(prev_close / y - 1) > 0.005 THEN 1.0 ELSE 0.0 END) > {share} ORDER BY date""").fetchall()]


def _dedupe(ev: pd.DataFrame) -> pd.DataFrame:
    """One event per symbol within 5 days; the NSE feed wins over price-based detection."""
    ev = ev.assign(prio=ev["source"].map({"nse": 0, "prev_close": 1, "gap": 2})).sort_values(["symbol", "prio", "date"])
    keep = []
    for _, g in ev.groupby("symbol", sort=False):
        taken: list = []
        for r in g.itertuples():
            if all(abs((r.date - t).days) > 5 for t in taken):
                taken.append(r.date)
                keep.append(r.Index)
    return ev.loc[keep].drop(columns="prio")


def detect(con: duckdb.DuckDBPyConnection) -> int:
    """Rebuild automatic factors and merge manual overrides. Returns the number of active events."""
    lo = float(config.get("adjustments.min_factor", 0.05))
    hi = float(config.get("adjustments.max_factor", 20))
    big = float(config.get("adjustments.min_prevclose_move", 0.25))
    use_feed = bool(config.get("adjustments.use_nse_feed", True))
    con.execute("DELETE FROM adj_factors WHERE source <> 'manual'")
    rng = con.execute("SELECT min(date), max(date) FROM prices_raw").fetchall()[0]
    if rng[0] is None:
        return 0
    skip = set(pd.to_datetime(mass_dates(con)))
    events = []

    failed: set[str] = set()
    if use_feed:
        feed, failed = fetch_feed(rng[0], rng[1])
        if not feed.empty:
            px = con.execute("SELECT symbol, date AS d FROM prices_raw WHERE list_contains(?, symbol)",
                             [sorted(feed["symbol"].unique())]).df().sort_values("d")
            fe = feed.sort_values("ex_date")
            m = pd.merge_asof(fe, px, left_on="ex_date", right_on="d", by="symbol", direction="forward",
                              tolerance=pd.Timedelta(days=10)).dropna(subset=["d"])
            m = m[m["d"] > pd.Timestamp(rng[0])]  # an ex-date before our history needs no adjustment
            events.append(pd.DataFrame({"symbol": m["symbol"], "date": m["d"], "factor": m["factor"], "source": "nse"}))

    p = con.execute("""
        WITH cal AS (SELECT date, row_number() OVER (ORDER BY date) di FROM (SELECT DISTINCT date FROM prices_raw))
        SELECT r.symbol, r.date, r.prev_close, r.open, r.close, r.series, cal.di,
               lag(r.close) OVER w AS y_close, lag(r.series) OVER w AS y_series, lag(cal.di) OVER w AS y_di
        FROM prices_raw r JOIN cal USING (date) WINDOW w AS (PARTITION BY r.symbol ORDER BY r.date)""").df()
    p = p[(p["y_close"] > 0) & (p["series"] == p["y_series"]) & (p["di"] - p["y_di"] == 1) & ~p["date"].isin(skip)]
    pc = p[(p["prev_close"] > 0) & ((p["prev_close"] / p["y_close"] - 1).abs() > big)]
    events.append(pd.DataFrame({"symbol": pc["symbol"], "date": pc["date"], "factor": pc["prev_close"] / pc["y_close"],
                                "source": "prev_close"}))
    if failed or not use_feed:
        q = p[p["date"].dt.strftime("%Y-%m").isin(failed)] if use_feed else p
        q = q[(q["open"] / q["y_close"] < 0.62) & (q["close"] / q["y_close"] < 0.65)].copy()
        if not q.empty:
            arr = np.array(STD_FACTORS)
            r = (q["close"] / q["y_close"]).to_numpy()
            q["factor"] = arr[np.abs(np.log(r[:, None] / arr)).argmin(axis=1)]
            q = q[np.abs(np.log(q["close"] / q["y_close"] / q["factor"])) < 0.04]
            events.append(pd.DataFrame({"symbol": q["symbol"], "date": q["date"], "factor": q["factor"], "source": "gap"}))

    events = [e for e in events if not e.empty]
    if events:
        ev = _dedupe(pd.concat(events, ignore_index=True))
        ev["status"] = np.where((ev["factor"] < lo) | (ev["factor"] > hi), "review", "active")
        con.register("_ev", ev[["symbol", "date", "factor", "source", "status"]])
        con.execute("INSERT INTO adj_factors BY NAME SELECT * FROM _ev")
        con.unregister("_ev")

    ov_path = config.path("adj_overrides")  # manual overrides win on the same symbol/date
    if ov_path.exists():
        ov = pd.read_csv(ov_path, parse_dates=["date"])
        if not ov.empty:
            ov = ov[["symbol", "date", "factor"]].assign(source="manual", status="active")
            con.register("_ov", ov)
            con.execute("DELETE FROM adj_factors USING _ov WHERE adj_factors.symbol=_ov.symbol AND adj_factors.date=_ov.date")
            con.execute("INSERT INTO adj_factors BY NAME SELECT * FROM _ov")
            con.unregister("_ov")
    else:
        ov_path.write_text("symbol,date,factor\n", encoding="utf-8")
    n = con.execute("SELECT count(*) FROM adj_factors WHERE status='active'").fetchall()[0][0]
    rv = con.execute("SELECT count(*) FROM adj_factors WHERE status='review'").fetchall()[0][0]
    if rv:
        log.warning("%d adjustment factors outside %.2f-%.0f held for manual review", rv, lo, hi)
    if failed:
        log.warning("corporate-action feed missing for %s; used gap matching there", sorted(failed))
    return int(n)


def build_adjusted(con: duckdb.DuckDBPyConnection) -> int:
    """Rebuild prices_adj from prices_raw and active factors (cumulative product of later factors)."""
    con.execute("DELETE FROM prices_adj")
    con.execute("""
        INSERT INTO prices_adj BY NAME
        WITH f AS (SELECT symbol, date, exp(sum(ln(factor))) AS factor
                   FROM adj_factors WHERE status = 'active' AND factor > 0 GROUP BY symbol, date),
        j AS (
            SELECT r.*, coalesce(f.factor, 1.0) AS factor FROM prices_raw r
            LEFT JOIN f ON f.symbol = r.symbol AND f.date = r.date),
        m AS (
            SELECT *, coalesce(exp(sum(ln(factor)) OVER (PARTITION BY symbol ORDER BY date DESC
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)), 1.0) AS mult
            FROM j)
        SELECT symbol, date, open * mult AS o, high * mult AS h, low * mult AS l, close * mult AS c,
               volume / mult AS v, turnover, trades, deliv_pct, deliv_qty / mult AS deliv_qty,
               lag(close * mult) OVER (PARTITION BY symbol ORDER BY date) AS prev_c
        FROM m""")
    return int(con.execute("SELECT count(*) FROM prices_adj").fetchall()[0][0])


def cross_check(con: duckdb.DuckDBPyConnection, sample: int = 50, tol_pct: float = 2.0) -> pd.DataFrame:
    """Compare adjusted closes for symbols with events against yfinance auto-adjusted closes."""
    syms = [r[0] for r in con.execute(
        "SELECT DISTINCT symbol FROM adj_factors WHERE status='active' LIMIT ?", [sample]).fetchall()]
    if not syms:
        return pd.DataFrame()
    try:
        import yfinance as yf

        from .net import yf_session
        sess = yf_session()
        hist = yf.download([s + ".NS" for s in syms], period="5y", auto_adjust=True, progress=False,
                           group_by="ticker", threads=True, **({"session": sess} if sess else {}))
    except Exception as e:  # noqa: BLE001
        log.warning("cross-check skipped: %s", e)
        return pd.DataFrame()
    out = []
    for s in syms:
        try:
            y = hist[s + ".NS"]["Close"].dropna()
        except KeyError:
            continue
        mine = con.execute("SELECT date, c FROM prices_adj WHERE symbol=? ORDER BY date", [s]).df().set_index("date")["c"]
        j = pd.concat([mine, y.rename("y")], axis=1, join="inner").dropna()
        if j.empty:
            continue
        # yfinance also adjusts dividends, so compare the day-to-day shape, not the level
        scale = j["y"].iloc[-1] / j["c"].iloc[-1]
        diff = (j["c"] * scale / j["y"] - 1).abs() * 100
        bad = diff[diff > tol_pct]
        if not bad.empty:
            out.append({"symbol": s, "days_off": len(bad), "max_diff_pct": round(bad.max(), 2)})
    return pd.DataFrame(out)
