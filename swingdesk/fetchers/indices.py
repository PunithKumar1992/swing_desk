"""Index levels and India VIX -> index_prices.

Primary: NSE's daily all-indices file (ind_close_all_DDMMYYYY.csv) - same source as the bhavcopy,
includes volume. Fallback / fast history: yfinance (with an OS-trusting TLS session).
"""
from __future__ import annotations

import io
import logging
from datetime import date, timedelta

import duckdb
import pandas as pd

from ..core import config, db
from .net import NotPublished, fetch_cached, yf_session

log = logging.getLogger("swingdesk.indices")


def _spec() -> dict[str, tuple[str, str | None]]:
    out = {}
    for name, v in (config.get("indices") or {}).items():
        if isinstance(v, (list, tuple)):
            out[name] = (v[0], v[1] if len(v) > 1 else None)
        else:  # old style: name -> yfinance ticker
            out[name] = (name, v)
    return out


def fetch_nse_day(con: duckdb.DuckDBPyConnection, d: date) -> int:
    url = config.get("sources.index_close_all").format(ddmmyyyy=d.strftime("%d%m%Y"), yyyymmdd=d.strftime("%Y%m%d"))
    try:
        body = fetch_cached(url, "indices", f"{d:%Y%m%d}.csv")
    except NotPublished:
        return 0
    df = pd.read_csv(io.BytesIO(body))
    df.columns = [c.strip() for c in df.columns]
    df["key"] = df["Index Name"].astype(str).str.strip().str.lower()
    rows = []
    for name, (nse_name, _) in _spec().items():
        r = df[df["key"] == nse_name.lower()]
        if r.empty:
            continue
        r = r.iloc[0]
        num = lambda c: pd.to_numeric(str(r.get(c, "")).replace(",", ""), errors="coerce")  # noqa: E731
        close = num("Closing Index Value")
        rows.append({"index_name": name, "date": pd.Timestamp(d), "open": num("Open Index Value"), "high": num("High Index Value"),
                     "low": num("Low Index Value"), "close": close, "volume": num("Volume")})
    out = pd.DataFrame(rows)
    if out.empty:
        return 0
    for c in ("open", "high", "low"):
        out[c] = out[c].fillna(out["close"])
    return db.replace_rows(con, "index_prices", out, ["index_name", "date"])


def fetch_yf(con: duckdb.DuckDBPyConnection, start: date) -> dict[str, int]:
    """History from yfinance. Returns rows per index (0 = failed)."""
    import yfinance as yf

    sess = yf_session()
    last_eod = con.execute("SELECT max(date) FROM prices_raw").fetchall()[0][0]
    got: dict[str, int] = {}
    for name, (_, tk) in _spec().items():
        got[name] = 0
        if not tk:
            continue
        try:
            kw = {"session": sess} if sess else {}
            h = yf.download(tk, start=start.isoformat(), progress=False, auto_adjust=False, threads=False, **kw)
        except Exception as e:  # noqa: BLE001
            log.warning("index %s (%s) failed: %s", name, tk, e)
            continue
        if h is None or h.empty:
            continue
        if isinstance(h.columns, pd.MultiIndex):
            h.columns = h.columns.get_level_values(0)
        df = pd.DataFrame({
            "index_name": name, "date": pd.to_datetime(h.index).tz_localize(None).normalize(),
            "open": h["Open"].to_numpy(), "high": h["High"].to_numpy(), "low": h["Low"].to_numpy(),
            "close": h["Close"].to_numpy(), "volume": h["Volume"].to_numpy() if "Volume" in h else 0.0,
        }).dropna(subset=["close"])
        if last_eod is not None:  # never store a partial intraday bar beyond the last EOD session
            df = df[df["date"] <= pd.Timestamp(last_eod)]
        got[name] = db.replace_rows(con, "index_prices", df, ["index_name", "date"])
    return got


def fetch(con: duckdb.DuckDBPyConnection, start: date | None = None) -> int:
    """Daily: NSE files for every trading day not yet in index_prices (yfinance only as a last resort)."""
    years = int(config.get("data.history_years", 5))
    if start is None:
        last = con.execute("SELECT max(date) FROM index_prices").fetchall()[0][0]
        start = (last + timedelta(days=1)) if last else date.today() - timedelta(days=365 * years + 30)
    days = [r[0] for r in con.execute("SELECT DISTINCT date FROM prices_raw WHERE date >= ? ORDER BY 1", [start]).fetchall()]
    total = 0
    if len(days) > 40:  # long history: try yfinance first (one call per index), NSE files fill the gaps
        got = fetch_yf(con, start)
        total += sum(got.values())
        missing = [k for k, v in got.items() if not v]
        if not missing:
            return total
        critical = {config.get("benchmark", "NIFTY 500"), "NIFTY 50", "INDIA VIX"}
        if critical & set(missing):
            log.info("yfinance missing %s; loading NSE daily index files for the full history", missing)
        else:  # secondary index only: recent NSE files are enough, daily updates fill it forward
            n = int(config.get("data.index_nse_fallback_days", 30))
            log.info("yfinance missing %s; loading the last %d NSE daily index files", missing, n)
            days = days[-n:]
    for d in days:
        try:
            total += fetch_nse_day(con, d)
        except Exception as e:  # noqa: BLE001
            log.debug("index file %s: %s", d, e)
    return total
