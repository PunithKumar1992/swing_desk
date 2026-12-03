"""Bulk and block deals for the current day (history accumulates from the first run)."""
from __future__ import annotations

import io
import logging
from datetime import date

import duckdb
import pandas as pd

from ..core import config, db
from .net import NotPublished, fetch_cached

log = logging.getLogger("swingdesk.deals")


def _parse(body: bytes, kind: str) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(body))
    df.columns = [c.strip().lower() for c in df.columns]
    col = lambda *keys: next((c for c in df.columns if all(k in c for k in keys)), None)  # noqa: E731
    out = pd.DataFrame({
        "date": pd.to_datetime(df[col("date")], format="mixed", dayfirst=True, errors="coerce"),
        "symbol": df[col("symbol")].astype(str).str.strip(),
        "client": df[col("client")].astype(str).str.strip(),
        "side": df[col("buy")].astype(str).str.upper().str.strip(),
        "type": kind,
        "qty": pd.to_numeric(df[col("quantity")].astype(str).str.replace(",", ""), errors="coerce"),
        "price": pd.to_numeric(df[col("price")].astype(str).str.replace(",", ""), errors="coerce"),
    })
    return out.dropna(subset=["date", "symbol"])


def fetch(con: duckdb.DuckDBPyConnection, d: date) -> int:
    frames = []
    for kind, key in (("bulk", "bulk_deals"), ("block", "block_deals")):
        try:
            body = fetch_cached(config.get(f"sources.{key}"), "deals", f"{kind}_{d:%Y%m%d}.csv", needs_cookies=True)
            frames.append(_parse(body, kind))
        except (NotPublished, ConnectionError, ValueError, TypeError, KeyError) as e:
            log.info("%s deals unavailable: %s", kind, e)
    if not frames:
        return 0
    df = pd.concat(frames, ignore_index=True)
    vol = con.execute("SELECT symbol, date, volume FROM prices_raw WHERE date IN (SELECT DISTINCT unnest(?))",
                      [sorted({x.date() for x in df["date"]})]).df()
    df = df.merge(vol, on=["symbol", "date"], how="left")
    df["pct_of_volume"] = df["qty"] / df["volume"] * 100
    df = df.drop(columns=["volume"])
    return db.replace_rows(con, "deals", df, ["date", "type"])
