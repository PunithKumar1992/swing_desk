"""NSE security-wise bhavcopy with delivery -> prices_raw."""
from __future__ import annotations

import io
import logging
from datetime import date

import numpy as np
import pandas as pd

from ..core import config
from .net import NotPublished, fetch_cached

log = logging.getLogger("swingdesk.bhavcopy")

COLMAP = {
    "SYMBOL": "symbol", "SERIES": "series", "PREV_CLOSE": "prev_close", "OPEN_PRICE": "open",
    "HIGH_PRICE": "high", "LOW_PRICE": "low", "LAST_PRICE": "last", "CLOSE_PRICE": "close",
    "AVG_PRICE": "avg_price", "TTL_TRD_QNTY": "volume", "TURNOVER_LACS": "turnover",
    "NO_OF_TRADES": "trades", "DELIV_QTY": "deliv_qty", "DELIV_PER": "deliv_pct",
}
NUMERIC = ["prev_close", "open", "high", "low", "last", "close", "avg_price", "volume", "turnover",
           "trades", "deliv_qty", "deliv_pct"]


class HolidayCopy(ValueError):
    """The file for a holiday is a copy of the previous session."""


def url_for(d: date) -> str:
    return config.get("sources.bhavcopy").format(ddmmyyyy=d.strftime("%d%m%Y"), yyyymmdd=d.strftime("%Y%m%d"))


def _read_any(body: bytes) -> pd.DataFrame:
    """NSE occasionally serves the day as .xlsx or a zipped CSV under the .csv name; handle all three."""
    if body[:2] == b"PK":
        import zipfile

        z = zipfile.ZipFile(io.BytesIO(body))
        names = z.namelist()
        if "[Content_Types].xml" in names:  # Excel workbook
            return pd.read_excel(io.BytesIO(body), dtype=str)
        csv = next((n for n in names if n.lower().endswith(".csv")), names[0])
        body = z.read(csv)
    try:
        return pd.read_csv(io.BytesIO(body), skipinitialspace=True, dtype=str)
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(body), skipinitialspace=True, dtype=str, encoding="latin-1")


def parse(body: bytes, d: date) -> pd.DataFrame:
    """Parse the CSV body. Turnover arrives in Rs lakh and is stored in rupees."""
    df = _read_any(body)
    df.columns = [c.strip().upper() for c in df.columns]
    missing = [c for c in COLMAP if c not in df.columns]
    if missing:
        raise ValueError(f"bhavcopy {d}: columns changed, missing {missing}. Header: {list(df.columns)}")
    if "DATE1" in df.columns:  # NSE re-serves the previous session's file on holidays: trust the date inside
        inside = pd.to_datetime(df["DATE1"].astype(str).str.strip(), format="%d-%b-%Y", errors="coerce").dropna()
        if not inside.empty and inside.mode().iloc[0].date() != d:
            raise HolidayCopy(f"{d}: file holds {inside.mode().iloc[0].date()} data (holiday copy)")
    df = df[list(COLMAP)].rename(columns=COLMAP)
    for c in ("symbol", "series"):
        df[c] = df[c].astype(str).str.strip()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].astype(str).str.strip().replace({"-": np.nan, "": np.nan}), errors="coerce")
    df["turnover"] = df["turnover"] * 1e5
    keep = set(config.get("data.series", ["EQ", "BE"]))
    df = df[df["series"].isin(keep)].copy()
    df["date"] = pd.Timestamp(d)
    df = df.dropna(subset=["close"]).drop_duplicates(subset=["symbol"], keep="first")
    return df[["symbol", "date", "series", "open", "high", "low", "close", "prev_close", "last",
               "avg_price", "volume", "turnover", "trades", "deliv_qty", "deliv_pct"]]


def fetch(d: date) -> pd.DataFrame | None:
    """Download (or read cached) and parse one day. None means holiday / not published."""
    try:
        body = fetch_cached(url_for(d), "bhavcopy", f"{d:%Y%m%d}.csv")
    except NotPublished:
        log.info("bhavcopy %s not available (holiday or not yet published)", d)
        return None
    try:
        return parse(body, d)
    except HolidayCopy as e:
        log.info("bhavcopy %s skipped: %s", d, e)
        return None
