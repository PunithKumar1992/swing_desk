"""F&O UDiFF bhavcopy (futures OI per symbol) and participant-wise OI."""
from __future__ import annotations

import io
import logging
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from ..core import config, db
from .net import NotPublished, fetch_cached

log = logging.getLogger("swingdesk.fno")


def classify_oi(price_chg: pd.Series, oi_chg_pct: pd.Series, thr: float) -> pd.Series:
    """Price/OI matrix from Part 5.6 E."""
    out = np.select(
        [(price_chg > 0) & (oi_chg_pct >= thr), (price_chg < 0) & (oi_chg_pct >= thr),
         (price_chg > 0) & (oi_chg_pct <= -thr), (price_chg < 0) & (oi_chg_pct <= -thr)],
        ["LONG BUILD-UP", "SHORT BUILD-UP", "SHORT COVERING", "LONG UNWINDING"], default="")
    return pd.Series(out, index=price_chg.index).replace("", None)


def fetch_futures(con: duckdb.DuckDBPyConnection, d: date) -> int:
    url = config.get("sources.fno_bhavcopy").format(yyyymmdd=d.strftime("%Y%m%d"), ddmmyyyy=d.strftime("%d%m%Y"))
    try:
        body = fetch_cached(url, "fno", f"{d:%Y%m%d}.csv", unzip=True)
    except NotPublished:
        return 0
    df = pd.read_csv(io.BytesIO(body))
    df.columns = [c.strip() for c in df.columns]
    fut = df[df["FinInstrmTp"].isin(["STF", "IDF"])].copy()
    if fut.empty:
        return 0
    fut["XpryDt"] = pd.to_datetime(fut["XpryDt"], errors="coerce")
    fut = fut.sort_values(["TckrSymb", "XpryDt"])
    g = fut.groupby("TckrSymb")
    out = pd.DataFrame({
        "fut_oi": g["OpnIntrst"].sum(), "fut_oi_chg": g["ChngInOpnIntrst"].sum(),
        "fut_close": g["ClsPric"].first(), "fut_volume": g["TtlTradgVol"].sum(),
        "prev_close": g["PrvsClsgPric"].first() if "PrvsClsgPric" in fut else np.nan,
    }).reset_index().rename(columns={"TckrSymb": "symbol"})
    base = out["fut_oi"] - out["fut_oi_chg"]
    out["fut_oi_chg_pct"] = np.where(base > 0, out["fut_oi_chg"] / base * 100, np.nan)
    out["oi_signal"] = classify_oi(out["fut_close"] - out["prev_close"], out["fut_oi_chg_pct"],
                                   float(config.get("radar.oi_change_pct", 5)))
    out["date"] = pd.Timestamp(d)
    out = out.drop(columns=["prev_close"])
    return db.replace_rows(con, "fno_oi", out, ["symbol", "date"])


def fetch_participant(con: duckdb.DuckDBPyConnection, d: date) -> int:
    url = config.get("sources.participant_oi").format(ddmmyyyy=d.strftime("%d%m%Y"), yyyymmdd=d.strftime("%Y%m%d"))
    try:
        body = fetch_cached(url, "participant_oi", f"{d:%Y%m%d}.csv")
    except NotPublished:
        return 0
    text = body.decode("utf-8", "ignore").splitlines()
    start = next(i for i, ln in enumerate(text) if ln.lower().startswith("client type"))
    df = pd.read_csv(io.StringIO("\n".join(text[start:])))
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[df["client type"].astype(str).str.upper().isin(["CLIENT", "DII", "FII", "PRO"])]
    out = pd.DataFrame({
        "date": pd.Timestamp(d), "participant": df["client type"].str.upper().str.strip(),
        "fut_idx_long": pd.to_numeric(df["future index long"], errors="coerce"),
        "fut_idx_short": pd.to_numeric(df["future index short"], errors="coerce"),
        "fut_stk_long": pd.to_numeric(df["future stock long"], errors="coerce"),
        "fut_stk_short": pd.to_numeric(df["future stock short"], errors="coerce"),
    })
    return db.replace_rows(con, "participant_oi", out, ["date", "participant"])
