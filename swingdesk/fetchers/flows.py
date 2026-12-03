"""FII / DII cash-market flows from the NSE API (one day at a time, history accumulates)."""
from __future__ import annotations

import json
import logging
from datetime import date

import duckdb
import pandas as pd

from ..core import config, db
from .net import NotPublished, client

log = logging.getLogger("swingdesk.flows")


def fetch(con: duckdb.DuckDBPyConnection) -> int:
    try:
        body = client().get(config.get("sources.fii_dii"), needs_cookies=True)
        rows = json.loads(body)
    except (NotPublished, ConnectionError, ValueError) as e:
        log.info("FII/DII unavailable: %s", e)
        return 0
    rec: dict[date, dict] = {}
    for r in rows:
        d = pd.to_datetime(r.get("date"), format="%d-%b-%Y", errors="coerce")
        if pd.isna(d):
            continue
        who = "fii" if "FII" in str(r.get("category", "")).upper() else "dii"
        e = rec.setdefault(d, {"date": d})
        for k, src in (("buy", "buyValue"), ("sell", "sellValue"), ("net", "netValue")):
            e[f"{who}_{k}"] = pd.to_numeric(str(r.get(src, "")).replace(",", ""), errors="coerce")
    if not rec:
        return 0
    return db.replace_rows(con, "fii_dii", pd.DataFrame(rec.values()), ["date"])
