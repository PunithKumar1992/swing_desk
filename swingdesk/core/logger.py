"""Console logging plus the run_log table writer."""
from __future__ import annotations

import logging
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator

import pandas as pd

from . import db

_FMT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if not root.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(_FMT, "%H:%M:%S"))
        root.addHandler(h)
    root.setLevel(level)
    for noisy in ("urllib3", "yfinance", "peewee", "curl_cffi"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


log = logging.getLogger("swingdesk")


class RunLog:
    """Collects step results for one pipeline run and writes them to run_log."""

    def __init__(self, name: str = "update") -> None:
        self.run_id = f"{name}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
        self.rows: list[dict] = []

    def add(self, step: str, status: str, rows: int = 0, seconds: float = 0.0, message: str = "") -> None:
        self.rows.append(dict(run_id=self.run_id, step=step, status=status, rows=int(rows or 0),
                              seconds=round(float(seconds), 2), message=str(message)[:500],
                              run_time=datetime.now()))
        lvl = logging.INFO if status in ("OK", "SKIP") else logging.WARNING
        log.log(lvl, "[%s] %s rows=%s %.1fs %s", status, step, rows, seconds, message)

    @contextmanager
    def step(self, name: str) -> Iterator[dict]:
        """Time a step. The body may set info['rows'] / info['message'] / info['status']."""
        info: dict = {"rows": 0, "message": "", "status": "OK"}
        t0 = time.time()
        try:
            yield info
        except Exception as e:  # noqa: BLE001 - logged, then re-raised
            self.add(name, "FAIL", info.get("rows", 0), time.time() - t0, f"{type(e).__name__}: {e}")
            raise
        else:
            self.add(name, info.get("status", "OK"), info.get("rows", 0), time.time() - t0, info.get("message", ""))

    def flush(self, con=None) -> None:
        if not self.rows:
            return
        df = pd.DataFrame(self.rows)
        if con is not None:
            con.register("_rl", df)
            con.execute("INSERT INTO run_log BY NAME SELECT * FROM _rl")
            con.unregister("_rl")
        else:
            with db.market() as c:
                c.register("_rl", df)
                c.execute("INSERT INTO run_log BY NAME SELECT * FROM _rl")
                c.unregister("_rl")
        self.rows.clear()
