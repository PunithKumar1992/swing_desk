"""V2 L1 point-in-time history replay: recompute stock quality and the setup engines (plus S17-S19) for past dates using only
data up to each date. Resumable (replay_state) and idempotent; processes monthly chunks.

    python -m swingdesk.engines.replay            # v2.replay.sessions (default 750)
    python -m swingdesk.engines.replay --sessions 250
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime

import duckdb
import pandas as pd

from ..core import config, db
from ..core.logger import RunLog, setup

log = logging.getLogger("swingdesk.replay")


def run(con: duckdb.DuckDBPyConnection | None = None, sessions: int | None = None, rl: RunLog | None = None) -> int:
    """With con=None each monthly chunk opens (and releases) its own connection, so the app can read in between."""
    if con is None:
        with db.market() as c:
            plan = _plan(c, sessions)
        total = 0
        for per, dates in plan:
            with db.market() as c:
                total += _chunk(c, per, dates, rl)
                if rl:
                    rl.flush(c)
        return total
    total = 0
    for per, dates in _plan(con, sessions):
        total += _chunk(con, per, dates, rl)
    return total


def _plan(con: duckdb.DuckDBPyConnection, sessions: int | None) -> list:
    from .v2 import gate

    sessions = sessions or int(config.get_v2("replay.sessions", 750))
    all_dates = [r[0] for r in con.execute("SELECT DISTINCT date FROM indicators ORDER BY 1").fetchall()]
    target = all_dates[-sessions:]
    # A replayed day always has stock_quality rows (every liquid stock), so "missing quality rows" = still to do. This also
    # back-fills months before an earlier, shorter run (the old last_date filter skipped them forever).
    have = {r[0] for r in con.execute("SELECT DISTINCT date FROM stock_quality").fetchall()}
    todo = [d for d in target if d not in have]
    if con.execute("SELECT count(*) FROM market_gate").fetchall()[0][0] == 0:
        gate.compute(con)
    if not todo:
        return []
    s = pd.Series(todo)
    return [(per, list(chunk)) for per, chunk in s.groupby(pd.to_datetime(s).dt.to_period("M"))]


def _chunk(con: duckdb.DuckDBPyConnection, per, dates: list, rl: RunLog | None) -> int:
    from .v2 import quality, setups

    if True:
        t0 = time.time()
        F = quality.load_frame(con, dates[0], dates[-1])
        liquid = set(F.loc[F["date"].isin(pd.to_datetime(dates)) & F["liquid"].fillna(False), "symbol"])
        F = F[F["symbol"].isin(liquid)]
        n1 = quality.compute_dates(con, dates, frame=F)
        n2 = setups.compute_dates(con, dates, focus_only=False)
        con.execute("DELETE FROM replay_state WHERE name = 'v2'")
        con.execute("INSERT INTO replay_state VALUES ('v2', ?, ?)", [max(dates), datetime.now()])
        msg = f"replay {per}: {len(dates)} sessions, quality {n1}, setups {n2}"
        log.info("%s (%.0fs)", msg, time.time() - t0)
        if rl:
            rl.add(f"replay {per}", "OK", n1 + n2, time.time() - t0, msg)
        return n1 + n2


if __name__ == "__main__":
    setup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=None)
    a = ap.parse_args()
    db.init_market()
    rl = RunLog("replay")
    print("rows:", run(None, a.sessions, rl))
