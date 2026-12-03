"""Copy V2 replay results from a working copy (data/replay_work.duckdb) into the main database in one short write,
so a long replay never blocks the app. Existing rows for the replayed dates are replaced (idempotent).

    python tools/merge_replay.py [path-to-working-copy]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swingdesk.core import db  # noqa: E402

TABLES = ["stock_quality", "contraction_stats", "setup_signals"]


def main(work: Path) -> None:
    with db.market() as con:
        con.execute(f"ATTACH '{work.as_posix()}' AS w (READ_ONLY)")
        latest_main = con.execute("SELECT max(date) FROM setup_signals").fetchall()[0][0]
        dates = [r[0] for r in con.execute("SELECT DISTINCT date FROM w.setup_signals WHERE date < coalesce(?, DATE '2100-01-01')",
                                           [latest_main]).fetchall()]
        if not dates:
            print("nothing to merge")
            return
        for t in TABLES:
            con.execute(f"DELETE FROM {t} WHERE list_contains(?, date)", [dates])
            con.execute(f"INSERT INTO {t} BY NAME SELECT * FROM w.{t} WHERE list_contains(?, date)", [dates])
        con.execute("DELETE FROM screen_results WHERE list_contains(['S17','S18','S19'], screen_id) AND list_contains(?, date)", [dates])
        con.execute("""INSERT INTO screen_results BY NAME SELECT * FROM w.screen_results
                       WHERE list_contains(['S17','S18','S19'], screen_id) AND list_contains(?, date)""", [dates])
        con.execute("DELETE FROM replay_state WHERE name = 'v2'")
        con.execute("INSERT INTO replay_state SELECT * FROM w.replay_state WHERE name = 'v2'")
        con.execute("DETACH w")
        print(f"merged {len(dates)} replayed sessions ({min(dates)} to {max(dates)})")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "replay_work.duckdb")
