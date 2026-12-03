"""Daily pipeline: run after market close (about 7:30 PM IST). Usage:
    python update.py            load missing days up to the latest session and compute everything
    python update.py --wait     keep retrying (every 15 min) until today's bhavcopy is published
    python update.py --date 2026-11-05
    python update.py --rebuild  recompute every engine over the full history
    python update.py --cues-only refresh global cues (US close etc.) in the morning, about 30 seconds
"""
from __future__ import annotations

import argparse
import sys
from datetime import date

from swingdesk.core.logger import setup
from swingdesk.pipeline import daily_update

if __name__ == "__main__":
    setup()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", type=date.fromisoformat)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--cues-only", action="store_true")
    a = ap.parse_args()
    if a.cues_only:
        from swingdesk.core import db
        from swingdesk.engines.v2 import gate
        from swingdesk.fetchers import global_cues
        with db.market() as con:
            print("cues rows:", global_cues.fetch(con), "| gate rows:", gate.compute(con))
            print(global_cues.summary(con))
        sys.exit(0)
    ok = daily_update(target=a.date, wait=a.wait, full=a.rebuild)
    print("UPDATE OK" if ok else "UPDATE FAILED - see the Data page (8) run log")
    sys.exit(0 if ok else 1)
