"""One-time historical load (resumable). Usage: python backfill.py [--years 5]"""
from __future__ import annotations

import argparse

from swingdesk.core.logger import setup
from swingdesk.pipeline import backfill

if __name__ == "__main__":
    setup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=None)
    a = ap.parse_args()
    backfill(years=a.years)
    print("BACKFILL DONE")
