"""Fill the database with synthetic demo data so the terminal can be explored offline.
WARNING: replaces the market tables in the configured database (paths.db).
Usage: python seed_demo.py [--symbols 360] [--years 3] [--yes]
"""
from __future__ import annotations

import argparse
import sys

from swingdesk.core import config
from swingdesk.core.logger import setup
from swingdesk.demo import seed

if __name__ == "__main__":
    setup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=360)
    ap.add_argument("--years", type=float, default=3.0)
    ap.add_argument("--yes", action="store_true", help="do not ask before replacing data")
    a = ap.parse_args()
    if not a.yes and config.path("db").exists():
        if input(f"Replace market data in {config.path('db')} with demo data? [y/N] ").strip().lower() != "y":
            sys.exit("cancelled")
    info = seed(a.symbols, a.years)
    print(f"DEMO READY: {info['symbols']} symbols, {info['rows']:,} price rows, splits: {info['splits']}")
