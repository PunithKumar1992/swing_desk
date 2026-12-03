"""Headless render of every page with Streamlit's AppTest (run: python tests/smoke_pages.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["pulse", "sectors", "radar", "screens", "stock", "plan", "lab", "data_page", "ideas", "briefing", "focus", "entry", "gym", "scanboard"]
SCRIPT = """
import sys; sys.path.insert(0, r'{root}')
import streamlit as st
from ui import theme, shell
theme.inject()
shell.header()
from views import {page}
{page}.render()
shell.ticker()
"""
bad = 0
for p in PAGES:
    at = AppTest.from_string(SCRIPT.format(root=str(Path(__file__).resolve().parents[1]), page=p), default_timeout=120)
    at.run()
    errs = [e.value for e in at.exception]
    print(f"{p:10s} {'OK' if not errs else 'ERROR'}")
    for e in errs:
        bad += 1
        print("   ", e.message if hasattr(e, "message") else e)
        for line in (e.stack_trace or [])[-6:]:
            print("      ", line)
sys.exit(1 if bad else 0)
