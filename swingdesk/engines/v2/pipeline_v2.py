"""Order of the V2 nightly steps (Part 1.4):
V1 indicators, RS, breadth, regime -> market gate (cues + geo-stress) -> swing profiles + stock quality -> [V1 screeners incl. S15/S16]
-> focus list -> setup engines (S17-S19) -> yesterday's order verification -> streak -> edge stats, factors, unified score
-> tonight's order tickets -> ladder actions -> analogs -> digest -> Telegram summary."""
from __future__ import annotations

from datetime import date
from typing import Callable

import duckdb


def _weekly_review(con: duckdb.DuckDBPyConnection) -> int:
    from . import discipline
    if date.today().weekday() == 5:  # Saturday
        discipline.save_weekly_review()
        return 1
    return 0


def steps(stage: str) -> list[tuple[str, Callable[[duckdb.DuckDBPyConnection], int]]]:
    from ...core import alerts
    from . import digest, discipline, entry, focus, gate, manage, quality, setups, swing_profile
    if stage == "pre_screens":
        return [("market_gate", gate.compute), ("swing_profile", swing_profile.compute), ("stock_quality", quality.compute)]
    if stage == "post_screens":
        out = [("focus_list", focus.nightly), ("setups", setups.compute), ("setup_sequence", setups.compute_sequences), ("verify_orders", entry.verify),
               ("streak", discipline.compute_streak)]
        try:
            from . import quant, unified
            out += [("edge_stats", quant.compute_edge), ("factor_scores", quant.compute_factors), ("unified_score", unified.compute),
                    ("validation", quant.validation_weekly)]
        except ImportError:
            pass
        out += [("entry_cards", entry.build_cards), ("ladder_actions", manage.compute)]
        try:
            from . import analogs
            out += [("analogs", analogs.compute)]
        except ImportError:
            pass
        out += [("market_gate_refresh", gate.compute), ("digest", digest.compute), ("weekly_review", _weekly_review),
                ("telegram", alerts.evening_summary)]
        return out
    return []
