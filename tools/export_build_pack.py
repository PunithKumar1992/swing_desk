"""V2 Y8: write build_pack/ so any GPT (or person) can pick up the work: spec.json, config_v2.yaml, schema_v2.sql,
a small sample database (30 stocks x 300 days), and README.md with the order of work and which features exist.

    python tools/export_build_pack.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swingdesk.core import config, db  # noqa: E402
from swingdesk.core.migrate_v2 import MARKET_V2, USER_ALTERS, USER_V2  # noqa: E402

FEATURES = [
    ("L1", "History replay + survivorship haircut", ["swingdesk/engines/replay.py"], ["replay_state"], 1),
    ("M1-M4", "Market gate, list health, global cues + events, geo-stress", ["swingdesk/engines/v2/gate.py", "swingdesk/fetchers/global_cues.py",
                                                                           "swingdesk/fetchers/events.py"], ["market_gate", "geo_stress", "global_cues", "event_calendar"], 2),
    ("Q1-Q6,X6,X7", "Dots, fast score, pullback grade, swing profile, speed tag, traps, trend math, contraction", ["swingdesk/engines/v2/quality.py",
                                                                                                               "swingdesk/engines/v2/swing_profile.py"],
     ["stock_quality", "contraction_stats", "swing_profile"], 3),
    ("F1-F4,Y5,S15,S16", "Focus list, weekly refresh, stopped-out memory, themes, digest, mentor scans",
     ["swingdesk/engines/v2/focus.py", "swingdesk/engines/v2/digest.py", "swingdesk/engines/screeners/mentor.py", "views/focus.py"], ["focus_list", "digest"], 4),
    ("SE1-SE6,S17-S19", "Tightness, Day-1 guard, rest rule, reclaim/retest, sequence, weak-market reversal", ["swingdesk/engines/v2/setups.py"],
     ["setup_signals"], 5),
    ("E1-E4", "Order tickets, next-evening verification, chase guard, order-plan backtest + evidence", ["swingdesk/engines/v2/entry.py", "views/entry.py"],
     ["entry_cards", "entry_outcomes"], 6),
    ("T1-T5", "Plan, exit ladder, pyramid lots, re-entry, alerts", ["swingdesk/engines/v2/manage.py", "swingdesk/core/alerts.py", "views/plan_v2.py"],
     ["trade_plans", "position_lots", "ladder_actions"], 7),
    ("D1-D4,D6", "Streak, checklist, journal v2, weekly review, broker import", ["swingdesk/engines/v2/discipline.py"], ["streak_state", "checklist_runs"], 8),
    ("X1,X9,X11", "MAE/MFE, walk-forward, Monte Carlo", ["swingdesk/engines/v2/quant.py", "views/lab_v2.py"], ["wf_results", "mc_results"], 9),
    ("X2,X5,L2,L3,Y2", "Edge sizing, factor baseline, evidence + unified score, explainability", ["swingdesk/engines/v2/unified.py"],
     ["edge_stats", "factor_scores", "trade_scores"], 10),
    ("Y3,Y8,L4", "Analogs, build pack, Morning Briefing", ["swingdesk/engines/v2/analogs.py", "tools/export_build_pack.py", "views/briefing.py"],
     ["analogs"], 11),
    ("D5", "Chart gym and hardening", ["views/gym.py"], ["gym_sessions"], 12),
]


def main() -> None:
    out = ROOT / "build_pack"
    out.mkdir(exist_ok=True)
    with db.market(read_only=True) as con:
        mtables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    ucon = db.user_conn()
    utables = {r[0] for r in ucon.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    ucon.close()
    spec = []
    for fid, name, files, tables, day in FEATURES:
        built = all((ROOT / f).exists() for f in files) and all(t in mtables or t in utables for t in tables)
        spec.append({"feature": fid, "name": name, "day": day, "files": files, "tables": tables, "built": built})
    (out / "spec.json").write_text(json.dumps({"features": spec, "market_tables_v2": MARKET_V2, "user_tables_v2": USER_V2,
                                               "user_alters": USER_ALTERS}, indent=1), encoding="utf-8")
    (out / "config_v2.yaml").write_text(yaml.safe_dump({"v2": config.get("v2")}, sort_keys=False), encoding="utf-8")
    schema = ["-- DuckDB (data/swing.duckdb)"] + [f"CREATE TABLE IF NOT EXISTS {t} ({c});" for t, c in MARKET_V2.items()]
    schema += ["", "-- SQLite (data/user.sqlite)"] + [f"CREATE TABLE IF NOT EXISTS {t} ({c});" for t, c in USER_V2.items()]
    schema += [f"ALTER TABLE {t} ADD COLUMN {c} {ty};  -- guarded" for t, cols in USER_ALTERS.items() for c, ty in cols.items()]
    (out / "schema_v2.sql").write_text("\n".join(schema), encoding="utf-8")
    sample = out / "sample.duckdb"
    sample.unlink(missing_ok=True)
    import duckdb
    sc = duckdb.connect(str(sample))
    try:
        sc.execute(f"ATTACH '{config.path('db').as_posix()}' AS m (READ_ONLY)")
        syms = [r[0] for r in sc.execute("""SELECT symbol FROM m.indicators WHERE date = (SELECT max(date) FROM m.indicators) AND liquid
                                            ORDER BY turnover_sma20 DESC LIMIT 30""").fetchall()]
        for t in ("prices_adj", "indicators", "rs_daily", "stock_quality", "setup_signals"):
            sc.execute(f"""CREATE TABLE {t} AS SELECT * FROM m.{t} WHERE list_contains(?, symbol)
                           AND date >= (SELECT max(date) - INTERVAL 440 DAY FROM m.{t})""", [syms])
        for t in ("universe", "market_gate", "regime", "index_prices"):
            sc.execute(f"CREATE TABLE {t} AS SELECT * FROM m.{t}")
        sc.execute("DETACH m")
    finally:
        sc.close()
    done = [f for f in spec if f["built"]]
    todo = [f for f in spec if not f["built"]]
    readme = ["# SwingDesk V2 build pack", "", "Read spec.json first. Work in day order; one working checkpoint per day; extend, never rewrite V1.", "",
              f"Built: {len(done)} of {len(spec)} feature groups.", ""]
    readme += [f"- [{'x' if f['built'] else ' '}] Day {f['day']}: {f['feature']} — {f['name']}" for f in spec]
    readme += ["", "Files: spec.json (features, files, tables), config_v2.yaml (all thresholds), schema_v2.sql, sample.duckdb (30 stocks x ~300 days).",
               "Run tests: pytest -q and python tests/smoke_pages.py"]
    (out / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"build_pack written: {len(done)}/{len(spec)} built" + (f"; next: {todo[0]['feature']}" if todo else ""))


if __name__ == "__main__":
    main()
