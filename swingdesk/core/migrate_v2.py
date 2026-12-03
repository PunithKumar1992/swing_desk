"""V2 schema migration: additive only (CREATE TABLE IF NOT EXISTS, guarded ADD COLUMN). Never drops or renames.

Computed nightly tables live in the market DuckDB (written by update.py). Tables the user edits from the app
(focus list, plans, lots, checklists, gym, journal columns) live in the SQLite user store so the app and the
nightly run never block each other.  Run by hand:  python -m swingdesk.core.migrate_v2
"""
from __future__ import annotations

import logging
from datetime import datetime

import duckdb

from . import db

log = logging.getLogger("swingdesk.migrate_v2")

MARKET_V2 = {
    "global_cues": "date DATE, name VARCHAR, close DOUBLE, chg_1d_pct DOUBLE, chg_5d_pct DOUBLE, updated_at TIMESTAMP",
    "event_calendar": "date DATE, event VARCHAR, region VARCHAR, impact VARCHAR, note VARCHAR, source VARCHAR, updated_at TIMESTAMP",
    "geo_stress": "date DATE, score DOUBLE, state VARCHAR, components_json VARCHAR, updated_at TIMESTAMP",
    "market_gate": ("date DATE, v1_state VARCHAR, v1_risk_mult DOUBLE, mentor_state VARCHAR, idx_below_ma20 BOOLEAN, "
                    "lower_low_flag BOOLEAN, nh_1m_count INTEGER, nh_1m_sma10 DOUBLE, nh_trend VARCHAR, pct_focus_above20 DOUBLE, "
                    "geo_score DOUBLE, final_state VARCHAR, risk_mult DOUBLE, target_mult DOUBLE, max_new_entries INTEGER, "
                    "min_grade VARCHAR, reasons_json VARCHAR, updated_at TIMESTAMP"),
    "stock_quality": ("symbol VARCHAR, date DATE, dots_60 INTEGER, dots_90 INTEGER, dot_score DOUBLE, up_from_low_pct DOUBLE, "
                      "low_date DATE, sma10_up BOOLEAN, sma20_up BOOLEAN, hh_flag BOOLEAN, fast_score DOUBLE, swing_high DOUBLE, "
                      "pullback_depth_pct DOUBLE, red_dots INTEGER, updown_vol_ratio DOUBLE, retr50_held BOOLEAN, "
                      "pullback_grade VARCHAR, trend_slope_ann DOUBLE, trend_r2 DOUBLE, eff_ratio DOUBLE, hurst DOUBLE, "
                      "speed_tag VARCHAR, trap_flags VARCHAR, quality_score DOUBLE, updated_at TIMESTAMP"),
    "contraction_stats": ("symbol VARCHAR, date DATE, atr5_atr20 DOUBLE, range_pctile_120 DOUBLE, bbw_pctile_126 DOUBLE, "
                          "last_range_pct DOUBLE, prev_range_pct DOUBLE, range_ratio DOUBLE, vol_ratio_last DOUBLE, "
                          "inside_bar BOOLEAN, hl_count INTEGER, updated_at TIMESTAMP"),
    "swing_profile": ("symbol VARCHAR, \"asof\" DATE, n_swings INTEGER, med_gain_pct DOUBLE, p80_gain_pct DOUBLE, med_days DOUBLE, "
                      "med_pullback_pct DOUBLE, exit_lo_pct DOUBLE, exit_hi_pct DOUBLE, source VARCHAR, updated_at TIMESTAMP"),
    "setup_signals": ("symbol VARCHAR, date DATE, setup_type VARCHAR, tightness_score DOUBLE, checks_json VARCHAR, late_flag VARCHAR, "
                      "rest_ok BOOLEAN, rest_missing INTEGER, grade VARCHAR, trigger DOUBLE, proxy_stop DOUBLE, stop_pct DOUBLE, "
                      "valid BOOLEAN, updated_at TIMESTAMP"),
    "setup_sequence": "symbol VARCHAR, seq_no INTEGER, setup_type VARCHAR, start_date DATE, end_date DATE, outcome DOUBLE, updated_at TIMESTAMP",
    "entry_cards": ("date DATE, symbol VARCHAR, rank INTEGER, unified_score DOUBLE, grade VARCHAR, mode VARCHAR, setup_type VARCHAR, "
                    "trigger DOUBLE, cap_price DOUBLE, proxy_stop DOUBLE, stop_pct DOUBLE, max_pay DOUBLE, qty INTEGER, risk_amt DOUBLE, "
                    "state VARCHAR, wide_stop_flag VARCHAR, resetup BOOLEAN, theme VARCHAR, order_text VARCHAR, reasons_json VARCHAR, "
                    "updated_at TIMESTAMP"),
    "entry_outcomes": ("date DATE, card_date DATE, symbol VARCHAR, mode VARCHAR, trigger DOUBLE, cap_price DOUBLE, proxy_stop DOUBLE, "
                       "prior_close DOUBLE, prior_high DOUBLE, prior_low DOUBLE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, "
                       "volume DOUBLE, rvol DOUBLE, filled BOOLEAN, fill_price DOUBLE, gap_skip BOOLEAN, strong_start_flag BOOLEAN, "
                       "open_eq_low BOOLEAN, vol_flag BOOLEAN, stop_hit BOOLEAN, close_vs_trigger_pct DOUBLE, r_1d DOUBLE, r_5d DOUBLE, "
                       "reasons_json VARCHAR, updated_at TIMESTAMP"),
    "ladder_actions": ("date DATE, trade_id INTEGER, symbol VARCHAR, action VARCHAR, new_stop DOUBLE, rung INTEGER, gain_pct DOUBLE, "
                       "reason VARCHAR, updated_at TIMESTAMP"),
    "streak_state": ("date DATE, consec_losses INTEGER, consec_wins INTEGER, size_mult DOUBLE, paused BOOLEAN, pause_until DATE, "
                     "note VARCHAR, updated_at TIMESTAMP"),
    "edge_stats": ("setup VARCHAR, market_state VARCHAR, n INTEGER, win_rate DOUBLE, avg_win_r DOUBLE, avg_loss_r DOUBLE, "
                   "expectancy_r DOUBLE, ci_lo DOUBLE, ci_hi DOUBLE, shrunk_expectancy DOUBLE, kelly_cap DOUBLE, edge_mult DOUBLE, "
                   "\"asof\" DATE, updated_at TIMESTAMP"),
    "factor_scores": ("symbol VARCHAR, date DATE, mom_6_1 DOUBLE, resid_mom DOUBLE, ret_per_vol DOUBLE, rs_sector DOUBLE, accum DOUBLE, "
                      "z_composite DOUBLE, decile INTEGER, updated_at TIMESTAMP"),
    "trade_scores": ("date DATE, symbol VARCHAR, score DOUBLE, base DOUBLE, evidence_mult DOUBLE, state_mult DOUBLE, "
                     "components_json VARCHAR, rank INTEGER, updated_at TIMESTAMP"),
    "analogs": ("symbol VARCHAR, date DATE, rank INTEGER, analog_symbol VARCHAR, analog_date DATE, distance DOUBLE, outcome_r DOUBLE, "
                "updated_at TIMESTAMP"),
    "digest": "date DATE, payload_json VARCHAR, updated_at TIMESTAMP",
    "replay_state": "name VARCHAR, last_date DATE, updated_at TIMESTAMP",
}

USER_V2 = {
    "focus_list": ("symbol TEXT PRIMARY KEY, first_seen TEXT, source_scan TEXT, grade_at_add TEXT, status TEXT, list_high REAL, "
                   "removed_on TEXT, remove_reason TEXT, resetup_level REAL, stop_outs INTEGER DEFAULT 0, last_checked TEXT, "
                   "theme TEXT, note TEXT, updated_at TEXT"),
    "focus_events": "id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, date TEXT, event TEXT, detail TEXT, updated_at TEXT",
    "trade_plans": ("trade_id INTEGER PRIMARY KEY, stop_mode TEXT, stop_initial REAL, be_trigger_pct REAL, trail_ma INTEGER, "
                    "trail_ma_stretched INTEGER, exit_lo_pct REAL, exit_hi_pct REAL, partial_sell_pct REAL, time_stop_days INTEGER, "
                    "ladder_json TEXT, updated_at TEXT"),
    "position_lots": ("lot_id INTEGER PRIMARY KEY AUTOINCREMENT, trade_id INTEGER, symbol TEXT, lot_no INTEGER, entry_date TEXT, "
                      "entry REAL, qty REAL, stop REAL, status TEXT, merged_into INTEGER, updated_at TEXT"),
    "checklist_runs": ("id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, symbol TEXT, items_json TEXT, hard_fail INTEGER, "
                       "override_reason TEXT, trade_id INTEGER, thesis TEXT, updated_at TEXT"),
    "gym_sessions": ("id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, start_date TEXT, end_date TEXT, actions_json TEXT, "
                     "rules_score REAL, pnl_r REAL, updated_at TEXT"),
    "wf_results": ("run_id TEXT, window_id INTEGER, train_start TEXT, train_end TEXT, test_start TEXT, test_end TEXT, params_json TEXT, "
                   "n_train INTEGER, n_test INTEGER, exp_train REAL, exp_test REAL, updated_at TEXT"),
    "mc_results": ("run_id TEXT, source TEXT, n_paths INTEGER, n_trades INTEGER, dd_p50 REAL, dd_p95 REAL, ruin_prob REAL, "
                   "final_p05 REAL, final_p50 REAL, final_p95 REAL, longest_loss_streak_p95 REAL, streak_rule INTEGER, updated_at TEXT"),
    "mae_mfe": ("run_id TEXT, symbol TEXT, entry_date TEXT, mae_pct REAL, mfe_pct REAL, mae_r REAL, mfe_r REAL, bars_to_mfe INTEGER, "
                "setup TEXT, market_state TEXT, updated_at TEXT"),
    "imported_fills": "order_id TEXT PRIMARY KEY, symbol TEXT, date TEXT, side TEXT, qty REAL, price REAL, updated_at TEXT",
}

USER_ALTERS = {
    "trades": {"setup_type": "TEXT", "market_state_at_entry": "TEXT", "grade_at_entry": "TEXT", "tightness_at_entry": "REAL",
               "quality_at_entry": "REAL", "unified_at_entry": "REAL", "theme": "TEXT", "checklist_id": "INTEGER",
               "process_score": "REAL", "outcome_class": "TEXT", "mistakes": "TEXT", "screenshot_path": "TEXT",
               "exit_screenshot_path": "TEXT", "lot_count": "INTEGER", "exit_reason": "TEXT", "rule_breaks": "INTEGER",
               "card_date": "TEXT", "thesis": "TEXT", "partial_sold": "INTEGER"},
    "watchlist": {"focus_status": "TEXT"},
    "backtest_trades": {"mae_pct": "REAL", "mfe_pct": "REAL", "setup_type": "TEXT", "speed_tag": "TEXT"},
    "backtest_runs": {"exit_mode": "TEXT", "survivorship_haircut_r": "REAL"},
}


def migrate_market(con: duckdb.DuckDBPyConnection) -> list[str]:
    done = []
    have = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    for t, cols in MARKET_V2.items():
        if t not in have:
            con.execute(f"CREATE TABLE IF NOT EXISTS {t} ({cols})")
            done.append(f"create {t}")
    return done


def migrate_user(con) -> list[str]:
    done = []
    have = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    for t, cols in USER_V2.items():
        if t not in have:
            con.execute(f"CREATE TABLE IF NOT EXISTS {t} ({cols})")
            done.append(f"create {t}")
    for t, cols in USER_ALTERS.items():
        existing = {r[1] for r in con.execute(f"PRAGMA table_info({t})").fetchall()}
        for c, typ in cols.items():
            if c not in existing:
                con.execute(f"ALTER TABLE {t} ADD COLUMN {c} {typ}")
                done.append(f"add {t}.{c}")
    con.commit()
    return done


def run(log_to_runlog: bool = True) -> list[str]:
    """Run both migrations; actions are written to run_log."""
    actions = []
    with db.market() as con:
        con.execute(db.MARKET_SCHEMA)
        actions += migrate_market(con)
        if log_to_runlog and actions:
            now = datetime.now()
            for a in actions:
                con.execute("INSERT INTO run_log VALUES ('migrate_v2', ?, 'OK', 0, 0, '', ?)", [a, now])
    ucon = db.user_conn()
    try:
        ua = migrate_user(ucon)
    finally:
        ucon.close()
    if log_to_runlog and ua:
        with db.market() as con:
            now = datetime.now()
            for a in ua:
                con.execute("INSERT INTO run_log VALUES ('migrate_v2', ?, 'OK', 0, 0, '', ?)", [a, now])
    for a in actions + ua:
        log.info("migrate_v2: %s", a)
    return actions + ua


if __name__ == "__main__":
    from .logger import setup
    setup()
    print(run() or "already up to date")
