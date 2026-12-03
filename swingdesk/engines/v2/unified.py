"""V2 L2 evidence-weighted score, L3 unified trade score and ranking, Y2 explainable components.

base (0-100) = 0.30 quality + 0.25 tightness + 0.15 fast + 0.10 list/theme + 0.10 factor percentile + 0.10 liquidity & flow
score = base x evidence_mult x state_mult - slow penalty + bonuses (theme, resetup), capped 0-100. Hard fails are excluded.
"""
from __future__ import annotations

import json
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from ...core import config, db
from .focus import ACTIVE, themes


def U(k, d=None):
    return config.get_v2(f"unified.{k}", d)


def compute(con: duckdb.DuckDBPyConnection, d=None) -> int:
    d = d or con.execute("SELECT max(date) FROM stock_quality").fetchall()[0][0]
    if d is None:
        return 0
    fl = db.user_query(f"SELECT symbol, status FROM focus_list WHERE status IN {ACTIVE}")
    if fl.empty:
        return 0
    syms = fl["symbol"].tolist()
    X = con.execute("""
        SELECT q.symbol, q.quality_score, q.fast_score, q.speed_tag, q.trap_flags, q.pullback_grade,
               s.tightness_score, s.setup_type, s.valid, f.decile, i.deliv_ratio, i.ticket_ratio, i.turnover_sma20
        FROM stock_quality q
        LEFT JOIN (SELECT symbol, max(tightness_score) tightness_score, arg_max(setup_type, tightness_score) setup_type,
                          bool_or(valid) valid FROM setup_signals WHERE date = ? GROUP BY 1) s USING (symbol)
        LEFT JOIN factor_scores f ON f.symbol = q.symbol AND f.date = q.date
        LEFT JOIN indicators i ON i.symbol = q.symbol AND i.date = q.date
        WHERE q.date = ? AND list_contains(?, q.symbol)""", [d, d, syms]).df()
    if X.empty:
        return 0
    w = U("weights")
    gate = con.execute("SELECT final_state FROM market_gate WHERE date = ?", [d]).fetchall()
    state = gate[0][0] if gate else "AMBER"
    state_mult = float(U("state_mult")[state])
    edge = con.execute("SELECT setup, market_state, n, shrunk_expectancy FROM edge_stats").df()
    th = themes(con)
    X["theme"] = X["symbol"].map(th)
    valid_theme = X[X["valid"].fillna(False)].groupby("theme")["symbol"].count()
    X["theme_hot"] = X["theme"].map(valid_theme).fillna(0) >= config.get_v2("focus.theme_boost_min_count", 3)
    X["list_theme"] = 70 + 30 * X["theme_hot"]
    X["factor_pct"] = ((10 - X["decile"]) / 9 * 100).fillna(50)
    flow = (X["deliv_ratio"].rank(pct=True).fillna(0.5) * 0.5 + X["ticket_ratio"].rank(pct=True).fillna(0.5) * 0.25
            + X["turnover_sma20"].rank(pct=True).fillna(0.5) * 0.25) * 100
    X["liq_flow"] = flow
    X["tightness_score"] = X["tightness_score"].fillna(0)
    comp = {"quality": w["quality"] * X["quality_score"].fillna(0), "tightness": w["tightness"] * X["tightness_score"],
            "fast": w["fast"] * X["fast_score"].fillna(0), "list_theme": w["list_theme"] * X["list_theme"],
            "factor": w["factor"] * X["factor_pct"], "liquidity_flow": w["liquidity_flow"] * X["liq_flow"]}
    X["base"] = sum(comp.values())
    min_n = int(config.get_v2("quant.min_n", 30))
    ref = float(U("ref_expectancy_r", 0.30))

    def ev_mult(setup):
        e = edge[(edge["setup"] == setup) & (edge["market_state"] == state)]
        if e.empty or e["n"].iloc[0] < min_n:
            return 1.0, int(e["n"].iloc[0]) if not e.empty else 0
        return float(np.clip(1 + e["shrunk_expectancy"].iloc[0] / ref, 0.5, 1.5)), int(e["n"].iloc[0])

    res = [ev_mult(s) for s in X["setup_type"].fillna("TIGHT")]
    X["evidence_mult"] = [a for a, _ in res]
    X["evidence_n"] = [b for _, b in res]
    status = fl.set_index("symbol")["status"]
    X["resetup"] = X["symbol"].map(status).eq("resetup")
    slow = np.where(X["speed_tag"] == "Slow", U("slow_penalty", 15), 0)
    bonus = np.where(X["theme_hot"], U("theme_boost", 5), 0) + np.where(X["resetup"], U("resetup_bonus", 8), 0)
    X["score"] = np.clip(X["base"] * X["evidence_mult"] * state_mult - slow + bonus, 0, 100).round(1)
    hard = X["trap_flags"].fillna("").str.contains("ASM/GSM|T2T", regex=True) | (X["pullback_grade"] == "D")
    X.loc[hard, "score"] = np.nan  # hard fails are excluded, not scored
    X["rank"] = X["score"].rank(ascending=False, method="first")
    X["components_json"] = [json.dumps({**{k: round(float(v.iat[i]), 1) for k, v in comp.items()},
                                        "evidence_mult": round(float(X["evidence_mult"].iat[i]), 2), "evidence_n": int(X["evidence_n"].iat[i]),
                                        "state_mult": state_mult, "slow_penalty": float(slow[i]), "bonus": float(bonus[i]),
                                        "excluded": bool(hard.iat[i])}) for i in range(len(X))]
    out = X.assign(date=pd.Timestamp(d), state_mult=state_mult, updated_at=datetime.now())[
        ["date", "symbol", "score", "base", "evidence_mult", "state_mult", "components_json", "rank", "updated_at"]]
    out["rank"] = out["rank"].astype("Int64")
    con.execute("DELETE FROM trade_scores WHERE date = ?", [d])
    db.replace_rows(con, "trade_scores", out, ["date", "symbol"])
    return len(out)


def explain(components_json: str, next_components: str | None = None) -> list[str]:
    """Y2: the top two reasons this stock ranks above the next candidate."""
    a = json.loads(components_json or "{}")
    keys = ["quality", "tightness", "fast", "list_theme", "factor", "liquidity_flow"]
    if not next_components:
        top = sorted(keys, key=lambda k: -a.get(k, 0))[:2]
        return [f"strongest part: {k.replace('_', ' ')} ({a.get(k, 0):.0f} pts)" for k in top]
    b = json.loads(next_components)
    diff = sorted(keys, key=lambda k: -(a.get(k, 0) - b.get(k, 0)))[:2]
    return [f"{k.replace('_', ' ')} +{a.get(k, 0) - b.get(k, 0):.1f} pts vs the next candidate" for k in diff if a.get(k, 0) > b.get(k, 0)]
