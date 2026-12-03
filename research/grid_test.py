"""Walk-forward test of setup variations (research only - does not change the app).

Selection on the in-sample period (signals before SPLIT), then the chosen rule is checked on the out-of-sample
period it never saw. Usage:
    set SWINGDESK_DB=data\\research.duckdb
    python research/grid_test.py
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swingdesk.core import db  # noqa: E402
from swingdesk.engines import backtest  # noqa: E402

SETUPS = ["S7", "S5", "S6", "S12", "S2", "S11", "S13"]  # setups with a defined entry and stop
SPLIT = pd.Timestamp("2025-01-01")
ENTRIES = ["next_open", "trigger"]
TRAILS = ["none", "ema10", "ema21"]
TIME_STOPS = [10, 20, 40]
TARGETS = [0.0, 2.0, 3.0]
REGIMES = {"all": None, "not RED": {"GREEN", "YELLOW", "ORANGE"}, "GREEN+YELLOW": {"GREEN", "YELLOW"}, "GREEN": {"GREEN"}}
MIN_SCORES = [0, 60, 70]
MIN_TRADES = 30


def stats(r: pd.Series) -> dict:
    if r.empty:
        return {"n": 0, "win": None, "exp": None, "pf": None}
    w, lo = r[r > 0], r[r <= 0]
    return {"n": int(len(r)), "win": round((r > 0).mean() * 100, 1), "exp": round(r.mean(), 3),
            "pf": round(w.sum() / -lo.sum(), 2) if lo.sum() < 0 else None}


def main() -> None:
    rows = []
    t0 = time.time()
    with db.market(read_only=True) as con:
        rng = con.execute("SELECT min(date), max(date), count(DISTINCT date) FROM screen_results").fetchall()[0]
        print("signal history:", rng)
        for sid in SETUPS:
            for entry, trail, ts, rt in itertools.product(ENTRIES, TRAILS, TIME_STOPS, TARGETS):
                if trail == "none" and ts == 40 and rt == 0:
                    continue  # no exit at all except the stop
                p = backtest.BTParams(screen_id=sid, entry=entry, trail=trail, time_stop=ts, r_target=rt,
                                      max_open=100000, regime_gate=False)
                T = backtest.run(con, p)["trades"]
                if T.empty:
                    continue
                T["signal_date"] = pd.to_datetime(T["signal_date"])
                for (rname, rset), ms in itertools.product(REGIMES.items(), MIN_SCORES):
                    f = T if rset is None else T[T["regime"].isin(rset)]
                    f = f[f["score"] >= ms]
                    ins, oos = f[f["signal_date"] < SPLIT]["r_multiple"], f[f["signal_date"] >= SPLIT]["r_multiple"]
                    a, b = stats(ins), stats(oos)
                    rows.append({"setup": sid, "entry": entry, "trail": trail, "time": ts, "target": rt, "regime": rname,
                                 "min_score": ms, **{f"is_{k}": v for k, v in a.items()}, **{f"oos_{k}": v for k, v in b.items()}})
            print(f"{sid} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    out = Path(__file__).with_name("grid_results.csv")
    df.to_csv(out, index=False)

    # pick the best rule per setup on IN-SAMPLE only, then report its out-of-sample result
    picks = []
    for sid, g in df[df["is_n"] >= MIN_TRADES].groupby("setup"):
        best = g.sort_values(["is_exp", "is_n"], ascending=False).iloc[0]
        picks.append(best)
    P = pd.DataFrame(picks)
    base = df[(df["entry"] == "next_open") & (df["trail"] == "ema21") & (df["time"] == 20) & (df["target"] == 3)
              & (df["regime"] == "all") & (df["min_score"] == 0)]
    print("\nBASELINE (next open, EMA21 trail, 20 days, 3R, no filters):")
    print(base[["setup", "is_n", "is_win", "is_exp", "oos_n", "oos_win", "oos_exp"]].to_string(index=False))
    print("\nBEST RULE PER SETUP (chosen on 2021-2024, then tested on 2025-26):")
    print(P[["setup", "entry", "trail", "time", "target", "regime", "min_score", "is_n", "is_win", "is_exp", "is_pf",
             "oos_n", "oos_win", "oos_exp", "oos_pf"]].to_string(index=False))
    Path(__file__).with_name("grid_picks.json").write_text(P.to_json(orient="records", indent=1), encoding="utf-8")
    print(f"\nall {len(df)} combinations saved to {out}")


if __name__ == "__main__":
    main()
