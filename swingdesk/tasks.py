"""Maintenance tasks run as a separate process (so the app never holds the write lock).
Usage: python -m swingdesk.tasks <update|rerun-last|rebuild|recalibrate|universe|report|backup|cross-check|
                                   replay|swing-profile|build-pack|v2-nightly>"""
from __future__ import annotations

import sys

from .core import config, db
from .core.logger import RunLog, setup


def main(task: str) -> int:
    setup()
    from . import pipeline, report
    from .engines import indicators
    from .fetchers import corp_actions, universe

    if task == "update":
        return 0 if pipeline.daily_update() else 1
    if task == "rebuild":
        return 0 if pipeline.daily_update(full=True) else 1
    if task == "report":
        print(report.generate())
        return 0
    if task == "scanboard":
        from .scanboard import runner
        uni = sys.argv[2] if len(sys.argv) > 2 else str(config.get("scanboard.universe", "nifty500"))
        print(runner.run_scan(uni, trigger="manual", progress=lambda f, m: print(m, flush=True)))
        return 0
    if task == "replay":
        from .engines import replay
        rl0 = RunLog("replay")
        print("rows:", replay.run(None, None, rl0))
        return 0
    if task == "merge-replay":
        from tools.merge_replay import main as merge_replay
        merge_replay(config.ROOT / "data" / "replay_work.duckdb")
        return 0
    if task == "build-pack":
        import runpy
        from .core import config as _c
        runpy.run_path(str(_c.ROOT / "tools" / "export_build_pack.py"), run_name="__main__")
        return 0
    db.init_market()
    rl = RunLog(task)
    with db.market() as con:
        try:
            if task == "rerun-last":
                last = con.execute("SELECT max(date) FROM prices_raw").fetchall()[0][0]
                if last is not None:
                    with rl.step(f"reload {last}") as s:
                        s["rows"] = pipeline.load_day(con, last, strict=False)
                    for t in ("indicators", "rs_daily", "screen_results"):
                        con.execute(f"DELETE FROM {t} WHERE date >= ?", [last])
                pipeline.run_engines(con, rl)
            elif task == "recalibrate":
                with rl.step("recalibrate extension") as s:
                    s["rows"] = indicators.calibrate_extension(con)
                    indicators.apply_sigma(con)
            elif task == "universe":
                with rl.step("universe") as s:
                    s["rows"] = universe.build(con)
                pipeline.run_engines(con, rl)
            elif task == "backup":
                rl.add("backup", "OK", message=str(pipeline.backup(con, force=True)))
            elif task == "swing-profile":
                from .engines.v2 import swing_profile
                with rl.step("swing profiles") as s:
                    s["rows"] = swing_profile.compute(con, force=True)
            elif task == "v2-nightly":
                pipeline.run_v2(con, rl, "pre_screens")
                pipeline.run_v2(con, rl, "post_screens")
            elif task == "validation":
                from .engines.v2 import quant as _q
                with rl.step("v2 validation") as s:
                    s["rows"] = _q.run_validation(con, force=True)
            elif task == "cross-check":
                with rl.step("adjustment cross-check") as s:
                    bad = corp_actions.cross_check(con)
                    s["rows"] = len(bad)
                    s["message"] = bad.head(20).to_string() if not bad.empty else "all within tolerance"
            else:
                print(__doc__)
                return 2
        finally:
            rl.flush(con)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
