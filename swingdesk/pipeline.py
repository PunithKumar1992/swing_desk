"""Daily update, backfill and engine orchestration (Parts 3.3, 3.4, 3.8)."""
from __future__ import annotations

import logging
import shutil
import time
from datetime import date, datetime, timedelta

import duckdb
import pandas as pd
from tqdm import tqdm

from .core import calendar, config, db
from .core.logger import RunLog
from .engines import breadth, indicators, interest, regime, rs, scoring, sectors
from .engines import screeners
from .fetchers import bhavcopy, corp_actions, deals, events, flows, fno, fundamentals, global_cues, indices, universe

log = logging.getLogger("swingdesk.pipeline")


class QualityError(RuntimeError):
    pass


# ------------------------------------------------------------------ quality + staging
def quality_checks(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, d: date, strict: bool = True) -> list[str]:
    """Part 3.8. Returns a list of failures (empty = publish)."""
    errs: list[str] = []
    if df.empty:
        return ["no rows"]
    num = df[["open", "high", "low", "close", "volume"]]
    if (num < 0).any().any():
        errs.append("negative prices or volumes")
    sane = (df["high"] >= df["low"]) & (df["low"] <= df["close"]) & (df["close"] <= df["high"])
    if sane.mean() < 0.99:
        errs.append(f"OHLC sanity only {sane.mean():.1%} (need 99%)")
    dp = df["deliv_pct"].dropna()
    if ((dp < 0) | (dp > 100)).any():
        errs.append("delivery % outside 0-100")
    if strict:
        prev = con.execute("SELECT max(date) FROM prices_raw WHERE date < ?", [d]).fetchall()[0][0]
        if prev is not None:
            n_prev = con.execute("SELECT count(*) FROM prices_raw WHERE date = ?", [prev]).fetchall()[0][0]
            if n_prev and abs(len(df) - n_prev) / n_prev > 0.15:
                errs.append(f"row count {len(df)} vs {n_prev} on {prev} (>15% change)")
            elig = {r[0] for r in con.execute(
                "SELECT symbol FROM indicators WHERE date = (SELECT max(date) FROM indicators WHERE date <= ?) AND liquid", [prev]).fetchall()}
            if elig:
                present = len(elig & set(df["symbol"])) / len(elig)
                if present < 0.95:
                    errs.append(f"only {present:.1%} of yesterday's eligible symbols present (need 95%)")
    return errs


def load_day(con: duckdb.DuckDBPyConnection, d: date, strict: bool = True) -> int:
    """Fetch -> staging -> checks -> publish one bhavcopy day. Returns rows (0 = holiday)."""
    df = bhavcopy.fetch(d)
    if df is None:
        return 0
    errs = quality_checks(con, df, d, strict)
    if errs:
        raise QualityError(f"{d}: " + "; ".join(errs))
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("DELETE FROM prices_raw WHERE date = ?", [d])
        con.register("_stg", df)
        con.execute("INSERT INTO prices_raw BY NAME SELECT * FROM _stg")
        con.unregister("_stg")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return len(df)


# ------------------------------------------------------------------ engines
def fill_special_sessions(con: duckdb.DuckDBPyConnection) -> int:
    """Load weekend / special sessions (Budget Saturdays, Diwali Muhurat, DR drills) that weekday loops miss.
    They show up as days where most stocks' PREV_CLOSE disagrees with the last loaded close."""
    loaded = sorted(calendar.loaded_dates(con))
    n = 0
    for d in corp_actions.mass_dates(con):
        d = pd.Timestamp(d).date()
        prev = max((x for x in loaded if x < d), default=None)
        if prev is None:
            continue
        x = prev + timedelta(days=1)
        while x < d:
            if x not in loaded:
                try:
                    got = load_day(con, x, strict=False)
                    if got:
                        log.info("loaded special session %s (%d rows)", x, got)
                        n += 1
                except Exception as e:  # noqa: BLE001
                    log.debug("special session %s: %s", x, e)
            x += timedelta(days=1)
    return n


def run_engines(con: duckdb.DuckDBPyConnection, rl: RunLog, full: bool = False,
                refresh_universe: bool = False) -> None:
    """Adjust -> universe -> indicators -> sigma -> RS -> stage -> breadth -> radar -> sectors -> regime -> screens."""
    before = set(map(tuple, con.execute("SELECT symbol, date, round(factor, 6) FROM adj_factors WHERE status='active'").fetchall()))
    with rl.step("special_sessions") as s:
        s["rows"] = fill_special_sessions(con)
        if s["rows"]:
            calendar.refresh_calendar(con)
    with rl.step("adjustments") as s:
        s["rows"] = corp_actions.detect(con)
        corp_actions.build_adjusted(con)
    after = set(map(tuple, con.execute("SELECT symbol, date, round(factor, 6) FROM adj_factors WHERE status='active'").fetchall()))
    last_ind = con.execute("SELECT max(date) FROM indicators").fetchall()[0][0]
    changed = sorted({s for s, d, _ in before ^ after if last_ind is None or d <= last_ind}) if not full else []

    n_univ = con.execute("SELECT count(*) FROM universe").fetchall()[0][0]
    stale = con.execute("SELECT max(updated_at) FROM universe").fetchall()[0][0]
    if refresh_universe or n_univ == 0 or stale is None or (datetime.now() - stale).days >= 7:
        with rl.step("universe") as s:
            s["rows"] = universe.build(con)

    since = None if full or last_ind is None else last_ind + timedelta(days=1)
    with rl.step("indicators") as s:
        s["rows"] = indicators.compute(con, full=full)
        if changed:
            s["rows"] += indicators.compute(con, symbols=changed)
            s["message"] = f"rebuilt {len(changed)} symbols after new adjustments"
    with rl.step("extension") as s:
        cal = con.execute("SELECT max(calibrated_on) FROM ext_thresholds").fetchall()[0][0]
        if full or cal is None or (date.today() - cal).days >= 30:
            s["rows"] = indicators.calibrate_extension(con)
            indicators.apply_sigma(con)
            s["message"] = "recalibrated"
        else:
            indicators.apply_sigma(con, None if changed else since)
    with rl.step("rs") as s:
        if changed and not full:
            frm = con.execute("SELECT max(date) - INTERVAL 400 DAY FROM indicators").fetchall()[0][0]
            s["rows"] = rs.compute(con, from_date=frm)
        else:
            s["rows"] = rs.compute(con, full=full)
    with rl.step("stage") as s:
        indicators.apply_stage(con, None if (changed or full) else since)
    with rl.step("breadth") as s:
        s["rows"] = breadth.compute(con)
    with rl.step("interest") as s:
        s["rows"] = interest.compute(con)
    with rl.step("sectors") as s:
        s["rows"] = sectors.compute(con)
    with rl.step("regime") as s:
        s["rows"] = regime.compute(con)
    run_v2(con, rl, stage="pre_screens")
    with rl.step("screeners") as s:
        s["rows"] = screeners.compute(con, full=full)
    run_v2(con, rl, stage="post_screens")
    with rl.step("watchlist_tiers") as s:
        s["rows"] = scoring.update_tiers(con)


def run_v2(con: duckdb.DuckDBPyConnection, rl: RunLog, stage: str) -> None:
    """V2 layer (Part 1.4). Each step is isolated: a failure is logged and never breaks the V1 pipeline."""
    from .engines import v2 as v2pkg  # noqa: F401
    from .engines.v2 import pipeline_v2
    for name, fn in pipeline_v2.steps(stage):
        try:
            with rl.step(f"v2 {name}") as s:
                res = fn(con)
                s["rows"] = len(res) if hasattr(res, "__len__") and not isinstance(res, (str, dict)) else int(res or 0)
        except Exception:  # noqa: BLE001 - already logged by the step
            log.exception("v2 step %s failed", name)


def fetch_extras(con: duckdb.DuckDBPyConnection, rl: RunLog, d: date) -> None:
    """Secondary datasets. Failures are logged and never block the price pipeline."""
    for name, fn in (("fno_oi", lambda: fno.fetch_futures(con, d)), ("participant_oi", lambda: fno.fetch_participant(con, d)),
                     ("deals", lambda: deals.fetch(con, d)), ("fii_dii", lambda: flows.fetch(con)),
                     ("indices", lambda: indices.fetch(con)), ("earnings", lambda: fundamentals.refresh_earnings(con)),
                     ("global_cues", lambda: global_cues.fetch(con)), ("events", lambda: events.load(con))):
        try:
            with rl.step(name) as s:
                s["rows"] = fn()
        except Exception:  # noqa: BLE001 - already logged by the step
            pass


def backup(con: duckdb.DuckDBPyConnection | None = None, force: bool = False) -> str | None:
    """Copy the DuckDB file into data/backups once a week (keeps the last 4)."""
    folder = config.path("backups")
    folder.mkdir(parents=True, exist_ok=True)
    every = int(config.get("data.backup_every_days", 7))
    files = sorted(folder.glob("swing_*.duckdb"))
    if not force and files and (time.time() - files[-1].stat().st_mtime) < every * 86400:
        return None
    dst = folder / f"swing_{datetime.now():%Y%m%d}.duckdb"
    dst.unlink(missing_ok=True)
    if con is not None:  # the file is open (and locked on Windows): let DuckDB copy it
        src = con.execute("SELECT current_database()").fetchall()[0][0]
        con.execute(f"ATTACH '{dst.as_posix()}' AS _bk")
        try:
            con.execute(f'COPY FROM DATABASE "{src}" TO _bk')
        finally:
            con.execute("DETACH _bk")
    else:
        shutil.copy2(config.path("db"), dst)
    for old in sorted(folder.glob("swing_*.duckdb"))[:-4]:
        old.unlink(missing_ok=True)
    return str(dst)


# ------------------------------------------------------------------ entry points
def daily_update(target: date | None = None, wait: bool = False, full: bool = False) -> bool:
    """update.py: load any missing days up to target, then run engines. Returns True on success."""
    db.init_market()
    rl = RunLog("update")
    target = target or calendar.target_date()
    deadline = time.time() + float(config.get("data.publish_max_wait_hours", 4)) * 3600
    ok = True
    with db.market() as con:
        if db.is_demo(con):
            log.error("This database holds DEMO data. Run backfill.py to replace it with real NSE data "
                      "(or point paths.db in config.yaml at another file).")
            rl.add("update", "FAIL", message="database holds demo data - run backfill.py first")
            rl.flush(con)
            return False
        try:
            last = con.execute("SELECT max(date) FROM prices_raw").fetchall()[0][0]
            start = (last + timedelta(days=1)) if last else target
            days = calendar.weekdays(start, target)
            loaded_target = last is not None and last >= target
            for d in days:
                with rl.step(f"bhavcopy {d}") as s:
                    n = load_day(con, d)
                    s["rows"] = n
                    s["status"] = "OK" if n else "SKIP"
                    if d == target and n:
                        loaded_target = True
            while wait and not loaded_target and time.time() < deadline:
                mins = float(config.get("data.publish_retry_minutes", 15))
                log.info("bhavcopy for %s not out yet, retrying in %.0f min", target, mins)
                time.sleep(mins * 60)
                n = load_day(con, target)
                if n:
                    rl.add(f"bhavcopy {target}", "OK", n)
                    loaded_target = True
            fetch_extras(con, rl, target)
            calendar.refresh_calendar(con)
            run_engines(con, rl, full=full)
            with rl.step("fundamentals") as s:
                try:
                    s["rows"] = fundamentals.refresh_yfinance(con)
                except Exception as e:  # noqa: BLE001
                    s["status"], s["message"] = "WARN", str(e)
            b = backup(con)
            if b:
                rl.add("backup", "OK", message=b)
            if not loaded_target:
                rl.add("target", "WARN", message=f"{target} not published yet; ran engines on {last}")
                # Keep the existing data available for research, but make the update
                # unsuccessful so schedulers and the UI don't report stale data as fresh.
                ok = False
        except QualityError as e:
            rl.add("quality", "FAIL", message=str(e))
            ok = False
        except Exception as e:  # noqa: BLE001
            rl.add("update", "FAIL", message=f"{type(e).__name__}: {e}")
            log.exception("update failed")
            ok = False
        finally:
            rl.flush(con)
    if ok and config.get("scanboard.nightly", True):  # Scan Board re-scan, after the write lock is released
        try:
            from .scanboard import runner
            log.info("scan board: %s", runner.run_scan(str(config.get("scanboard.universe", "nifty500")), trigger="nightly"))
        except Exception:  # noqa: BLE001
            log.exception("scan board re-scan failed")
    try:
        from . import report
        if ok:
            report.generate()
    except Exception:  # noqa: BLE001
        log.exception("daily report failed")
    return ok


def backfill(years: int | None = None, until: date | None = None) -> None:
    """One-time historical load, resumable: skips dates already in prices_raw."""
    db.init_market()
    rl = RunLog("backfill")
    years = years or int(config.get("data.history_years", 5))
    until = until or calendar.target_date()
    start = until - timedelta(days=int(365.25 * years))
    with db.market() as con:
        if db.is_demo(con):
            log.warning("Removing demo data before loading real history")
            db.wipe_market(con)
            db.user_exec("DELETE FROM watchlist WHERE notes = 'demo'")
            db.user_exec("DELETE FROM trades WHERE notes = 'demo trade'")
        have = calendar.loaded_dates(con)
        todo = [d for d in calendar.weekdays(start, until) if d not in have]
        loaded = skipped = failed = 0
        t0 = time.time()
        for d in tqdm(todo, desc="bhavcopy", unit="day"):
            try:
                n = load_day(con, d, strict=False)
                loaded += bool(n)
                skipped += not n
            except QualityError as e:
                failed += 1
                log.warning("%s", e)
            except ConnectionError as e:
                failed += 1
                log.warning("download failed for %s: %s", d, e)
            except Exception as e:  # noqa: BLE001 - one unreadable day must not stop a 5-year load
                failed += 1
                log.warning("could not parse %s (%s: %s); raw file kept in data/raw/bhavcopy", d, type(e).__name__, e)
        rl.add("bhavcopy backfill", "OK" if not failed else "WARN", loaded, time.time() - t0,
               f"{loaded} loaded, {skipped} holidays/missing, {failed} failed")
        with rl.step("indices") as s:
            s["rows"] = indices.fetch(con, start=start)
        n_fno = int(config.get("data.fno_backfill_days", 60))
        recent = sorted(calendar.loaded_dates(con))[-n_fno:]
        with rl.step("fno backfill") as s:
            for d in tqdm(recent, desc="f&o", unit="day"):
                try:
                    s["rows"] += fno.fetch_futures(con, d)
                    fno.fetch_participant(con, d)
                except Exception as e:  # noqa: BLE001
                    log.debug("f&o %s: %s", d, e)
        calendar.refresh_calendar(con)
        run_engines(con, rl, full=True, refresh_universe=True)
        rl.flush(con)
