"""Keep the user store (watchlist, journal, notes, backtests) alive on Streamlit Community Cloud.

Cloud disks are wiped on every redeploy, reboot and sleep, so data/user.sqlite would be lost. When USERDATA_REPO and
USERDATA_TOKEN are set (st.secrets or env), this module:
  * restore(): once per process, if the local file is missing, downloads a gzipped copy from a PRIVATE GitHub repo;
  * after_run(): at the end of each script run, if the file changed, uploads a consistent snapshot in a background thread.
Never point USERDATA_REPO at a public repository: the journal holds your trades.
Local runs without those secrets are unaffected.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import sqlite3
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import requests

from . import config

API = "https://api.github.com"
_lock = threading.Lock()
_state: dict = {"restored": False, "restore_status": "not configured", "can_backup": False, "sha": None,
                "last_hash": None, "last_stat": None, "last_backup": None, "last_error": None, "uploading": False}


def _secret(key: str, default: str = "") -> str:
    from .cloud_sync import _secret as s
    return s(key, default)


def settings() -> dict:
    return {"repo": _secret("USERDATA_REPO"), "token": _secret("USERDATA_TOKEN"),
            "branch": _secret("USERDATA_BRANCH", "main") or "main",
            "path": _secret("USERDATA_PATH", "swingdesk/user.sqlite.gz") or "swingdesk/user.sqlite.gz"}


def enabled() -> bool:
    s = settings()
    return bool(s["repo"] and s["token"])


def status() -> dict:
    return dict(_state, enabled=enabled(), repo=settings()["repo"])


def _headers(raw: bool = False) -> dict:
    return {"Authorization": f"Bearer {settings()['token']}", "X-GitHub-Api-Version": "2022-11-28",
            "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json"}


def _url() -> str:
    s = settings()
    return f"{API}/repos/{s['repo']}/contents/{s['path']}"


def _remote_sha() -> str | None:
    """sha of the stored file, None if it does not exist yet. Raises on any other failure."""
    r = requests.get(_url(), headers=_headers(), params={"ref": settings()["branch"]}, timeout=20)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json().get("sha")


def _db_path() -> Path:
    return config.path("user_db")


def _stat(p: Path) -> tuple:
    out = []
    for f in (p, Path(str(p) + "-wal")):
        try:
            s = f.stat()
            out.append((s.st_size, s.st_mtime_ns))
        except OSError:
            out.append(None)
    return tuple(out)


def snapshot_bytes() -> bytes:
    """A consistent copy of the user store (WAL included) via SQLite's backup API."""
    src = sqlite3.connect(str(_db_path()), timeout=10)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "snap.sqlite"
        dst = sqlite3.connect(str(tmp))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        return tmp.read_bytes()


def restore() -> None:
    """Once per process. Download the stored copy only when there is no local file, so a laptop copy is never overwritten.
    If the download fails for any reason other than 'not stored yet', backups stay off for this process: uploading an
    empty database would overwrite the good copy."""
    with _lock:
        if _state["restored"]:
            return
        _state["restored"] = True
        if not enabled():
            return
        p = _db_path()
        try:
            sha = _remote_sha()
            _state["sha"] = sha
            if p.exists():
                _state.update(restore_status="local file kept", can_backup=True)
            elif sha is None:
                _state.update(restore_status="nothing stored yet (first run)", can_backup=True)
            else:
                r = requests.get(_url(), headers=_headers(raw=True), params={"ref": settings()["branch"]}, timeout=60)
                r.raise_for_status()
                data = gzip.decompress(r.content)
                if not data.startswith(b"SQLite format 3"):
                    raise ValueError("stored file is not a SQLite database")
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = Path(str(p) + ".restore")
                tmp.write_bytes(data)
                tmp.replace(p)
                _state.update(restore_status=f"restored {len(data) / 1e6:.1f} MB", can_backup=True,
                              last_hash=hashlib.sha256(data).hexdigest())
            _state["last_stat"] = _stat(p)
        except Exception as exc:  # noqa: BLE001
            _state.update(restore_status=f"restore failed: {exc}", can_backup=False, last_error=str(exc))


def _upload(data: bytes, digest: str) -> None:
    s = settings()
    body = {"message": f"SwingDesk user data {datetime.now():%Y-%m-%d %H:%M:%S}", "branch": s["branch"],
            "content": base64.b64encode(gzip.compress(data, 6)).decode()}
    try:
        for attempt in (1, 2):
            if _state["sha"]:
                body["sha"] = _state["sha"]
            r = requests.put(_url(), headers=_headers(), json=body, timeout=120)
            if r.status_code in (409, 422) and attempt == 1:  # stored copy changed elsewhere: refresh its sha, retry once
                _state["sha"] = _remote_sha()
                continue
            r.raise_for_status()
            _state.update(sha=r.json()["content"]["sha"], last_hash=digest, last_error=None,
                          last_backup=datetime.now().isoformat(timespec="seconds"))
            return
    except Exception as exc:  # noqa: BLE001
        _state["last_error"] = f"backup failed: {exc}"
    finally:
        _state["uploading"] = False


def backup(force: bool = False, wait: bool = False) -> str:
    """Upload a snapshot if the store changed since the last backup. Returns a short status word."""
    if not enabled() or not _state["can_backup"]:
        return "off"
    p = _db_path()
    if not p.exists():
        return "no file"
    with _lock:
        st_now = _stat(p)
        if _state["uploading"] or (not force and st_now == _state["last_stat"]):
            return "unchanged" if not _state["uploading"] else "busy"
        _state["last_stat"] = st_now
        data = snapshot_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if not force and digest == _state["last_hash"]:
            return "unchanged"
        _state["uploading"] = True
    if wait:
        _upload(data, digest)
        return "error" if _state["last_error"] else "saved"
    threading.Thread(target=_upload, args=(data, digest), daemon=True).start()
    return "started"


def after_run() -> None:
    """Cheap end-of-run hook: a stat() of the file; uploads only when something was written."""
    try:
        backup()
    except Exception as exc:  # noqa: BLE001 - never break a page over a backup
        _state["last_error"] = f"backup failed: {exc}"


def replace_from_upload(data: bytes) -> str:
    """Load an uploaded SQLite file into the user store (used by the Data page). Returns an error text or ''."""
    if not data.startswith(b"SQLite format 3"):
        return "That file is not a SQLite database."
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "in.sqlite"
        tmp.write_bytes(data)
        src = sqlite3.connect(str(tmp))
        try:
            tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"trades", "watchlist"} <= tables:
                return "That database has no trades / watchlist tables, so it is not a SwingDesk user file."
            _db_path().parent.mkdir(parents=True, exist_ok=True)
            dst = sqlite3.connect(str(_db_path()), timeout=10)
            try:
                src.backup(dst)
            finally:
                dst.close()
        finally:
            src.close()
    from . import db
    db.user_conn().close()  # re-apply schema migrations to an older file
    _state["can_backup"] = enabled()  # a file the user chose on purpose may replace the stored copy
    return ""


def wait_idle(timeout: float = 120) -> None:
    """For tests and scripts: wait until a background upload finishes."""
    t0 = time.time()
    while _state["uploading"] and time.time() - t0 < timeout:
        time.sleep(0.1)
