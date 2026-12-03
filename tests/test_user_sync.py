"""user_sync against a fake GitHub contents API (no network). Run: pytest -q"""
from __future__ import annotations

import base64
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swingdesk.core import db, user_sync  # noqa: E402


class FakeGitHub:
    """Stores one file like the contents API: GET json -> sha, GET raw -> bytes, PUT needs the current sha."""

    def __init__(self):
        self.content: bytes | None = None
        self.sha_n = 0
        self.puts = 0
        self.fail_get = False

    @property
    def sha(self):
        return f"sha{self.sha_n}" if self.content is not None else None

    def get(self, url, headers=None, params=None, timeout=None):
        if self.fail_get:
            return Resp(500, {})
        if self.content is None:
            return Resp(404, {})
        if "raw" in headers["Accept"]:
            return Resp(200, None, self.content)
        return Resp(200, {"sha": self.sha})

    def put(self, url, headers=None, json=None, timeout=None):
        if self.content is not None and json.get("sha") != self.sha:
            return Resp(409, {})
        self.content = base64.b64decode(json["content"])
        self.sha_n += 1
        self.puts += 1
        return Resp(200, {"content": {"sha": self.sha}})


class Resp:
    def __init__(self, code, js, content=b""):
        self.status_code, self._js, self.content = code, js, content

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def gh(tmp_path, monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(user_sync.requests, "get", fake.get)
    monkeypatch.setattr(user_sync.requests, "put", fake.put)
    monkeypatch.setenv("USERDATA_REPO", "me/private-data")
    monkeypatch.setenv("USERDATA_TOKEN", "test-token")
    monkeypatch.setenv("SWINGDESK_USER_DB", str(tmp_path / "user.sqlite"))
    fresh = dict(restored=False, restore_status="", can_backup=False, sha=None, last_hash=None, last_stat=None,
                 last_backup=None, last_error=None, uploading=False)
    monkeypatch.setattr(user_sync, "_state", dict(fresh))
    fake.reset = lambda: user_sync._state.update(dict(fresh))  # simulate a new process (cloud reboot)
    return fake


def _add_trade(sym: str) -> None:
    db.user_exec("INSERT INTO trades (symbol, side, entry, stop, qty) VALUES (?, 'long', 100, 95, 10)", (sym,))


def _symbols() -> list[str]:
    return list(db.user_query("SELECT symbol FROM trades ORDER BY id")["symbol"])


def test_backup_then_restore_after_wipe(gh, tmp_path):
    user_sync.restore()
    assert user_sync.status()["restore_status"].startswith("nothing stored")
    _add_trade("ABC")
    assert user_sync.backup(wait=True) == "saved" and gh.puts == 1
    assert user_sync.backup(wait=True) == "unchanged" and gh.puts == 1  # no write, no upload
    _add_trade("XYZ")
    assert user_sync.backup(wait=True) == "saved" and gh.puts == 2

    for f in tmp_path.glob("user.sqlite*"):  # cloud reboot: disk wiped, new process
        f.unlink()
    gh.reset()
    user_sync.restore()
    assert user_sync.status()["restore_status"].startswith("restored")
    assert _symbols() == ["ABC", "XYZ"]


def test_failed_restore_never_overwrites_the_stored_copy(gh, tmp_path):
    user_sync.restore()
    _add_trade("KEEP")
    user_sync.backup(wait=True)
    stored = gh.content
    for f in tmp_path.glob("user.sqlite*"):
        f.unlink()
    gh.reset()
    gh.fail_get = True  # GitHub down at start-up
    user_sync.restore()
    assert not user_sync.status()["can_backup"]
    db.user_conn().close()  # the app creates an empty store
    assert user_sync.backup(force=True, wait=True) == "off" and gh.content == stored


def test_local_file_is_kept_and_stale_sha_is_refreshed(gh, tmp_path):
    user_sync.restore()
    _add_trade("LOCAL")
    user_sync.backup(wait=True)
    gh.reset()
    gh.sha_n += 5  # stored copy changed elsewhere
    user_sync.restore()
    assert user_sync.status()["restore_status"] == "local file kept" and _symbols() == ["LOCAL"]
    user_sync._state["sha"] = "stale"
    _add_trade("MORE")
    assert user_sync.backup(wait=True) == "saved"


def test_replace_from_upload(gh, tmp_path):
    user_sync.restore()
    _add_trade("OLD")
    other = tmp_path / "other.sqlite"
    con = sqlite3.connect(other)
    con.executescript(db.USER_SCHEMA)
    con.execute("INSERT INTO trades (symbol) VALUES ('NEW')")
    con.commit()
    con.close()
    assert user_sync.replace_from_upload(b"not a db") != ""
    assert user_sync.replace_from_upload(other.read_bytes()) == ""
    assert _symbols() == ["NEW"]


def test_disabled_without_secrets(monkeypatch, tmp_path):
    monkeypatch.delenv("USERDATA_REPO", raising=False)
    monkeypatch.delenv("USERDATA_TOKEN", raising=False)
    monkeypatch.setattr(user_sync, "_state", dict(user_sync._state, restored=False, can_backup=False))
    user_sync.restore()
    assert not user_sync.enabled() and user_sync.backup() == "off"
