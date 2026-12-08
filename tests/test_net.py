"""NSE fetch fallbacks when the main host refuses this machine (no network). Run: pytest -q"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swingdesk.fetchers import net  # noqa: E402

URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_07122026.csv"
MIRROR = URL.replace("nsearchives", "archives")
CSV = b"SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE\n" * 3


class Resp:
    def __init__(self, status, body=CSV):
        self.status_code, self.content = status, body


class Sess:
    """Answers each URL with a fixed status and records the calls."""
    def __init__(self, name, answers, calls):
        self.name, self.answers, self.calls = name, answers, calls

    def get(self, url, timeout=None):
        self.calls.append((self.name, url))
        status = self.answers.get(url, 404)
        return Resp(status, CSV if status == 200 else b"<!DOCTYPE html><html>" + b" " * 100)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(net.time, "sleep", lambda s: None)
    monkeypatch.setattr(net.config, "get", lambda k, d=None: {"data.request_delay_sec": 0, "data.max_retries": 2}.get(k, d))
    c = net._Client()
    c.prime = lambda force=False: None
    return c


def setup(c, plain, browser):
    calls = []
    c.s = Sess("requests", plain, calls)
    c._cffi = Sess("browser", browser, calls) if browser is not None else False
    return calls


def test_plain_success_uses_one_request(client):
    calls = setup(client, {URL: 200}, {URL: 200})
    assert client.get(URL) == CSV
    assert calls == [("requests", URL)]


def test_403_falls_back_to_browser(client):
    calls = setup(client, {URL: 403}, {URL: 200})
    assert client.get(URL) == CSV
    assert calls == [("requests", URL), ("browser", URL)]


def test_403_everywhere_on_main_host_uses_mirror(client):
    calls = setup(client, {URL: 403, MIRROR: 200}, {URL: 403})
    assert client.get(URL) == CSV
    assert calls[-1] == ("requests", MIRROR)


def test_404_on_main_host_is_not_published(client):
    setup(client, {}, {})
    with pytest.raises(net.NotPublished):
        client.get(URL)


def test_403_with_browser_404_is_not_published(client):
    setup(client, {URL: 403}, {})
    with pytest.raises(net.NotPublished):
        client.get(URL)


def test_blocked_everywhere_raises_connection_error(client):
    calls = setup(client, {URL: 403, MIRROR: 403}, {URL: 403, MIRROR: 403})
    with pytest.raises(ConnectionError, match="403"):
        client.get(URL)
    assert len(calls) == 8  # 4 routes x 2 tries


def test_without_curl_cffi_still_tries_mirror(client):
    calls = setup(client, {URL: 403, MIRROR: 200}, None)
    assert client.get(URL) == CSV
    assert calls == [("requests", URL), ("requests", MIRROR)]
