"""Polite, reliable HTTP for NSE: one session, browser headers, cookie priming, throttle,
retries with backoff and a raw-file cache under data/raw/<dataset>/."""
from __future__ import annotations

import io
import logging
import threading
import time
import zipfile
from pathlib import Path

import requests

from ..core import config

log = logging.getLogger("swingdesk.net")

try:  # trust the OS certificate store (corporate TLS inspection, antivirus proxies)
    import truststore
    truststore.inject_into_ssl()
except Exception:  # noqa: BLE001
    pass

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/130.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/json,text/csv,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


class NotPublished(Exception):
    """404 / empty file: a holiday or a file that is not out yet."""


class _Client:
    def __init__(self) -> None:
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self._primed = 0.0
        self._last = 0.0
        self._lock = threading.Lock()

    def _throttle(self) -> None:
        delay = float(config.get("data.request_delay_sec", 1.5))
        wait = self._last + delay - time.time()
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()

    def prime(self, force: bool = False) -> None:
        if not force and time.time() - self._primed < 600:
            return
        try:
            self._throttle()
            self.s.get(config.get("sources.nse_home"), timeout=float(config.get("data.timeout_sec", 30)))
            self._primed = time.time()
        except requests.RequestException as e:
            log.debug("cookie priming failed: %s", e)

    def get(self, url: str, needs_cookies: bool = False) -> bytes:
        """GET with retries. Raises NotPublished on 404 or an empty/HTML body for a file URL."""
        retries = int(config.get("data.max_retries", 3))
        timeout = float(config.get("data.timeout_sec", 30))
        last: Exception | None = None
        with self._lock:
            if needs_cookies:
                self.prime()
            for attempt in range(retries):
                try:
                    self._throttle()
                    r = self.s.get(url, timeout=timeout)
                    if r.status_code == 404:
                        raise NotPublished(url)
                    if r.status_code in (401, 403):
                        self.prime(force=True)
                        raise requests.HTTPError(f"{r.status_code} for {url}")
                    r.raise_for_status()
                    body = r.content
                    if len(body) < 50 or body[:15].lower().startswith((b"<!doctype", b"<html")):
                        raise NotPublished(f"empty or HTML body for {url}")
                    return body
                except NotPublished:
                    raise
                except requests.RequestException as e:
                    last = e
                    time.sleep(2 ** attempt * 2)
        raise ConnectionError(f"failed after {retries} tries: {url} ({last})")


_client: _Client | None = None


def client() -> _Client:
    global _client
    if _client is None:
        _client = _Client()
    return _client


def raw_path(dataset: str, name: str) -> Path:
    p = config.path("raw") / dataset
    p.mkdir(parents=True, exist_ok=True)
    return p / name


def fetch_cached(url: str, dataset: str, name: str, needs_cookies: bool = False,
                 unzip: bool = False, max_age_hours: float | None = None) -> bytes:
    """Return file bytes from data/raw if present (and fresh enough), else download and cache."""
    p = raw_path(dataset, name)
    if p.exists() and p.stat().st_size > 0:
        if max_age_hours is None or time.time() - p.stat().st_mtime < max_age_hours * 3600:
            return p.read_bytes()
    body = client().get(url, needs_cookies=needs_cookies)
    if unzip:
        z = zipfile.ZipFile(io.BytesIO(body))
        body = z.read(z.namelist()[0])
    p.write_bytes(body)
    return body


_yf_session = None


def ca_bundle() -> str:
    """PEM bundle = certifi + Windows ROOT/CA stores (for curl_cffi, which ignores truststore)."""
    import ssl
    import sys

    import certifi

    out = config.path("raw") / "ca_bundle.pem"
    pems = [open(certifi.where(), encoding="utf-8").read()]
    if sys.platform == "win32":
        for store in ("ROOT", "CA"):
            try:
                for der, enc, _trust in ssl.enum_certificates(store):  # type: ignore[attr-defined]
                    if enc == "x509_asn":
                        pems.append(ssl.DER_cert_to_PEM_cert(der))
            except Exception:  # noqa: BLE001
                pass
    out.write_text("\n".join(pems), encoding="utf-8")
    return str(out)


def yf_session():
    """curl_cffi session for yfinance that trusts the OS certificate store (None if unavailable)."""
    global _yf_session
    if _yf_session is None:
        try:
            from curl_cffi import requests as cr
            _yf_session = cr.Session(impersonate="chrome", verify=ca_bundle())
        except Exception:  # noqa: BLE001
            _yf_session = False
    return _yf_session or None
