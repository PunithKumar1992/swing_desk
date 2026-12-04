"""Cloud bootstrap helpers for Streamlit Community Cloud.

When GITHUB_REPO is set (via st.secrets or env), downloads the latest swing.duckdb
snapshot from the `latest-data` GitHub Release on startup and whenever the release
holds a newer copy than the one loaded (checked every few minutes).

On the cloud the app never runs the update itself: the container is too small and
everything it wrote would be lost on the next restart. RUN UPDATE starts the
`Daily SwingDesk Data Update` GitHub Action instead (see trigger_update).
Local runs without GITHUB_REPO are completely unaffected.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import requests
import streamlit as st

from . import config

WORKFLOW = "daily_update.yml"
_API = "https://api.github.com/repos/{repo}"
_DL_LOCK = threading.Lock()


def _secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:  # noqa: BLE001 - no secrets.toml locally
        pass
    return os.environ.get(key, default).strip()


def is_cloud() -> bool:
    """True on Streamlit Cloud (GITHUB_REPO set): market data comes from the GitHub release, not local updates."""
    return bool(_secret("GITHUB_REPO"))


def repo() -> str:
    return _secret("GITHUB_REPO")


def _headers(accept: str = "application/vnd.github+json") -> dict:
    h = {"Accept": accept, "X-GitHub-Api-Version": "2022-11-28"}
    token = _secret("GITHUB_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def can_trigger() -> bool:
    return bool(_secret("GITHUB_TOKEN"))


def actions_url() -> str:
    return f"https://github.com/{repo()}/actions/workflows/{WORKFLOW}"


def check_password() -> None:
    """Optional password gate when APP_PASSWORD is set in st.secrets or env."""
    pw = _secret("APP_PASSWORD")
    if not pw or st.session_state.get("_cloud_authed"):
        return
    st.markdown("### SwingDesk Login")
    entered = st.text_input("Password", type="password", key="_cloud_pw")
    if st.button("Unlock", type="primary"):
        if entered == pw:
            st.session_state["_cloud_authed"] = True
            st.rerun()
        st.error("Incorrect password.")
    st.stop()


# ------------------------------------------------------------------ snapshot download
def _stamp_path() -> Path:
    """Holds the release asset's updated_at for the copy on disk, so a newer release is noticed."""
    p = config.path("db")
    return p.with_name(p.name + ".release")


def loaded_release() -> str:
    try:
        return _stamp_path().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


@st.cache_data(ttl=300, show_spinner=False)
def _release_asset(_repo: str, name: str) -> dict | None:
    """The latest-data release asset (id, url, updated_at...), checked at most every 5 minutes. None if missing."""
    resp = requests.get(_API.format(repo=_repo) + "/releases/tags/latest-data", headers=_headers(), timeout=20)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return next((a for a in resp.json().get("assets", []) if a.get("name") == name), None)


def release_info() -> dict | None:
    """Release snapshot details for the Data page, or None when unavailable."""
    if not is_cloud():
        return None
    try:
        return _release_asset(repo(), config.path("db").name)
    except Exception:  # noqa: BLE001
        return None


def ensure_cloud_data(force: bool = False) -> bool:
    """Download swing.duckdb from the `latest-data` release if missing or older than the release. True if downloaded."""
    if not is_cloud():
        return False
    db_path = config.path("db")
    if force:
        _release_asset.clear()
    try:
        asset = _release_asset(repo(), db_path.name)
    except Exception as exc:  # noqa: BLE001 - GitHub down / rate limited: keep the copy we have
        if not db_path.exists():
            st.warning(f"Cloud data sync failed ({exc}). Using empty/local database.")
        return False
    if asset is None:
        if not db_path.exists():
            st.info("No `latest-data` release found yet. Run the **Daily SwingDesk Data Update** workflow in GitHub Actions "
                    "(or upload `swing.duckdb` to a release tagged `latest-data`).")
        return False
    if db_path.exists() and loaded_release() == asset.get("updated_at", ""):
        return False  # already the newest snapshot
    with _DL_LOCK:  # several viewers can arrive together; only one downloads, the rest wait for it
        if db_path.exists() and loaded_release() == asset.get("updated_at", ""):
            return False
        return _download(asset, db_path)


def _download(asset: dict, db_path: Path) -> bool:
    token = _secret("GITHUB_TOKEN")
    dl_url = asset["url"] if token else asset["browser_download_url"]
    tmp = Path(str(db_path) + ".tmp")
    try:
        with st.spinner("Loading the latest market data…"):
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(dl_url, headers=_headers("application/octet-stream"), stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            tmp.replace(db_path)  # atomic: open read connections keep the old file until they close
            _stamp_path().write_text(asset.get("updated_at", ""), encoding="utf-8")
        st.cache_data.clear()
        return True
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        if not db_path.exists():
            st.warning(f"Cloud data sync failed ({exc}). Using empty/local database.")
        return False


# ------------------------------------------------------------------ GitHub Action
def trigger_update(mode: str = "eod") -> tuple[bool, str]:
    """Start the data-update GitHub Action. Needs GITHUB_TOKEN with Actions: Read and write on the repo."""
    if not can_trigger():
        return False, "no GITHUB_TOKEN secret is set"
    url = _API.format(repo=repo()) + f"/actions/workflows/{WORKFLOW}/dispatches"
    try:
        r = requests.post(url, headers=_headers(), json={"ref": "main", "inputs": {"mode": mode}}, timeout=20)
    except Exception as exc:  # noqa: BLE001
        return False, f"could not reach GitHub ({exc})"
    if r.status_code == 204:
        latest_run.clear()
        return True, "started"
    if r.status_code in (401, 403):
        return False, "GitHub refused the token: it needs Actions: Read and write on this repository"
    if r.status_code == 404:
        return False, "GitHub could not find the workflow (or the token cannot see this repository)"
    return False, f"GitHub answered {r.status_code}: {r.text[:200]}"


@st.cache_data(ttl=20, show_spinner=False)
def latest_run() -> dict | None:
    """Newest run of the data-update Action: status, conclusion, created_at, html_url, event. None if unknown."""
    try:
        r = requests.get(_API.format(repo=repo()) + f"/actions/workflows/{WORKFLOW}/runs",
                         headers=_headers(), params={"per_page": 1}, timeout=15)
        r.raise_for_status()
        runs = r.json().get("workflow_runs", [])
    except Exception:  # noqa: BLE001
        return None
    if not runs:
        return {}
    k = runs[0]
    return {key: k.get(key) for key in ("status", "conclusion", "created_at", "updated_at", "html_url", "event")}
