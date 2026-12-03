"""Cloud bootstrap helpers for Streamlit Community Cloud.

When GITHUB_REPO is set (via st.secrets or env), downloads the latest swing.duckdb
snapshot from the `latest-data` GitHub Release on startup or when stale.
Local runs without GITHUB_REPO are completely unaffected.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests
import streamlit as st

from . import config


def _secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:  # noqa: BLE001 - no secrets.toml locally
        pass
    return os.environ.get(key, default).strip()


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


def ensure_cloud_data() -> None:
    """Download swing.duckdb from GitHub Release `latest-data` if missing or stale."""
    repo = _secret("GITHUB_REPO")
    if not repo:
        return
    db_path = config.path("db")
    refresh_hours = float(_secret("CLOUD_REFRESH_HOURS", "12") or 12)
    if db_path.exists():
        age_hours = (time.time() - db_path.stat().st_mtime) / 3600.0
        if age_hours < refresh_hours:
            return

    token = _secret("GITHUB_TOKEN")
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    api_url = f"https://api.github.com/repos/{repo}/releases/tags/latest-data"
    try:
        with st.spinner("Syncing latest market database from cloud release…"):
            resp = requests.get(api_url, headers=headers, timeout=20)
            if resp.status_code == 404:
                if not db_path.exists():
                    st.info("No `latest-data` release found yet. Run the **Daily SwingDesk Data Update** workflow in GitHub Actions (or upload `swing.duckdb` to a release tagged `latest-data`).")
                return
            resp.raise_for_status()
            assets = resp.json().get("assets", [])
            asset = next((a for a in assets if a.get("name") == db_path.name), None)
            if asset is None:
                return
            dl_headers = {"Accept": "application/octet-stream"}
            if token:
                dl_headers["Authorization"] = f"Bearer {token}"
            dl_url = asset["url"] if token else asset["browser_download_url"]
            db_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(str(db_path) + ".tmp")
            with requests.get(dl_url, headers=dl_headers, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            tmp.replace(db_path)
    except Exception as exc:  # noqa: BLE001
        if not db_path.exists():
            st.warning(f"Cloud data sync failed ({exc}). Using empty/local database.")
