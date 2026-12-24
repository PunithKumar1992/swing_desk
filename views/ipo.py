"""IPO calendar and unofficial GMP from IPO Guru and GMP Today."""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone

import pandas as pd
import requests
import streamlit as st

from ui import components as ui

API_BASE = "https://www.ipoguru.in/api/v2"
GMP_URL = "https://gmptoday.in/api/gmp.json"
IPO_SOURCE_URL = "https://www.ipoguru.in/"
GMP_SOURCE_URL = "https://gmptoday.in/api/"


def _api_key() -> str:
    """Read the provider key only on the server; never ask for it in page controls."""
    try:
        value = st.secrets.get("IPOGURU_API_KEY", "")
    except Exception:  # no local secrets.toml
        value = ""
    return str(value or os.environ.get("IPOGURU_API_KEY", "")).strip()


@st.cache_data(ttl=86400, show_spinner="Loading the IPO calendar and latest GMP…", max_entries=2)
def _load_ipo_snapshot() -> tuple[list[dict], str]:
    """One daily cached collection request; free plan permits only 10 requests/day."""
    key = _api_key()
    if not key:
        raise RuntimeError("IPO Guru API key is not configured. Add IPOGURU_API_KEY to Streamlit Secrets.")
    response = requests.get(
        f"{API_BASE}/ipos", headers={"X-API-KEY": key, "Accept": "application/json"},
        params={"months": 0}, timeout=(5, 25),
    )
    if response.status_code == 429:
        raise RuntimeError("IPO Guru rate limit reached. The cached snapshot will remain available when the provider allows another request.")
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("success") is False:
        raise RuntimeError("IPO Guru returned an unsuccessful or invalid response.")
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise RuntimeError("IPO Guru response did not include an IPO list.")
    clean = [row for row in rows if isinstance(row, dict)]
    return clean, datetime.now(timezone.utc).isoformat()


@st.cache_data(ttl=86400, show_spinner=False, max_entries=2)
def _load_gmp_snapshot() -> list[dict]:
    """Fetch GMP Today's public, no-key JSON feed."""
    response = requests.get(GMP_URL, headers={"Accept": "application/json"}, timeout=(5, 25))
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("GMP Today returned an invalid JSON response.")
    rows = payload.get("ipos") or payload.get("data") or []
    if isinstance(rows, dict):
        rows = list(rows.values())
    if not isinstance(rows, list):
        raise RuntimeError("GMP Today response did not include an IPO list.")
    updated_at = payload.get("updated_at") or payload.get("generated_at") or ""
    return [{**row, "_feed_updated_at": updated_at} for row in rows if isinstance(row, dict)]


def _money(value) -> str:
    if value in (None, ""):
        return "Not reported"
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return str(value)


def _date(value) -> str:
    if not value:
        return "Not announced"
    parsed = pd.to_datetime(value, errors="coerce")
    return "Not announced" if pd.isna(parsed) else parsed.strftime("%d %b %Y")


def _gmp_fields(row: dict) -> tuple[str, str, str]:
    raw_gmp = row.get("gmp")
    gmp = raw_gmp if isinstance(raw_gmp, dict) else {}
    price = (gmp.get("price") if gmp else
             row.get("gmp_median") if row.get("gmp_median") is not None else raw_gmp)
    if price in (None, ""):
        return "Not reported", "Not reported", ""
    percent = (gmp.get("percentage") or row.get("est_listing_gain_pct")
               or row.get("gmpPercent") or row.get("gmp_percent"))
    label = (gmp.get("updated_at_label") or gmp.get("updated_at") or row.get("gmpUpdatedAt")
             or row.get("gmp_updated_at") or row.get("_feed_updated_at") or "Timestamp not supplied")
    return _money(price), (f"{percent}%" if percent not in (None, "") else "Not reported"), str(label)


def _normal_name(value) -> str:
    name = re.sub(r"\b(limited|ltd|private|pvt|company|co)\b", " ", str(value or "").casefold())
    return re.sub(r"[^a-z0-9]+", "", name)


def _table(rows: list[dict]) -> pd.DataFrame:
    data = []
    for row in rows:
        gmp_value, gmp_pct, gmp_time = _gmp_fields(row)
        data.append({
            "IPO": row.get("display_name") or row.get("name") or "Unnamed IPO",
            "Board": row.get("type") or "Not reported",
            "Sector": row.get("sector") or "Not reported",
            "Open date": _date(row.get("open_date")),
            "Close date": _date(row.get("close_date")),
            "Listing date": _date(row.get("listing_date")),
            "Price band": row.get("price_band") or "Not announced",
            "Issue size (₹ cr)": row.get("issue_size") or "Not reported",
            "Lot size": row.get("lot_size") or "Not reported",
            "Min investment": _money(row.get("min_investment")),
            "Subscription (×)": row.get("subscription_total") or "Not reported",
            "GMP (₹)": gmp_value,
            "GMP (%)": gmp_pct,
            "GMP updated": gmp_time or "Not reported",
            "Status": row.get("status") or "Unknown",
        })
    return pd.DataFrame(data)


@st.fragment(run_every="24h")
def _render_snapshot() -> None:
    try:
        rows, fetched_at = _load_ipo_snapshot()
    except requests.RequestException as exc:
        st.error(f"Could not load IPO data from IPO Guru: {exc}")
        st.caption("Check the API key, provider availability, and Streamlit Secrets. No IPO or GMP values are fabricated.")
        return
    except (RuntimeError, ValueError) as exc:
        st.info(str(exc))
        return

    if not rows:
        st.info("The provider returned no IPO records.")
        return
    st.caption(f"Provider snapshot fetched {pd.to_datetime(fetched_at, utc=True).strftime('%d %b %Y, %H:%M UTC')} · {len(rows)} records")

    gmp_error = ""
    try:
        gmp_rows = _load_gmp_snapshot()
    except (requests.RequestException, RuntimeError, ValueError) as exc:
        gmp_rows = []
        gmp_error = f"Could not load GMP Today feed: {exc}"
    gmp_by_slug: dict[str, dict] = {}
    gmp_by_name: dict[str, dict] = {}
    for item in gmp_rows:
        raw_gmp = item.get("gmp")
        nested_gmp = raw_gmp if isinstance(raw_gmp, dict) else {}
        canonical = {
            "price": (nested_gmp.get("price") if nested_gmp else
                      item.get("gmp_median") if item.get("gmp_median") is not None else raw_gmp),
            "percentage": (nested_gmp.get("percentage") or item.get("est_listing_gain_pct")
                           or item.get("gmpPercent") or item.get("gmp_percent")),
            "updated_at_label": (nested_gmp.get("updated_at_label") or nested_gmp.get("updated_at")
                                 or item.get("gmpUpdatedAt") or item.get("gmp_updated_at") or item.get("scrapedAt")
                                 or item.get("_feed_updated_at")),
        }
        if item.get("slug"):
            gmp_by_slug[str(item["slug"])] = canonical
        name = item.get("name") or item.get("company") or item.get("display_name")
        if name:
            gmp_by_name[_normal_name(name)] = canonical
    matched = 0
    with_gmp = 0
    for row in rows:
        extra_gmp = gmp_by_slug.get(str(row.get("slug"))) or gmp_by_name.get(_normal_name(row.get("display_name") or row.get("name")), {})
        if extra_gmp:
            row["gmp"] = extra_gmp
            matched += 1
            if extra_gmp.get("price") not in (None, ""):
                with_gmp += 1
    if gmp_error:
        st.caption(gmp_error)
    else:
        st.caption(f"GMP Today feed: {len(gmp_rows)} records · {matched} matched to this calendar · {with_gmp} have a reported GMP value.")

    statuses = ["Upcoming", "Open", "Closed", "Listed"]
    tabs = st.tabs(statuses)
    for tab, status in zip(tabs, statuses):
        with tab:
            selected = [r for r in rows if
                        (str(r.get("status", "")).casefold() == status.casefold()
                         and (status != "Closed" or not r.get("is_listed")))
                        or (status == "Listed" and r.get("is_listed") is True)]
            if not selected:
                ui.empty(f"No {status.lower()} IPO records in the current provider snapshot.")
                continue
            st.dataframe(_table(selected), hide_index=True, use_container_width=True)
            names = {str(r.get("display_name") or r.get("name") or r.get("slug")): r for r in selected}
            chosen = st.selectbox(f"View {status.lower()} IPO details", list(names), key=f"ipo_detail_{status}")
            row = names[chosen]
            gmp_value, gmp_pct, gmp_time = _gmp_fields(row)
            a, b, c, d = st.columns(4)
            a.metric("Issue price / band", row.get("price_band") or _money(row.get("issue_price")))
            b.metric("Latest reported GMP", gmp_value)
            c.metric("GMP percentage", gmp_pct)
            d.metric("Subscription", f"{row['subscription_total']}×" if row.get("subscription_total") else "Not reported")
            st.caption(f"GMP observation time: {gmp_time or 'Not reported'}")
            details = {
                "Company": row.get("name"), "Board": row.get("type"), "Sector": row.get("sector"),
                "Industry": row.get("industry"), "Open date": _date(row.get("open_date")),
                "Close date": _date(row.get("close_date")), "Allotment date": _date(row.get("allotment_date")),
                "Listing date": _date(row.get("listing_date")), "Issue size (₹ crore)": row.get("issue_size"),
                "Lot size (shares)": row.get("lot_size"), "Minimum investment": _money(row.get("min_investment")),
                "Listing price (if listed)": _money(row.get("listing_price")),
                "Listing gain (if listed)": (f"{row['listing_gain_percent']}%" if row.get("listing_gain_percent") is not None else "Not reported"),
            }
            st.dataframe(pd.DataFrame([{"Detail": k, "Value": v if v not in (None, "") else "Not reported"} for k, v in details.items()]),
                         hide_index=True, use_container_width=True)
            if row.get("web_url"):
                st.markdown(f"[Open IPO Guru source page]({row['web_url']})")


def render() -> None:
    ui.page_header("Research", "IPO Calendar & GMP", "Review upcoming, open, closed and listed IPOs with the latest available GMP observation.")
    st.warning(
        "GMP is unofficial, unverified and may be stale or unavailable. It is not an exchange price, listing forecast, "
        "or investment recommendation. Confirm issue terms and dates with NSE/BSE and the offer documents."
    )
    st.markdown(
        f"**IPO calendar: [IPO Guru]({IPO_SOURCE_URL}) · GMP: [GMP Today]({GMP_SOURCE_URL})** "
        "· GMP feed is public and needs no API key; SwingDesk caches both sources for 24 hours."
    )
    st.caption("GMP Today’s public JSON is a sample of its three strongest live IPO signals, not a complete GMP list; other IPOs may show as unavailable.")

    left, right = st.columns([1, 4])
    if left.button("Refresh IPO data", type="secondary", help="Fetches fresh IPO calendar and GMP snapshots from their respective providers."):
        _load_gmp_snapshot.clear()
        _load_ipo_snapshot.clear()
        st.rerun()
    right.caption("The open page refreshes both provider snapshots daily. GMP Today does not require an API key.")
    _render_snapshot()

    with ui.panel("How to read GMP", "UNOFFICIAL DATA"):
        st.markdown(
            "- GMP comes from an unofficial grey market and may be missing, delayed, or different across sources.\n"
            "- Any provider estimate of listing price is arithmetic only; SwingDesk does not treat it as a forecast.\n"
            "- IPO details and exchange status should be verified against the latest NSE/BSE notices and offer documents."
        )
