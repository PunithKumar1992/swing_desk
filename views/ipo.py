"""IPO issue and user-supplied GMP review workspace."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from ui import components as ui
from ui.theme import C


def render() -> None:
    ui.page_header("Research", "IPO GMP Analysis", "Review IPO terms and record unofficial GMP observations with their source and timestamp.")
    st.warning(
        "GMP is unofficial, unverified and may not represent an executable price. It is not a forecast or recommendation. "
        "Enter figures only when you have a source you are permitted to use. Subscription and issue details should be checked against the exchanges."
    )
    with st.form("ipo_gmp_entry", clear_on_submit=False):
        a, b, c = st.columns(3)
        name = a.text_input("IPO / company")
        symbol = b.text_input("Symbol (optional)")
        issue_price = c.number_input("Issue price (₹)", min_value=0.0, step=1.0)
        d, e, f = st.columns(3)
        gmp = d.number_input("Observed GMP (₹)", step=1.0, help="Unofficial user-entered observation; not fetched or verified by SwingDesk.")
        subscription = e.number_input("Total subscription (×, optional)", min_value=0.0, step=0.1)
        source = f.text_input("GMP source / URL")
        observed_at = st.text_input("Observed at (local time)", value=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"))
        submitted = st.form_submit_button("Add IPO snapshot", type="primary")
    if submitted:
        if not name.strip() or issue_price <= 0 or not source.strip():
            st.error("Enter the IPO name, a positive issue price, and the GMP source.")
        else:
            rows = st.session_state.get("ipo_gmp_rows", [])
            rows.insert(0, {"IPO": name.strip(), "Symbol": symbol.strip(), "Issue price ₹": issue_price,
                            "Observed GMP ₹": gmp, "Implied listing ₹": issue_price + gmp,
                            "Implied premium %": gmp / issue_price * 100,
                            "Subscription ×": subscription or None, "Source": source.strip(), "Observed at": observed_at.strip()})
            st.session_state.ipo_gmp_rows = rows[:100]
    rows = st.session_state.get("ipo_gmp_rows", [])
    if rows:
        df = pd.DataFrame(rows)
        with ui.panel("Recorded IPO observations", f"{len(df)} snapshots · session only"):
            st.dataframe(df, hide_index=True, use_container_width=True,
                         column_config={"Issue price ₹": st.column_config.NumberColumn(format="₹ %.2f"),
                                        "Observed GMP ₹": st.column_config.NumberColumn(format="₹ %.2f"),
                                        "Implied listing ₹": st.column_config.NumberColumn(format="₹ %.2f"),
                                        "Implied premium %": st.column_config.NumberColumn(format="%.1f%%"),
                                        "Subscription ×": st.column_config.NumberColumn(format="%.1fx")})
            st.download_button("Export snapshots CSV", df.to_csv(index=False), "ipo_gmp_snapshots.csv", "text/csv")
            if st.button("Clear IPO snapshots", key="ipo_gmp_clear"):
                st.session_state.pop("ipo_gmp_rows", None)
                st.rerun()
    else:
        ui.empty("No IPO snapshots recorded in this session yet.")
    with ui.panel("How to read this", "GMP IS NOT OFFICIAL"):
        st.markdown(
            "- **Implied listing price** = issue price + the GMP you entered. It is a simple arithmetic estimate, not a predicted listing price.\n"
            "- Record the source and observation time each time; GMP can change quickly and sources can disagree.\n"
            "- This first version does not fetch IPO calendars, subscription updates, or GMP automatically."
        )
