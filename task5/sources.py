"""Display saved answer sources and current ages for hotel price snapshots."""

import pandas as pd
import streamlit as st

from task5.project_data import BEST_MONTH_SOURCES


def render_sources(best_months: bool, prices: list[dict[str, object]]) -> None:
    if best_months:
        st.caption(BEST_MONTH_SOURCES)

    st.caption(
        "Sources: Task 1 Chicago reported incidents (2022–2024), "
        "Task 4 Xotelo hotel prices, and Task 8 OpenStreetMap contributors (ODbL), "
        "as used in the results."
    )
    if not prices:
        return

    provenance = pd.DataFrame(prices).drop_duplicates()
    if "price_retrieved_at" in provenance.columns:
        retrieved = pd.to_datetime(
            provenance.price_retrieved_at, utc=True, errors="coerce"
        )
        age = pd.Timestamp.now(tz="UTC") - retrieved
        provenance["price_age_hours"] = age.dt.total_seconds() / 3600

    st.caption(
        "Hotel price sources and retrieval times below describe the supplied "
        "quotes. Saved snapshots are not live quotes for a different stay. "
        "Age is recalculated when this page is displayed."
    )
    with st.expander("Hotel price sources"):
        st.dataframe(provenance, hide_index=True)
