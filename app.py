"""SafeStay Streamlit pages for trip planning and the project map."""

import pandas as pd
import streamlit as st

from task5.chat import respond_to_question
from task5.hotel_page import hotel_page
from task5.project_data import (
    BEST_MONTH_PATH,
    BEST_MONTH_SOURCES,
    HOTEL_PATH,
    MONTHS,
    load_attractions,
    load_best_months,
    load_task8_neighbourhoods,
    monthly_outlook,
)

st.set_page_config(page_title="SafeStay Chicago", layout="wide")
st.title("SafeStay Chicago")
st.caption(
    "Trip planning from reported incidents, hotel prices, and local attractions."
)


def chat_page() -> None:
    # Keep both the transcript and collected fields across Streamlit reruns.
    st.header("Trip planning chat")
    if BEST_MONTH_PATH.is_file():
        with st.expander("Best months to visit Chicago"):
            rows = load_best_months(BEST_MONTH_PATH, BEST_MONTH_PATH.stat().st_mtime_ns)
            st.dataframe(
                pd.DataFrame(rows)[
                    [
                        "rank",
                        "month_name",
                        "avg_temperature_f",
                        "avg_reported_incidents",
                        "score",
                    ]
                ].rename(
                    columns={
                        "rank": "Rank",
                        "month_name": "Month",
                        "avg_temperature_f": "Average temperature (°F)",
                        "avg_reported_incidents": "Average reported incidents",
                        "score": "Score",
                    }
                ),
                hide_index=True,
            )
            st.caption(BEST_MONTH_SOURCES)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "request_fields" not in st.session_state:
        st.session_state.request_fields = {}

    if st.button("New conversation"):
        st.session_state.messages = []
        st.session_state.request_fields = {}
        st.session_state.pop("pending_topic", None)
        st.session_state.pop("pending_question", None)
        st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask about hotels, neighbourhood outlooks, or places to visit"
    )
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    answer, best_month_request = respond_to_question(question)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)
        if best_month_request:
            st.caption(BEST_MONTH_SOURCES)
        else:
            st.caption(
                "Sources: Task 1 monthly summary; Task 4 hotel prices (with retrieval time/cache age); Task 8 attractions when available."
            )


def map_page() -> None:
    # Show cached hotels and the selected month's attraction output.
    st.header("Chicago map")
    month_label = st.selectbox("Month", MONTHS, index=0)
    month = MONTHS.index(month_label) + 1
    budget = st.number_input("Nightly hotel budget (USD)", min_value=1.0, value=200.0)

    hotel_data = pd.DataFrame()
    if HOTEL_PATH.exists():
        hotel_data = pd.read_csv(HOTEL_PATH)
        hotel_data = hotel_data.loc[hotel_data.nightly_price <= budget]

    attractions = load_attractions(month)
    neighbourhoods = load_task8_neighbourhoods(month)

    # Use valid hex colours so hotel and attraction markers differ.
    points: list[dict[str, object]] = []
    if not hotel_data.empty:
        for row in hotel_data.itertuples():
            points.append(
                {
                    "latitude": row.latitude,
                    "longitude": row.longitude,
                    "color": "#1f77b4",
                }
            )
    if not attractions.empty:
        for row in attractions.itertuples():
            points.append(
                {
                    "latitude": row.latitude,
                    "longitude": row.longitude,
                    "color": "#ff7f0e",
                }
            )
    if points:
        st.map(
            pd.DataFrame(points),
            latitude="latitude",
            longitude="longitude",
            color="color",
        )
    else:
        st.info("No cached hotel or attraction coordinates are available yet.")

    # Show the same selected-month neighbourhood context below the map.
    outlook = monthly_outlook(month)
    st.subheader("Top five neighbourhoods by average reported incidents")
    st.dataframe(outlook.head(5), hide_index=True)
    if not hotel_data.empty:
        st.subheader("Hotels within budget")
        st.dataframe(hotel_data.head(10), hide_index=True)
    if not attractions.empty:
        st.subheader("Top ten places to visit")
        st.dataframe(attractions.head(10), hide_index=True)
    else:
        st.info("Task 8 attraction results are not available for this month.")

    if not neighbourhoods.empty:
        st.subheader("Top five neighbourhoods from Task 8")
        st.dataframe(neighbourhoods.head(5), hide_index=True)
    else:
        st.info("Task 8 neighbourhood results are not available for this month.")
    st.caption(
        "Incident source: Task 1. Hotel prices: Task 4 cache. Map tiles: OpenStreetMap contributors. Blue markers are hotels; orange markers are attractions."
    )


# Keep chat and map together in one local app.
chat_tab, hotel_tab, map_tab = st.tabs(["Chat", "Hotels", "Map"])
with chat_tab:
    chat_page()
with hotel_tab:
    hotel_page()
with map_tab:
    map_page()
