"""SafeStay local Streamlit app for Tasks 2, 4, 6, and 8."""

import re
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from task5.assistant import extract_fields, grounded_answer
from task5.number_check import unsupported_numbers
from task4.hotel_search import search_hotels, validate_search

ROOT = Path(__file__).resolve().parent
T2_PATH = ROOT / "task1/data/neighbourhood_month.parquet"
HOTEL_PATH = ROOT / "task4/output/t4_hotels.csv"
ATTRACTION_PATH = ROOT / "task8/output"
BEST_MONTH_PATH = ROOT / "task6/output/t6_best_months.csv"
BEST_MONTH_SOURCES = "Sources: Chicago temperature data (2020–2024) and Task 1 reported incidents (2022–2024)."
BEST_MONTH_QUESTION = re.compile(
    r"\b(?:best|ideal|most comfortable)\s+(?:time|months?)\b"
    r"|\bmonths?\b[^?]*\b(?:best|ideal|most comfortable)\b",
    re.IGNORECASE,
)
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

st.set_page_config(page_title="SafeStay Chicago", layout="wide")
st.title("SafeStay Chicago")
st.caption(
    "Trip planning from reported incidents, hotel prices, and local attractions."
)


@st.cache_data
def monthly_outlook(month: int) -> pd.DataFrame:
    # Include all 77 areas so places with no reports remain in the ranking.
    monthly = pd.read_parquet(T2_PATH)
    subset = monthly.loc[monthly.year.between(2022, 2024) & (monthly.month == month)]
    totals = subset.groupby("community_area").agg(
        incidents=("total_incidents", "sum"),
        persons=("persons_incidents", "sum"),
        property=("property_incidents", "sum"),
    )
    areas = pd.DataFrame({"community_area": [str(value) for value in range(1, 78)]})
    areas = areas.merge(totals, left_on="community_area", right_index=True, how="left")
    areas = areas.fillna(0)
    areas["average_incidents"] = areas.incidents / 3
    return areas.sort_values("average_incidents", ascending=False)


@st.cache_data
def load_attractions(month: int) -> pd.DataFrame:
    # Task 8 outputs are optional until that part has been implemented.
    path = ATTRACTION_PATH / f"t8_attractions_{MONTHS[month - 1].lower()}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_best_months(path: Path, modified_at: int) -> list[dict[str, object]]:
    return pd.read_csv(path).nsmallest(3, "rank").to_dict("records")


def best_month_answer(question: str) -> str:
    if not BEST_MONTH_PATH.is_file():
        return "The best-month rankings are not available yet."
    months = load_best_months(BEST_MONTH_PATH, BEST_MONTH_PATH.stat().st_mtime_ns)
    facts = {"best_months": months}
    reply = grounded_answer(question, facts)
    if not unsupported_numbers(reply, facts):
        return reply
    rows = [
        f"- {row['month_name']}: average temperature {row['avg_temperature_f']:.2f} °F, "
        f"average reported incidents {row['avg_reported_incidents']:,.2f}."
        for row in months
    ]
    return "Here are the three highest-ranked months from Task 6:\n" + "\n".join(rows)


@st.cache_data
def cached_hotel_search(
    check_in: date, nights: int, guests: int, budget: float
) -> tuple[pd.DataFrame, list[str]]:
    return search_hotels(check_in, nights, guests, budget, offline=True)


def chat_page() -> None:
    # Keep both the transcript and collected fields across Streamlit reruns.
    st.header("Trip planning chat")
    if BEST_MONTH_PATH.is_file():
        with st.expander("Best months to visit Chicago"):
            rows = load_best_months(BEST_MONTH_PATH, BEST_MONTH_PATH.stat().st_mtime_ns)
            st.dataframe(
                pd.DataFrame(rows)[[
                    "rank", "month_name", "avg_temperature_f", "avg_reported_incidents", "score",
                ]].rename(columns={
                    "rank": "Rank",
                    "month_name": "Month",
                    "avg_temperature_f": "Average temperature (°F)",
                    "avg_reported_incidents": "Average reported incidents",
                    "score": "Score",
                }),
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

    # Extract fields with the recent conversation so follow-up answers are retained.
    best_month_request = bool(BEST_MONTH_QUESTION.search(question))
    try:
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in st.session_state.messages[:-1]
        ]
        fields = extract_fields(question, date.today().isoformat(), history)
        st.session_state.request_fields.update(
            {key: value for key, value in fields.items() if value is not None}
        )
        fields = st.session_state.request_fields

        # Ask for missing required details before loading project data.
        if fields.get("city", "Chicago").casefold() != "chicago":
            answer = "This project supports Chicago only."
        elif best_month_request:
            answer = best_month_answer(question)
        else:
            missing = [
                key
                for key in (
                    "month",
                    "check_in",
                    "nights",
                    "guests",
                    "max_price_per_night",
                )
                if fields.get(key) is None
            ]
            if missing:
                prompts = {
                    "month": "Which month should I use for the neighbourhood outlook?",
                    "check_in": "What is your hotel check-in date?",
                    "nights": "How many nights will you stay?",
                    "guests": "How many adults will share one room?",
                    "max_price_per_night": "What is your nightly budget in USD?",
                }
                answer = prompts[missing[0]]
            else:
                month = int(fields["month"])
                budget = float(fields["max_price_per_night"])
                start = date.fromisoformat(str(fields["check_in"]))
                nights = int(fields["nights"])
                guests = int(fields["guests"])
                issue = validate_search("Chicago", start, nights, guests, budget)
                if issue:
                    answer = issue
                else:
                    # Reuse Task 4 cache and ground the reply in project outputs.
                    with st.spinner(
                        "Loading cached hotel prices and neighbourhood results..."
                    ):
                        hotels, warnings = cached_hotel_search(
                            start, nights, guests, budget
                        )
                    outlook = monthly_outlook(month)
                    attractions = load_attractions(month)
                    facts = {
                        "user_preferences": fields.get("preferences"),
                        "month_outlook_top_five": outlook.head(5).to_dict("records"),
                        "affordable_hotels": hotels.loc[hotels.within_budget == 1]
                        .head(10)
                        .to_dict("records")
                        if not hotels.empty
                        else [],
                        "attractions": attractions.head(10).to_dict("records")
                        if not attractions.empty
                        else [],
                        "hotel_warnings": warnings,
                    }
                    answer = grounded_answer(question, facts)
                    if unsupported_numbers(answer, facts):
                        answer = "I could not verify the numbers in that reply against the project data."
    except (ValueError, KeyError, OSError, requests.RequestException) as error:
        answer = f"I could not complete that request: {error}"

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
        st.info("Task 8 attraction results are not available yet.")
    st.caption(
        "Incident source: Task 1. Hotel prices: Task 4 cache. Map tiles: OpenStreetMap contributors. Blue markers are hotels; orange markers are attractions."
    )


# Keep chat and map together in one local app.
chat_tab, map_tab = st.tabs(["Chat", "Map"])
with chat_tab:
    chat_page()
with map_tab:
    map_page()
