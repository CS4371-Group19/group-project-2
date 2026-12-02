"""Hotel search controls and nearby alternatives for the Streamlit app."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from task4.hotel_search import nearby_hotels, validate_search
from task5.project_data import hotel_facts, run_hotel_search


def current_price_ages(hotels: pd.DataFrame) -> pd.DataFrame:
    """Update displayed ages without changing the original retrieval timestamps."""
    hotels = hotels.copy()
    if not hotels.empty:
        retrieved = pd.to_datetime(hotels.price_retrieved_at, utc=True, errors="coerce")
        age = pd.Timestamp.now(tz="UTC") - retrieved
        hotels["price_age_hours"] = age.dt.total_seconds() / 3600
    return hotels


def hotel_page() -> None:
    st.header("Hotel search and nearby alternatives")
    st.radio(
        "Hotel price source",
        ["Cached prices", "Live prices"],
        key="hotel_search_mode",
        help="Applies to hotel searches here and in chat. Live searches refresh provider prices.",
    )
    st.number_input(
        "Hotels to search",
        min_value=2,
        max_value=50,
        value=50,
        step=1,
        key="hotel_search_limit",
        help="Use a smaller set for a quicker live search. Recommendations cover this set only.",
    )

    with st.form("hotel_search"):
        check_in = st.date_input(
            "Check-in date", value=date.today() + timedelta(days=1)
        )
        nights = st.number_input("Nights", min_value=1, max_value=30, value=2)
        guests = st.number_input(
            "Adults sharing one room", min_value=1, max_value=32, value=2
        )
        budget = st.number_input(
            "Maximum nightly price (USD)", min_value=1.0, value=200.0
        )
        submitted = st.form_submit_button("Search hotels")

    if submitted:
        issue = validate_search("Chicago", check_in, nights, guests, budget)
        if issue:
            st.error(issue)
        else:
            with st.spinner("Searching hotel prices..."):
                hotels, warnings = run_hotel_search(
                    check_in,
                    nights,
                    guests,
                    budget,
                    st.session_state.hotel_search_mode,
                    st.session_state.hotel_search_limit,
                )
            st.session_state.hotel_results = hotels
            st.session_state.hotel_warnings = warnings
            st.session_state.hotel_search_details = (
                f"Chicago: check-in {check_in.isoformat()}, {nights} nights, "
                f"{guests} adults, maximum USD {budget:.2f}/night."
            )
            st.session_state.pop("nearby_hotel_key", None)

    if "hotel_results" not in st.session_state:
        return

    hotels = current_price_ages(st.session_state.hotel_results)
    warnings = st.session_state.hotel_warnings
    st.caption(st.session_state.hotel_search_details)
    for warning in warnings:
        st.warning(warning)

    if hotels.empty:
        st.info("No hotel data is available for this search.")
        return

    st.caption(
        "Source: Xotelo. Prices are USD per room per night; totals are nightly "
        "price times nights. Taxes and fees are not assumed included. Each row "
        "shows its source, retrieval timestamp, cache age and any provider failure."
    )
    st.dataframe(hotels, hide_index=True)

    facts = hotel_facts(hotels, warnings, include_nearby=False)
    for heading, key in (
        ("Cheapest within budget", "cheapest_within_budget"),
        (
            "Cheapest within budget outside the top-five incident areas",
            "cheapest_outside_top_five",
        ),
    ):
        st.subheader(heading)
        recommendations = facts[key]
        if recommendations:
            st.dataframe(pd.DataFrame(recommendations), hide_index=True)
        else:
            st.info("No matching priced hotel in this search.")

    st.caption(
        "Area context: Task 1 reported incidents and Task 2's top five for the "
        "check-in month. Reported incidents do not measure visitor safety."
    )
    names = dict(zip(hotels.hotel_key, hotels.hotel))
    selected_key = st.selectbox(
        "Hotel for nearby alternatives",
        options=hotels.hotel_key.tolist(),
        format_func=lambda key: f"{names[key]} ({key})",
        key="nearby_hotel_key",
    )
    alternatives = nearby_hotels(hotels, selected_key)
    st.subheader("Other retrieved hotels within 2 km")
    st.caption(
        "Distances use haversine calculations. All nearby results are included, "
        "including hotels over budget or without prices, cheapest first. "
        "This selection also applies to nearby requests in chat."
    )
    if alternatives.empty:
        st.info("No other retrieved hotels are within 2 km of this hotel.")
    else:
        st.dataframe(alternatives, hide_index=True)
