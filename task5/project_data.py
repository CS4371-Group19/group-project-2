"""Cached project tables and facts shared by the chat and map pages."""

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from task4.geography import load_boundaries
from task4.hotel_search import BOUNDARY_PATH, nearby_hotels, search_hotels
from task8.best_places import build_neighbourhood_ranking

ROOT = Path(__file__).resolve().parents[1]
T2_PATH = ROOT / "task1/data/neighbourhood_month.parquet"
HOTEL_PATH = ROOT / "task4/output/t4_hotels.csv"
TASK8_OUTPUT_PATH = ROOT / "task8/output"
BEST_MONTH_PATH = ROOT / "task6/output/t6_best_months.csv"
BEST_MONTH_SOURCES = "Sources: Chicago temperature data (2020–2024) and Task 1 reported incidents (2022–2024)."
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
    period = monthly.loc[monthly.year.between(2022, 2024)]
    baseline = period.groupby("community_area").total_incidents.sum() / 36
    areas["all_month_average"] = areas.community_area.map(baseline).fillna(0)
    areas["seasonal_ratio"] = areas.average_incidents.div(
        areas.all_month_average.where(areas.all_month_average != 0)
    )
    areas["persons"] = areas.persons / 3
    areas["property"] = areas.property / 3
    names = {str(area.number): area.name for area in load_boundaries(BOUNDARY_PATH)}
    areas["neighbourhood"] = areas.community_area.map(names)
    return areas.sort_values(
        ["average_incidents", "community_area"], ascending=[False, True]
    )


@st.cache_data
def load_task8_table(path: Path, modified_at: int) -> pd.DataFrame:
    return pd.read_csv(path)


def task8_table(filename: str) -> pd.DataFrame:
    path = TASK8_OUTPUT_PATH / filename
    if not path.is_file():
        return pd.DataFrame()
    return load_task8_table(path, path.stat().st_mtime_ns)


def load_attractions(month: int) -> pd.DataFrame:
    month_name = MONTHS[month - 1].lower()
    return task8_table(f"t8_attractions_{month_name}.csv")


def load_task8_neighbourhoods(month: int) -> pd.DataFrame:
    month_name = MONTHS[month - 1].lower()
    return task8_table(f"t8_neighbourhoods_{month_name}.csv")


@st.cache_data
def load_best_months(path: Path, modified_at: int) -> list[dict[str, object]]:
    rankings = pd.read_csv(path)
    best_months = rankings.nsmallest(3, "rank")
    return best_months.to_dict("records")


def feature_facts(
    topic: str, month: int, fields: dict[str, object]
) -> dict[str, object]:
    facts: dict[str, object] = {"request_context": fields}

    if topic in {"outlook", "lowest_outlook", "seasonal_outlook"}:
        outlook = monthly_outlook(month)
        if topic == "lowest_outlook":
            outlook = outlook.sort_values(["average_incidents", "community_area"])
            key = "month_outlook_bottom_five"
        elif topic == "seasonal_outlook":
            outlook = outlook.sort_values(
                ["seasonal_ratio", "community_area"], ascending=[False, True]
            )
            key = "seasonal_outlook"
        else:
            key = "month_outlook_top_five"
        facts[key] = outlook.head(5).to_dict("records")

    elif topic == "attractions":
        attractions = load_attractions(month)
        phrases = fields.get("preferences")
        preferences = ""
        if isinstance(phrases, list):
            preference_text = " ".join(str(phrase) for phrase in phrases)
            preferences = preference_text.casefold()

        categories = [
            category
            for category in ("museum", "park", "gallery", "zoo", "aquarium")
            if category in preferences
        ]

        if categories and not attractions.empty:
            attractions = attractions.loc[attractions.category.isin(categories)]

        facts["task8_attractions"] = attractions.head(10).to_dict("records")
        facts["price_context"] = (
            "Attraction hotel prices are from the saved Task 4 snapshot, not quotes for a new stay."
        )
    elif topic == "neighbourhoods":
        attractions = load_attractions(month)
        if attractions.empty or not HOTEL_PATH.is_file():
            facts["task8_neighbourhoods"] = []
        else:
            budget = fields["max_price_per_night"]
            if not isinstance(budget, (int, float)):
                raise ValueError(
                    "A nightly budget is required for neighbourhood rankings."
                )
            hotels = pd.read_csv(HOTEL_PATH)
            incidents = monthly_outlook(month).rename(
                columns={"average_incidents": "month_avg_incidents"}
            )
            incidents["community_area"] = incidents.community_area.astype(int)
            ranked = build_neighbourhood_ranking(
                attractions,
                incidents,
                hotels,
                load_boundaries(BOUNDARY_PATH),
                float(budget),
            )
            facts["task8_neighbourhoods"] = ranked.head(5).to_dict("records")
            facts["price_context"] = (
                "Budget comparisons use saved Task 4 prices, not live quotes for the requested month."
            )
            provenance_columns = ["check_in", "check_out", "price_retrieved_at"]
            price_provenance = hotels[provenance_columns].drop_duplicates()
            facts["price_provenance"] = price_provenance.to_dict("records")

    return facts


def cached_hotel_search(
    check_in: date, nights: int, guests: int, budget: float, limit: int = 50
) -> tuple[pd.DataFrame, list[str]]:
    return search_hotels(check_in, nights, guests, budget, limit=limit, offline=True)


def run_hotel_search(
    check_in: date,
    nights: int,
    guests: int,
    budget: float,
    mode: str,
    limit: int,
) -> tuple[pd.DataFrame, list[str]]:
    if mode == "Cached prices":
        return cached_hotel_search(check_in, nights, guests, budget, limit)

    return search_hotels(check_in, nights, guests, budget, limit=limit, refresh=True)


def hotel_facts(
    hotels: pd.DataFrame,
    warnings: list[str],
    include_nearby: bool,
    selected_hotel_key: str | None = None,
) -> dict[str, object]:
    """Compute recommendations explicitly before requesting an LLM summary."""
    facts: dict[str, object] = {
        "affordable_hotels": [],
        "cheapest_within_budget": [],
        "cheapest_outside_top_five": [],
        "hotel_warnings": warnings,
    }
    if hotels.empty:
        return facts

    hotels = hotels.sort_values(["nightly_price", "hotel_key"], na_position="last")
    # Keep provenance and all site quotes, without duplicating provider internals.
    columns = [
        "hotel_key",
        "hotel",
        "neighbourhood",
        "nightly_price",
        "cheapest_site",
        "stay_total",
        "prices_by_site",
        "in_task2_top_five",
        "price_source",
        "price_retrieved_at",
        "price_age_hours",
        "warning",
    ]
    offer_columns = [column for column in columns if column in hotels.columns]
    affordable = hotels.loc[hotels.within_budget == 1]
    outside_top_five = affordable.loc[affordable.in_task2_top_five == 0]
    facts["affordable_hotels"] = affordable.head(10)[offer_columns].to_dict("records")
    facts["cheapest_within_budget"] = affordable.head(1)[offer_columns].to_dict(
        "records"
    )
    facts["cheapest_outside_top_five"] = outside_top_five.head(1)[
        offer_columns
    ].to_dict("records")
    facts["recommendation_context"] = (
        "Cheapest means cheapest among the retrieved hotels with returned prices. "
        "Outside top five means outside the month's five areas with most reported "
        "incidents, not a claim of safety. Empty recommendations mean no match."
    )

    if not include_nearby:
        return facts

    if selected_hotel_key is not None:
        selected = hotels.loc[hotels.hotel_key == selected_hotel_key]
        if selected.empty:
            raise ValueError("Choose a nearby-search hotel from the current results.")
        chosen_hotel = selected.iloc[0]
    elif not affordable.empty:
        chosen_hotel = affordable.iloc[0]
    else:
        return facts

    alternatives = nearby_hotels(hotels, str(chosen_hotel.hotel_key))
    nearby_columns = offer_columns + ["distance_km"]
    facts["nearby_hotels"] = alternatives[nearby_columns].to_dict("records")
    facts["nearby_search"] = {
        "radius_km": 2,
        "chosen_hotel": chosen_hotel.hotel,
        "chosen_hotel_key": chosen_hotel.hotel_key,
    }
    cheaper_alternatives = alternatives.loc[
        alternatives.nightly_price < chosen_hotel.nightly_price
    ]
    # Keys identify the cheaper subset without repeating every hotel offer.
    facts["cheaper_nearby_hotel_keys"] = cheaper_alternatives.hotel_key.tolist()
    return facts
