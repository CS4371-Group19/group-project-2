"""Route chat requests while preserving conversation and evaluation state."""

from datetime import date

import requests
import streamlit as st

from task4.hotel_search import validate_search
from task5 import assistant
from task5.project_data import (
    BEST_MONTH_PATH,
    feature_facts,
    hotel_facts,
    hotel_price_provenance,
    load_best_months,
    run_hotel_search,
)
from task5.responses import checked_answer
from task5.routing import request_topics


def respond_to_question(question: str) -> tuple[str, bool]:
    """Process the latest user message after it has been added to the transcript."""
    topics = request_topics(question)
    answer_question = question

    if not topics:
        topics = st.session_state.get("active_topics", ["unsupported"])
        original_question = st.session_state.get("active_question", "")
        answer_question = f"{original_question}\nLatest update: {question}"

    best_month_request = "best_months" in topics
    st.session_state.answer_diagnostics = {}
    st.session_state.response_action = "other"
    st.session_state.follow_up_field = ""

    try:
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in st.session_state.messages[:-1]
        ]
        with st.spinner("Understanding your request..."):
            fields = assistant.extract_fields(
                question, date.today().isoformat(), history
            )
        previous_check_in = st.session_state.request_fields.get("check_in")
        if fields.get("check_in") and fields["check_in"] != previous_check_in:
            fields["month"] = date.fromisoformat(str(fields["check_in"])).month
        st.session_state.request_fields.update(
            {key: value for key, value in fields.items() if value is not None}
        )
        fields = st.session_state.request_fields

        # Only hotel searches need the booking details required by Task 4.
        city = fields.get("city")
        if "unsupported" in topics:
            st.session_state.response_action = "decline"
            answer = "I can only help with trip planning: Chicago hotels, reported incidents, attractions and best months."
        elif city is None:
            st.session_state.active_topics = topics
            st.session_state.active_question = answer_question
            st.session_state.response_action = "follow_up"
            st.session_state.follow_up_field = "city"
            answer = "Which city are you visiting? This project covers Chicago."
            if fields.get("month") is not None:
                st.session_state.request_fields["month"] = fields["month"]
            if fields.get("max_price_per_night") is not None:
                st.session_state.request_fields["max_price_per_night"] = fields[
                    "max_price_per_night"
                ]
            if fields.get("preferences") is not None:
                st.session_state.request_fields["preferences"] = fields["preferences"]
        elif str(city).strip().casefold() != "chicago":
            st.session_state.response_action = "decline"
            answer = "This project supports Chicago only."
        else:
            st.session_state.active_topics = topics
            st.session_state.active_question = answer_question

            month = fields.get("month")
            hotel_request = bool(set(topics) & {"hotels", "nearby"})
            hotel_fields = ("check_in", "nights", "guests", "max_price_per_night")
            if month is None and fields.get("check_in"):
                month = date.fromisoformat(str(fields["check_in"])).month

            missing: list[str] = []
            if hotel_request:
                missing.extend(key for key in hotel_fields if fields.get(key) is None)

            # Hotel check-in supplies its month once that date is collected.
            needs_month = any(topic != "best_months" for topic in topics)
            if month is None and needs_month and not hotel_request:
                missing.append("month")

            if "neighbourhoods" in topics and fields.get("max_price_per_night") is None:
                missing.append("max_price_per_night")

            if missing:
                st.session_state.response_action = "follow_up"
                st.session_state.follow_up_field = missing[0]
                prompts = {
                    "city": "Which city are you visiting? This project covers Chicago.",
                    "month": "Which month should I use for the neighbourhood or attraction results?",
                    "check_in": "What is your hotel check-in date?",
                    "nights": "How many nights will you stay?",
                    "guests": "How many adults will share one room?",
                    "max_price_per_night": "What is your maximum nightly budget in USD?",
                }
                answer = prompts[missing[0]]
            else:
                fields["month"] = month
                facts: dict[str, object] = {"request_context": fields}
                for topic in topics:
                    if topic == "best_months":
                        if BEST_MONTH_PATH.is_file():
                            facts["best_months"] = load_best_months(
                                BEST_MONTH_PATH, BEST_MONTH_PATH.stat().st_mtime_ns
                            )
                            facts["scoring_context"] = {"comfortable_temperature_f": 70}
                    elif topic not in {"hotels", "nearby"}:
                        facts.update(feature_facts(topic, int(month), fields))

                if hotel_request:
                    start = date.fromisoformat(str(fields["check_in"]))
                    nights = int(fields["nights"])
                    guests = int(fields["guests"])
                    budget = float(fields["max_price_per_night"])
                    issue = validate_search("Chicago", start, nights, guests, budget)
                    if issue:
                        answer = issue
                    else:
                        mode = st.session_state.get(
                            "hotel_search_mode", "Cached prices"
                        )
                        limit = st.session_state.get("hotel_search_limit", 50)
                        with st.spinner("Searching hotel prices..."):
                            hotels, warnings = run_hotel_search(
                                start, nights, guests, budget, mode, limit
                            )

                        selected_key = st.session_state.get("nearby_hotel_key")
                        if hotels.empty or selected_key not in set(hotels.hotel_key):
                            selected_key = None

                        facts.update(
                            hotel_facts(
                                hotels, warnings, "nearby" in topics, selected_key
                            )
                        )

                        provenance = facts.get("price_provenance", [])
                        if not isinstance(provenance, list):
                            provenance = []
                        facts["price_provenance"] = provenance + hotel_price_provenance(
                            hotels
                        )
                        answer = checked_answer(answer_question, facts)
                else:
                    answer = checked_answer(answer_question, facts)

    except requests.RequestException:
        st.session_state.response_action = "error"
        answer = (
            "The language service is temporarily unavailable. Your conversation "
            "and collected details are saved; please resend your last message. "
            "You can still use the Hotels and Map tabs with cached data."
        )
    except (ValueError, KeyError) as error:
        st.session_state.response_action = "follow_up"
        answer = f"I could not understand those details ({error}). Please clarify your request."
    except OSError:
        st.session_state.response_action = "error"
        answer = (
            "A local project data file could not be read. Please check the data setup."
        )

    return answer, best_month_request
