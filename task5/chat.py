"""Route chat requests while preserving conversation and evaluation state."""

from datetime import date

import requests
import streamlit as st

from task4.hotel_search import validate_search
from task5 import assistant
from task5.project_data import feature_facts, hotel_facts, run_hotel_search
from task5.responses import best_month_answer, checked_answer
from task5.routing import request_topic


def respond_to_question(question: str) -> tuple[str, bool]:
    """Process the latest user message after it has been added to the transcript."""
    topic = request_topic(question)
    answer_question = question

    if topic is None:
        topic = st.session_state.get("pending_topic") or "unsupported"
        original_question = st.session_state.get("pending_question", "")
        answer_question = f"{original_question}\nAdditional details: {question}"

    best_month_request = topic == "best_months"
    st.session_state.answer_diagnostics = {}
    st.session_state.response_action = "other"
    st.session_state.follow_up_field = ""
    st.session_state.pending_topic = None

    try:
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in st.session_state.messages[:-1]
        ]
        fields = assistant.extract_fields(question, date.today().isoformat(), history)
        st.session_state.request_fields.update(
            {key: value for key, value in fields.items() if value is not None}
        )
        fields = st.session_state.request_fields

        # Only hotel searches need the booking details required by Task 4.
        city = fields.get("city")
        if city is None:
            st.session_state.response_action = "decline"
            answer = "This assistant can help with Chicago trips only."
        elif str(city).casefold() != "chicago":
            st.session_state.response_action = "decline"
            answer = "This project supports Chicago only."
        elif topic == "unsupported":
            st.session_state.response_action = "decline"
            answer = "I can only help with trip planning: Chicago hotels, reported incidents, attractions and best months."
        elif best_month_request:
            answer = best_month_answer(answer_question)
        else:
            month = fields.get("month")
            hotel_request = topic in {"hotels", "nearby"}
            hotel_fields = ("check_in", "nights", "guests", "max_price_per_night")
            if month is None and fields.get("check_in"):
                month = date.fromisoformat(str(fields["check_in"])).month

            missing: list[str] = []
            if hotel_request:
                missing.extend(key for key in hotel_fields if fields.get(key) is None)
            elif month is None:
                missing.append("month")
            if topic == "neighbourhoods" and fields.get("max_price_per_night") is None:
                missing.append("max_price_per_night")

            if missing:
                st.session_state.response_action = "follow_up"
                st.session_state.follow_up_field = missing[0]
                st.session_state.pending_topic = topic
                st.session_state.pending_question = answer_question
                prompts = {
                    "month": "Which month should I use for the neighbourhood or attraction results?",
                    "check_in": "What is your hotel check-in date?",
                    "nights": "How many nights will you stay?",
                    "guests": "How many adults will share one room?",
                    "max_price_per_night": "What is your maximum nightly budget in USD?",
                }
                answer = prompts[missing[0]]
            else:
                fields["month"] = month
                facts = feature_facts(topic, int(month), fields)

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
                                hotels, warnings, topic == "nearby", selected_key
                            )
                        )

                        answer = checked_answer(answer_question, facts)
                else:
                    answer = checked_answer(answer_question, facts)

    except (ValueError, KeyError, OSError, requests.RequestException) as error:
        st.session_state.response_action = "error"
        answer = f"I could not complete that request: {error}"

    return answer, best_month_request
