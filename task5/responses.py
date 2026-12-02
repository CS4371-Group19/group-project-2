"""Check generated answers and render source-data fallbacks for the chat."""

import json

import requests
import streamlit as st

from task5 import assistant
from task5.number_check import unsupported_numbers
from task5.project_data import BEST_MONTH_PATH, load_best_months


def checked_answer(question: str, facts: dict[str, object]) -> str:
    prepared = assistant.display_facts(facts)
    assert isinstance(prepared, dict)

    result_keys = {
        "best_months",
        "month_outlook_top_five",
        "month_outlook_bottom_five",
        "seasonal_outlook",
        "task8_attractions",
        "task8_neighbourhoods",
        "affordable_hotels",
    }
    if not any(prepared.get(key) for key in result_keys):
        st.session_state.response_action = "unavailable"
        st.session_state.answer_diagnostics = {
            "facts": prepared,
            "fallback_used": False,
        }
        return (
            "No matching project data is available for this request. "
            "For hotels, matching cached prices must exist for your check-in, "
            "stay length and guests, with an offer within your budget. "
            "For a new stay, select Live prices on the Hotels tab and search again."
        )

    generation_error = ""
    reply = ""
    try:
        with st.spinner("Preparing your answer..."):
            reply = assistant.grounded_answer(question, prepared)
    except requests.HTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        if status == 429:
            generation_error = "Groq rate limit (HTTP 429)."
        elif status == 413:
            generation_error = "Groq rejected the summary size (HTTP 413)."
        else:
            generation_error = f"Groq request failed (HTTP {status})."
    except requests.RequestException as error:
        generation_error = f"Groq network error: {type(error).__name__}."
    except json.JSONDecodeError:
        generation_error = "Groq returned invalid JSON for the evidence selection."
    except (ValueError, KeyError, IndexError, TypeError) as error:
        generation_error = f"Evidence selection validation failed: {error}."

    rejected = unsupported_numbers(reply, prepared)
    st.session_state.answer_diagnostics = {
        "raw_reply": reply,
        "facts": prepared,
        "unsupported_numbers": rejected,
        "fallback_used": bool(rejected) or bool(generation_error),
        "generation_error": generation_error,
        "fallback_reason": generation_error
        or (f"Unsupported numbers: {', '.join(rejected)}" if rejected else ""),
    }
    st.session_state.response_action = "answer"

    if not rejected and not generation_error:
        notes = []
        for key in ("hotel_warnings", "recommendation_context", "price_context"):
            value = prepared.get(key)
            if isinstance(value, list):
                notes.extend(str(item) for item in value)
            elif value:
                notes.append(str(value))
        return "\n\n".join([reply, *notes])

    # Render the exact supplied records, keeping row attribution and provenance.
    sections = [
        "The generated summary could not be verified. Here are the source results:"
    ]
    if generation_error:
        sections = [f"{generation_error} Here are the source results:"]

    def cell(item: object) -> str:
        if isinstance(item, (dict, list)):
            text = json.dumps(item, ensure_ascii=False)
        elif item is None:
            text = "Unavailable"
        else:
            text = str(item)

        return text.replace("|", "\\|").replace("\n", " ")

    for name, value in prepared.items():
        if name == "request_context":
            continue

        heading = name.replace("_", " ").capitalize()
        sections.extend(["", f"**{heading}**", ""])

        if isinstance(value, list) and value and isinstance(value[0], dict):
            columns = list(value[0])
            sections.append("| " + " | ".join(columns) + " |")
            sections.append("| " + " | ".join("---" for _ in columns) + " |")

            for row in value:
                cells = [cell(row.get(column)) for column in columns]
                sections.append("| " + " | ".join(cells) + " |")
        elif value:
            sections.append(json.dumps(value, ensure_ascii=False))
        else:
            sections.append("No matching data available.")

    return "\n".join(sections)


def best_month_answer(question: str) -> str:
    if not BEST_MONTH_PATH.is_file():
        st.session_state.response_action = "unavailable"
        return "The best-month rankings are not available yet."

    months = load_best_months(BEST_MONTH_PATH, BEST_MONTH_PATH.stat().st_mtime_ns)
    return checked_answer(
        question,
        {
            "best_months": months,
            "scoring_context": {"comfortable_temperature_f": 70},
        },
    )
