"""Small Groq helpers for the Task 5 chat page."""

import csv
import hashlib
import io
import json
import math
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Lock

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
MIN_REQUEST_INTERVAL_SECONDS = 15
MAX_RETRY_WAIT_SECONDS = 70
MAX_ASSISTANT_HISTORY_CHARACTERS = 500
SUMMARY_MAX_TOKENS = 1200
SUMMARY_MAX_INPUT_CHARACTERS = 24000
CACHE_DIR = ROOT / "task5/cache"
_request_lock = Lock()
FIELDS: dict[str, object] = {
    "city": None,
    "check_in": None,
    "nights": None,
    "guests": None,
    "max_price_per_night": None,
    "month": None,
    "preferences": None,
}


def groq(
    messages: list[dict[str, str]],
    json_mode: bool = False,
    *,
    max_tokens: int | None = None,
) -> str:
    payload = {"model": MODEL, "messages": messages, "temperature": 0}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    cache_path = CACHE_DIR / f"groq_{digest}.json"
    with _request_lock:
        if cache_path.is_file():
            reply = json.loads(cache_path.read_text(encoding="utf-8"))["response"]
        else:
            load_dotenv(ROOT / ".env")
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("Set GROQ_API_KEY in .env to use the chat.")

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            last_request_path = CACHE_DIR / ".last_groq_request"
            if last_request_path.is_file():
                elapsed = time.time() - float(
                    last_request_path.read_text(encoding="utf-8")
                )
                if elapsed < MIN_REQUEST_INTERVAL_SECONDS:
                    time.sleep(MIN_REQUEST_INTERVAL_SECONDS - elapsed)

            for attempt in range(2):
                last_request_path.write_text(str(time.time()), encoding="utf-8")
                response = requests.post(
                    GROQ_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                    timeout=60,
                )
                if response.status_code != 429 or attempt == 1:
                    break

                retry_after_header = response.headers.get(
                    "Retry-After", str(MIN_REQUEST_INTERVAL_SECONDS)
                )
                try:
                    retry_after = float(retry_after_header)
                except ValueError:
                    retry_after = MIN_REQUEST_INTERVAL_SECONDS

                if (
                    not math.isfinite(retry_after)
                    or retry_after > MAX_RETRY_WAIT_SECONDS
                ):
                    break

                time.sleep(max(MIN_REQUEST_INTERVAL_SECONDS, retry_after))

            response.raise_for_status()
            reply = response.json()
            cache_path.write_text(
                json.dumps(
                    {
                        "retrieved_at": datetime.now(timezone.utc).isoformat(),
                        "response": reply,
                    }
                ),
                encoding="utf-8",
            )
    return reply["choices"][0]["message"]["content"]


def extract_fields(
    message: str, today: str, history: list[dict[str, str]]
) -> dict[str, object]:
    # Source tables in prior answers do not help extract the user's trip details.
    recent_history: list[dict[str, str]] = []
    for previous_message in history[-8:]:
        content = previous_message["content"]
        if previous_message["role"] == "assistant":
            content = content[:MAX_ASSISTANT_HISTORY_CHARACTERS]
        recent_history.append({"role": previous_message["role"], "content": content})

    prompt = (
        f"Current date: {today}\nConversation so far: {json.dumps(recent_history)}\n"
        f"Latest user request: {message}\n"
        f"Extract these fields into JSON: {json.dumps(FIELDS)}. "
        "Dates use YYYY-MM-DD. Use month number 1-12. Guests means adults "
        "sharing one room. For preferences, copy short, explicit preference "
        "phrases from the conversation as a JSON array of strings, preserving "
        'names and wording (for example, ["Millennium Park", "nearby", '
        '"cheaper"]). Preferences include explicit ranking criteria (most/fewest '
        "reported incidents, seasonal rise, comfortable), requested booking sites, "
        "result counts, attraction categories, qualitative wishes such as nice, "
        "and unsupported requested content such as birthday poem. Preserve these "
        "phrases even when they describe the requested operation. Do not duplicate "
        "dates, city, nights, guests or budget in preferences. Generic requests for "
        "best months or best places alone are not preferences. Use null when none "
        "of these explicit criteria are stated. Do not infer unstated preferences. "
        "Extract an explicitly named city even for unsupported topics. Preserve "
        "explicit requests for attractions as a preference. When the user changes "
        "the check-in date, update month to that date's month rather than retaining "
        "the previous trip month."
    )
    text = groq(
        [
            {"role": "system", "content": "Extract request fields. Return JSON only."},
            {"role": "user", "content": prompt},
        ],
        json_mode=True,
    )
    fields = json.loads(text)
    if not isinstance(fields, dict) or set(fields) != set(FIELDS):
        raise ValueError("The model returned invalid request fields.")
    validate_fields(fields)
    return fields


def validate_fields(fields: dict[str, object]) -> None:
    """Reject malformed model values before routing or numeric coercion."""
    for name in ("city", "check_in"):
        value = fields[name]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Invalid {name}: expected a non-empty string.")
    if fields["check_in"] is not None:
        date.fromisoformat(str(fields["check_in"]))
    for name, maximum in (("month", 12), ("nights", 30), ("guests", 32)):
        value = fields[name]
        if value is not None and (type(value) is not int or not 1 <= value <= maximum):
            raise ValueError(
                f"Invalid {name}: expected an integer from 1 to {maximum}."
            )
    budget = fields["max_price_per_night"]
    if budget is not None and (
        not isinstance(budget, (int, float))
        or isinstance(budget, bool)
        or not math.isfinite(budget)
        or budget <= 0
    ):
        raise ValueError("Invalid nightly budget: expected a positive finite number.")
    preferences = fields["preferences"]
    if preferences is not None and (
        not isinstance(preferences, list)
        or any(not isinstance(item, str) or not item.strip() for item in preferences)
    ):
        raise ValueError("Invalid preferences: expected an array of non-empty strings.")


def display_facts(value: object) -> object:
    """Use the same finite, rounded values for generation, checking and display."""
    if isinstance(value, dict):
        return {key: display_facts(item) for key, item in value.items()}
    if isinstance(value, list):
        return [display_facts(item) for item in value]
    if isinstance(value, float):
        return round(value, 2) if math.isfinite(value) else None
    return value


def facts_text(facts: dict[str, object]) -> str:
    """Send tables as CSV to avoid repeating column names for every row."""
    sections: list[str] = []
    for name, value in facts.items():
        sections.append(f"{name}:")
        if (
            isinstance(value, list)
            and value
            and all(isinstance(row, dict) for row in value)
        ):
            columns = list(dict.fromkeys(key for row in value for key in row))
            table = io.StringIO()
            writer = csv.DictWriter(table, fieldnames=columns)
            writer.writeheader()
            writer.writerows(value)
            sections.append(table.getvalue())
        else:
            sections.append(json.dumps(value, ensure_ascii=False))

    return "\n".join(sections)


IDENTITY_FIELDS = ("hotel", "name", "neighbourhood", "month_name")
RESULT_TABLES = {
    "best_months",
    "month_outlook_top_five",
    "month_outlook_bottom_five",
    "seasonal_outlook",
    "task8_attractions",
    "task8_neighbourhoods",
    "affordable_hotels",
    "cheapest_within_budget",
    "cheapest_outside_top_five",
    "nearby_hotels",
}
FIELD_LABELS = {
    "average_incidents": "Average reported incidents",
    "month_avg_incidents": "Average reported incidents",
    "persons": "Average reported incidents against persons",
    "property": "Average reported incidents against property",
    "nightly_price": "Nightly price (USD)",
    "stay_total": "Stay total (USD)",
    "median_nightly_price": "Median nightly price across priced hotels (USD)",
    "cheapest_1km_price": "Cheapest nearby nightly price (USD)",
    "avg_temperature_f": "Average temperature (°F)",
    "distance_from_70_f": "Distance from comfortable 70°F",
    "avg_reported_incidents": "Average reported incidents",
    "month": "Month number",
    "score": "Score",
    "rank": "Rank",
}


def evidence_tables(facts: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    tables: dict[str, list[dict[str, object]]] = {}
    for name, value in facts.items():
        if name in RESULT_TABLES and isinstance(value, list) and value:
            if not all(isinstance(row, dict) for row in value):
                raise ValueError("Expected source records for the answer.")
            # Volatile ages are displayed separately; they must not invalidate
            # an otherwise identical cached LLM request on every interaction.
            tables[name] = [
                {key: item for key, item in row.items() if key != "price_age_hours"}
                for row in value
            ]
    return tables


def render_evidence(
    selection: object, tables: dict[str, list[dict[str, object]]]
) -> str:
    """Reject invalid references and render values from their original rows."""
    if not isinstance(selection, dict) or set(selection) != {"sections"}:
        raise ValueError("The summary did not return evidence sections.")
    sections = selection["sections"]
    if not isinstance(sections, list) or not sections:
        raise ValueError("The summary did not select any evidence.")

    rendered: list[str] = []
    covered: set[str] = set()
    for section in sections:
        if not isinstance(section, dict) or set(section) != {"table", "fields"}:
            raise ValueError("Invalid evidence section.")
        table = section["table"]
        fields = section["fields"]
        if not isinstance(table, str) or table not in tables or table in covered:
            raise ValueError("Unknown or repeated source table.")
        if (
            not isinstance(fields, list)
            or not fields
            or any(not isinstance(field, str) for field in fields)
            or len(set(fields)) != len(fields)
        ):
            raise ValueError("Invalid source fields.")
        rows = tables[table]
        if any(any(field not in row for field in fields) for row in rows):
            raise ValueError("The summary referenced an unknown source field.")

        covered.add(table)
        rendered.extend([f"**{table.replace('_', ' ').capitalize()}**", ""])
        for row in rows:
            identity = next((key for key in IDENTITY_FIELDS if row.get(key)), None)
            values: list[str] = []
            for field in fields:
                if field == identity:
                    continue
                value = row[field]
                if value is None:
                    text = "Unavailable"
                elif isinstance(value, (dict, list)):
                    text = json.dumps(value, ensure_ascii=False)
                else:
                    text = str(value)
                label = FIELD_LABELS.get(field, field.replace("_", " ").capitalize())
                values.append(f"{label}: {text}")
            if not values:
                raise ValueError("Select measurements as well as the row's name.")
            name = str(row[identity]) if identity else "Source result"
            rendered.append(f"- **{name}** — " + "; ".join(values))
        rendered.append("")

    if covered != set(tables):
        raise ValueError("The summary omitted a requested result table.")
    return "\n".join(rendered).strip()


def grounded_answer(question: str, facts: dict[str, object]) -> str:
    """Let the model organize the answer; copy measurements from source rows."""
    tables = evidence_tables(facts)
    # Only result tables are selectable. Request details, scoring notes and
    # price-provenance context must never be mistaken for source tables.
    if not tables:
        raise ValueError("No source result tables are available for the summary.")
    source_text = facts_text(tables)
    # Avoid sending an oversized request only to receive a provider rejection.
    if len(source_text) > SUMMARY_MAX_INPUT_CHARACTERS:
        raise ValueError("The source results are too large for a short summary.")
    reply = groq(
        [
            {
                "role": "system",
                "content": (
                    "Compose a traveler-friendly answer from the supplied source tables. "
                    'Return JSON only: {"sections": [{"table": "table_name", '
                    '"fields": ["column_name"]}]}. For best_months, select exactly '
                    '["month_name", "avg_temperature_f", "avg_reported_incidents", '
                    '"score"]. For other tables, choose useful existing fields, '
                    "including measurements. Select the order of sections and columns. "
                    "Include every supplied table exactly once. Do not return prose or "
                    "invent values. The application will render every row in each section "
                    "with its original name and exact selected values. Prefer prices and "
                    "booking sites for hotel questions, incident averages and category "
                    "splits for outlooks, and scores and context for rankings. Reported "
                    "incidents do not measure visitor safety."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\nResults:\n{source_text}",
            },
        ],
        json_mode=True,
        max_tokens=SUMMARY_MAX_TOKENS,
    )
    return render_evidence(json.loads(reply), tables)
