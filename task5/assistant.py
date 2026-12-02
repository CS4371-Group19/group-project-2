"""Small Groq helpers for the Task 5 chat page."""

import hashlib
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
    prompt = (
        f"Current date: {today}\nConversation so far: {json.dumps(history[-8:])}\n"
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
        "of these explicit criteria are stated. Do not infer unstated preferences."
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


def grounded_answer(question: str, facts: dict[str, object]) -> str:
    return groq(
        [
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied results and user preferences. "
                    "Report incidents as reported incidents, never as safety. "
                    "Do not invent facts or numbers. Copy numeric values exactly as "
                    "supplied: do not round, calculate, or convert units. Use bullets, "
                    "not numbered lists. User request values are constraints, not "
                    "observed measurements. Never transfer a value between rows. "
                    "When results are empty, say no matching data is available; "
                    "do not fill gaps from memory. Preserve price retrieval dates "
                    "and cache warnings. Do not claim to make reservations."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\nResults: {json.dumps(facts)}",
            },
        ]
    )
