"""Small Groq helpers for the Task 5 chat page."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
FIELDS = {
    "city": None,
    "check_in": None,
    "nights": None,
    "guests": None,
    "max_price_per_night": None,
    "month": None,
    "preferences": None,
}


def groq(messages: list[dict[str, str]], json_mode: bool = False) -> str:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Set GROQ_API_KEY in .env to use the chat.")

    payload = {"model": MODEL, "messages": messages, "temperature": 0}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    response = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def extract_fields(
    message: str, today: str, history: list[dict[str, str]]
) -> dict[str, object]:
    prompt = (
        f"Current date: {today}\nConversation so far: {json.dumps(history[-8:])}\n"
        f"Latest user request: {message}\n"
        f"Extract these fields into JSON: {json.dumps(FIELDS)}. "
        "Dates use YYYY-MM-DD. Use month number 1-12. Missing or unclear "
        "values must be null. Guests means adults in one room. Do not guess."
    )
    text = groq(
        [
            {"role": "system", "content": "Extract request fields. Return JSON only."},
            {"role": "user", "content": prompt},
        ],
        json_mode=True,
    )
    fields = json.loads(text)
    if set(fields) != set(FIELDS):
        raise ValueError("The model returned invalid request fields.")
    return fields


def grounded_answer(question: str, facts: dict[str, object]) -> str:
    return groq(
        [
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied results. Report incident counts as "
                    "reported incidents, never as safety. Do not invent numbers."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\nResults: {json.dumps(facts)}",
            },
        ]
    )
