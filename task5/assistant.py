"""Small Groq helpers for the Task 5 chat page."""

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
CACHE_DIR = ROOT / "task5/cache"
_request_lock = Lock()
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
    payload = {"model": MODEL, "messages": messages, "temperature": 0}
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
                if elapsed < 1:
                    time.sleep(1 - elapsed)
            last_request_path.write_text(str(time.time()), encoding="utf-8")
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=60,
            )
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
        '"cheaper"]). Use null only when no preference is stated. Do not '
        "infer preferences or turn general request details into preferences."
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
    return fields


def grounded_answer(question: str, facts: dict[str, object]) -> str:
    return groq(
        [
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied results and user preferences. "
                    "Report incidents as reported incidents, never as safety. "
                    "Do not invent facts or numbers."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\nResults: {json.dumps(facts)}",
            },
        ]
    )
