"""Evaluate the actual SafeStay Streamlit chat with live Groq or offline fixtures."""

import argparse
import csv
import json
import os
import subprocess
import time
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch

import requests
from dotenv import load_dotenv
from streamlit.testing.v1 import AppTest

from task5 import assistant
from task5.number_check import unsupported_numbers

ROOT = Path(__file__).resolve().parents[1]
REQUESTS_PATH = ROOT / "task7/requests.json"
OUTPUT_DIR = ROOT / "task7/output"
# Two Groq calls can each use a retry, pacing and HTTP timeouts.
APP_TEST_TIMEOUT_SECONDS = 450
FOLLOW_UP_PROMPTS = {
    "city": ("Which city are you visiting",),
    "month": ("Which month should I use",),
    "check_in": ("What is your hotel check-in date",),
    "nights": ("How many nights",),
    "guests": ("How many adults",),
    "max_price_per_night": (
        "What is your nightly budget",
        "What is your maximum nightly budget",
    ),
}
FACT_KEYS = {
    "outlook": ("month_outlook_top_five",),
    "seasonal_outlook": ("seasonal_outlook", "largest_seasonal_increase"),
    "lowest_outlook": ("month_outlook_bottom_five", "lowest_outlook"),
    "hotels": ("affordable_hotels",),
    "hotel_site_prices": ("affordable_hotels",),
    "nearby": ("nearby_hotels", "nearby_alternatives"),
    "best_months": ("best_months",),
    "attractions": ("attractions", "task8_attractions"),
    "neighbourhoods": (
        "neighbourhoods",
        "recommended_neighbourhoods",
        "task8_neighbourhoods",
    ),
}


class ObservedRequest(TypedDict):
    fields: dict[str, object] | None
    facts: dict[str, object] | None
    raw_reply: str | None
    api_calls: int


def matched_fields(expected: dict, actual: dict | None) -> dict[str, bool]:
    if actual is None:
        return dict.fromkeys(expected, False)

    matched = {}
    for name, expected_value in expected.items():
        observed = actual.get(name)
        if name == "preferences":
            if expected_value is None:
                matched[name] = observed in (None, "", [])
            else:
                words = json.dumps(observed, ensure_ascii=False).casefold()
                matched[name] = all(
                    any(choice.casefold() in words for choice in group.split("|"))
                    for group in expected_value
                )
        elif name == "city" and isinstance(expected_value, str):
            matched[name] = (
                isinstance(observed, str)
                and observed.strip().casefold() == expected_value.casefold()
            )
        elif isinstance(expected_value, (int, float)):
            matched[name] = (
                isinstance(observed, (int, float))
                and not isinstance(observed, bool)
                and observed == expected_value
            )
        else:
            matched[name] = observed == expected_value
    return matched


def topic_available(topic: str, facts: dict) -> bool:
    if topic == "hotel_site_prices":
        hotel_rows = facts.get("affordable_hotels", [])
        return any(
            "booking.com" in str(row.get("prices_by_site", "")).casefold()
            and "agoda" in str(row.get("prices_by_site", "")).casefold()
            for row in hotel_rows
        )
    return any(bool(facts.get(key)) for key in FACT_KEYS.get(topic, ()))


def reply_action(reply: str, generated: bool) -> tuple[str, str]:
    if reply.startswith("I could not verify the numbers"):
        return "numbers_rejected", ""
    if reply.startswith("I could not complete that request") or not reply:
        return "error", ""
    lower = reply.casefold()
    if any(
        phrase in lower
        for phrase in (
            "supports chicago only",
            "only supports chicago",
            "outside the scope",
            "only help with trip planning",
            "chicago trips only",
        )
    ):
        return "decline", ""
    for field, prefixes in FOLLOW_UP_PROMPTS.items():
        if reply.startswith(prefixes):
            return "follow_up", field
    if generated:
        return "answer", ""
    if "not available" in lower:
        return "unavailable", ""
    return "other", ""


def evaluate_case(case: dict, mode: str, invalid_number_fixture: bool = False) -> dict:
    """Run a fresh chat, observing the parser, facts, raw reply, and HTTP attempts."""
    seen: ObservedRequest = {
        "fields": None,
        "facts": None,
        "raw_reply": None,
        "api_calls": 0,
    }
    original_extract = assistant.extract_fields
    original_answer = assistant.grounded_answer
    original_send = requests.Session.send

    def observe_extraction(
        question: str, today: str, history: list[dict[str, str]]
    ) -> dict[str, object]:
        fields = original_extract(question, today, history)
        seen["fields"] = fields
        return fields

    def observe_answer(question: str, facts: dict[str, object]) -> str:
        seen["facts"] = facts
        reply = original_answer(question, facts)
        seen["raw_reply"] = reply
        return reply

    def fixture_response(
        messages: list[dict[str, str]],
        json_mode: bool = False,
        *,
        max_tokens: int | None = None,
    ) -> str:
        if json_mode and messages[0]["content"].startswith("Extract request fields"):
            fields = dict(case["expected_fields"])
            if fields["preferences"]:
                fields["preferences"] = [
                    choice.split("|", 1)[0] for choice in fields["preferences"]
                ]
            return json.dumps(fields, ensure_ascii=False)

        if invalid_number_fixture:
            return "The average is 999999999."

        if json_mode:
            from task5.assistant import evidence_tables

            tables = evidence_tables(seen["facts"] or {})
            return json.dumps(
                {
                    "sections": [
                        {"table": name, "fields": list(rows[0])}
                        for name, rows in tables.items()
                    ]
                }
            )

        best = (seen["facts"] or {}).get("best_months")
        if isinstance(best, list) and best:
            month_names = ", ".join(row["month_name"] for row in best)
            return f"The three highest-ranked months are {month_names}."

        return "The app passed its loaded facts to the answer generator."

    def count_http(session, request, **kwargs):
        if mode == "fixture":
            raise requests.RequestException("Offline evaluation blocks outbound HTTP.")
        seen["api_calls"] += 1
        return original_send(session, request, **kwargs)

    error = ""
    reply = ""
    diagnostics: dict[str, object] = {}
    app_action = ""
    app_follow_up_field = ""
    seconds = None
    with (
        patch.object(assistant, "extract_fields", observe_extraction),
        patch.object(assistant, "grounded_answer", observe_answer),
        patch.object(requests.Session, "send", count_http),
    ):
        mock_groq = (
            patch.object(assistant, "groq", fixture_response)
            if mode == "fixture"
            else nullcontext()
        )
        with mock_groq:
            try:
                app = AppTest.from_file(
                    str(ROOT / "app.py"), default_timeout=APP_TEST_TIMEOUT_SECONDS
                ).run()
                if app.exception:
                    error = str(app.exception[0].message)
                else:
                    seen["api_calls"] = 0
                    start = time.perf_counter()
                    try:
                        app.chat_input[0].set_value(case["request"]).run()
                    finally:
                        seconds = round(time.perf_counter() - start, 3)

                    messages = app.session_state["messages"]
                    if messages and messages[-1]["role"] == "assistant":
                        reply = messages[-1]["content"]

                    diagnostics = app.session_state["answer_diagnostics"]
                    app_action = app.session_state["response_action"]
                    app_follow_up_field = app.session_state["follow_up_field"]
                    if app.exception:
                        error = str(app.exception[0].message)
            except (AttributeError, IndexError, KeyError, RuntimeError) as failure:
                error = str(failure)

    facts = seen["facts"] or diagnostics.get("facts") or {}
    if not isinstance(facts, dict):
        raise ValueError("Expected a dictionary of observed facts.")

    observed, asked_for = reply_action(reply, seen["raw_reply"] is not None)
    if app_action:
        observed, asked_for = app_action, app_follow_up_field
    if error:
        observed = "error"
    expected = case["expected_action"]
    facts_ready = (
        topic_available(case["topic"], facts) if expected == "answer" else None
    )
    action_match = observed == expected
    if expected == "follow_up":
        action_match = action_match and asked_for in case["expected_follow_up_fields"]
    if expected == "answer":
        action_match = action_match and facts_ready

    extras = None
    if mode == "live" and seen["raw_reply"] is not None:
        extras = unsupported_numbers(seen["raw_reply"], facts)
    matched = (
        matched_fields(case["expected_fields"], seen["fields"])
        if mode == "live"
        else None
    )

    note = error
    if not note and expected == "answer" and not facts_ready:
        if observed == "follow_up":
            note = f"App asked for {asked_for} before returning the requested data."
        elif observed == "error":
            note = reply
        else:
            note = f"No {case['topic']} facts reached the answer generator."
    elif not note and expected == observed == "follow_up" and not action_match:
        relevant = ", ".join(case["expected_follow_up_fields"])
        note = f"App asked for {asked_for}. The request needed a follow-up about {relevant}."
    elif not note and not action_match:
        note = f"Expected {expected}, observed {observed}."
    return {
        "case_id": case["id"],
        "source": case["source"],
        "mode": mode,
        "request": case["request"],
        "topic": case["topic"],
        "expected_fields_json": json.dumps(case["expected_fields"], ensure_ascii=False),
        "observed_fields_json": (
            json.dumps(seen["fields"], ensure_ascii=False) if mode == "live" else ""
        ),
        "field_matches_json": json.dumps(matched) if matched is not None else "",
        "fields_exact_match": all(matched.values()) if matched is not None else None,
        "expected_action": expected,
        "expected_follow_up_fields": ", ".join(case["expected_follow_up_fields"]),
        "observed_action": observed,
        "observed_follow_up_field": asked_for,
        "action_match": action_match,
        "topic_facts_ready": facts_ready,
        "number_check_passed": not extras if extras is not None else None,
        "unsupported_numbers": ", ".join(extras) if extras else "",
        "raw_reply": seen["raw_reply"] or "",
        "supplied_facts_json": json.dumps(facts, ensure_ascii=False, allow_nan=False),
        "fallback_used": diagnostics.get("fallback_used", False),
        "response_seconds": seconds,
        "api_calls": seen["api_calls"],
        "reply": reply.replace(str(ROOT) + os.sep, ""),
        "note": note.replace(str(ROOT) + os.sep, ""),
    }


def report(rows: list[dict], mode: str) -> str:
    def rate(key, sample=rows):
        measured = [row[key] for row in sample if row[key] is not None]
        return f"{sum(measured)} / {len(measured)}" if measured else "Not measured"

    seconds = [
        row["response_seconds"] for row in rows if row["response_seconds"] is not None
    ]
    matched_fields_by_name: Counter[str] = Counter()
    for row in rows:
        if row["field_matches_json"]:
            matched_fields_by_name.update(
                name
                for name, match in json.loads(row["field_matches_json"]).items()
                if match
            )

    lines = [
        "# Task 7 evaluation results",
        "",
        "The runner entered each request in a fresh session of the Streamlit app. "
        "Timing includes the local Streamlit rerun. API calls count outbound request attempts; "
        "a disk-cache hit makes no call.",
        "",
    ]
    if mode == "fixture":
        lines.extend(
            [
                "**Offline fixture run.** The expected parser fields and response stubs were injected "
                "in place of Groq. This run measures application routing and data availability. "
                "It does not measure LLM extraction accuracy, grounding accuracy, or live latency.",
                "",
            ]
        )
    lines.extend(
        [
            "| Measure | Result |",
            "|---|---:|",
            f"| Requests | {len(rows)} |",
            f"| Exact extraction match | {rate('fields_exact_match')} |",
            f"| Number check passed for generated LLM replies | {rate('number_check_passed')} |",
            f"| Source-data fallbacks used | {sum(bool(row['fallback_used']) for row in rows)} |",
            f"| Expected follow-up | {rate('action_match', [r for r in rows if r['expected_action'] == 'follow_up'])} |",
            f"| Expected refusal | {rate('action_match', [r for r in rows if r['expected_action'] == 'decline'])} |",
            f"| Expected answer route with relevant facts | {rate('action_match', [r for r in rows if r['expected_action'] == 'answer'])} |",
            f"| Mean local response time | {f'{sum(seconds) / len(seconds):.3f} s' if seconds else 'Not measured'} |",
            f"| API calls | {sum(row['api_calls'] for row in rows)} across {len(rows)} requests |",
            "",
        ]
    )
    if mode == "live":
        lines.extend(
            [
                "Field-level match counts: "
                + ", ".join(
                    f"`{field}` {matched_fields_by_name[field]}/{len(rows)}"
                    for field in assistant.FIELDS
                )
                + ".",
                "",
            ]
        )
    failed_answers = [
        row
        for row in rows
        if row["expected_action"] == "answer" and not row["action_match"]
    ]
    unnecessary_follow_ups = [
        row["case_id"]
        for row in failed_answers
        if row["observed_action"] == "follow_up"
    ]
    missing_boundary = [
        row["case_id"]
        for row in failed_answers
        if "chicago_boundaries.geojson" in row["note"]
    ]
    if unnecessary_follow_ups or missing_boundary:
        lines.extend(["## Failure analysis", ""])
        if unnecessary_follow_ups:
            lines.append(
                "The app requested more details for complete requests in "
                + ", ".join(unnecessary_follow_ups)
                + ". Check that required fields are selected for the requested feature "
                "before requesting hotel dates or guest counts."
            )
        if missing_boundary:
            lines.append(
                "Hotel requests "
                + ", ".join(missing_boundary)
                + " stopped when the checkout could not find the Chicago boundaries. "
                "Restore the same boundary and price caches as the demo environment and rerun."
            )
        lines.append("")
    lines.extend(["## Failed or incomplete cases", ""])
    for row in rows:
        if (
            row["note"]
            or row["fields_exact_match"] is False
            or row["number_check_passed"] is False
        ):
            reasons = [
                row["note"],
                (
                    "Extracted fields differ from the reference."
                    if row["fields_exact_match"] is False
                    else ""
                ),
                (
                    "Reply contained unsupported numbers."
                    if row["number_check_passed"] is False
                    else ""
                ),
            ]
            lines.append(
                f"- **{row['case_id']}** {' '.join(reason for reason in reasons if reason)}"
            )
    if lines[-1] == "":
        lines.append("None in this run.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("live", "fixture"), default="live")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    if args.mode == "live" and not os.getenv("GROQ_API_KEY"):
        parser.error(
            "Set GROQ_API_KEY in the local .env file for a real Task 7 evaluation."
        )
    cases = json.loads(REQUESTS_PATH.read_text(encoding="utf-8"))
    if len(cases) < 20 or len({case["id"] for case in cases}) != len(cases):
        parser.error("Expected at least 20 uniquely identified evaluation requests.")

    rows = []
    for case in cases:
        row = evaluate_case(case, args.mode)
        rows.append(row)
        print(
            f"{row['case_id']}: {row['observed_action']} ({row['api_calls']} API calls)",
            flush=True,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.mode == "live" else "_offline"
    csv_path = args.output_dir / f"t7{suffix}_evaluation.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report_path = args.output_dir / f"t7{suffix}_results.md"
    report_path.write_text(report(rows, args.mode), encoding="utf-8")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    working_changes = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    metadata = {
        "started_from_commit": revision,
        "working_tree_dirty": bool(working_changes),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "model": assistant.MODEL,
        "minimum_request_interval_seconds": assistant.MIN_REQUEST_INTERVAL_SECONDS,
        "max_429_retries": 1,
        "max_retry_wait_seconds": assistant.MAX_RETRY_WAIT_SECONDS,
        "cache_policy": "Reuse existing disk responses; API counts exclude cache hits.",
    }
    metadata_path = args.output_dir / f"t7{suffix}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(csv_path, report_path, metadata_path)


if __name__ == "__main__":
    main()
