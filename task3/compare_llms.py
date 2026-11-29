"""Compare ungrounded and grounded LLM estimates with Task 1 monthly totals."""

import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias

import pandas as pd
import requests
from dotenv import load_dotenv


JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)
ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "task1/data/neighbourhood_month.parquet"
BOUNDARY_PATH = ROOT / "task1/cache/chicago_boundaries.geojson"
OUTPUT_DIR = ROOT / "task3/output"
CACHE_DIR = ROOT / "task3/cache"
STUDY_MONTHS = 36
MAX_OUTPUT_TOKENS = 16384
REQUEST_TIMEOUT_SECONDS = 180
MIN_REQUEST_INTERVAL_SECONDS = 1.0

GROQ_MODEL = "openai/gpt-oss-120b"
SYSTEM_PROMPT = (
    "You are participating in an evaluation of estimates of reported incidents. "
    "Return only the requested JSON object. Treat all incident estimates as LLM "
    "estimates, not established facts. Reported incidents are not visitor risk; "
    "do not label neighbourhoods safe or dangerous or use demographic attributes."
)


def load_averages(input_path: Path, boundary_path: Path) -> pd.DataFrame:
    """Read the small Spark-produced summary, never the raw incident records."""
    # Map Task 1 community-area IDs to official names.
    boundaries = json.loads(boundary_path.read_text("utf-8"))
    community_areas: list[dict[str, int | str]] = []
    for feature in boundaries["features"]:
        properties = feature["properties"]
        community_areas.append(
            {
                "community_area": int(properties["area_numbe"]),
                "neighbourhood": properties["community"],
            }
        )

    names = pd.DataFrame(community_areas)
    if set(names.community_area) != set(range(1, 78)) or len(names) != 77:
        raise ValueError("There are 77 distinct official community areas.")

    # Read only the monthly summary columns needed for the comparison.
    monthly = pd.read_parquet(
        input_path,
        columns=["community_area", "year", "month", "total_incidents"],
    )
    for column in monthly.columns:
        monthly[column] = pd.to_numeric(monthly[column], errors="raise")

    for column in monthly.columns:
        values = monthly[column]
        if values.isna().any() or not (values % 1 == 0).all():
            raise ValueError("Task 1 keys and counts must be non-null integers.")

    # Reject invalid study keys before calculating the baseline.
    valid_areas = monthly.community_area.isin(names.community_area)
    valid_years = monthly.year.between(2022, 2024)
    valid_months = monthly.month.between(1, 12)
    valid_counts = monthly.total_incidents.ge(0)
    valid_rows = valid_areas & valid_years & valid_months & valid_counts

    duplicate_months = monthly.duplicated(["community_area", "year", "month"])

    if not valid_rows.all() or duplicate_months.any():
        raise ValueError("Task 1 contains invalid keys, counts or duplicate months.")

    if set(monthly.year) != {2022, 2023, 2024}:
        raise ValueError("Task 1 must cover all three study years.")

    # Missing months contribute zero to the full 36-month average.
    totals = monthly.groupby("community_area").total_incidents.sum()
    names["actual_monthly_average"] = (
        names.community_area.map(totals).fillna(0) / STUDY_MONTHS
    )

    return names.sort_values("community_area").reset_index(drop=True)


def build_prompt(averages: pd.DataFrame, with_data: bool) -> str:
    # Keep the question and neighbourhood list identical for both conditions.
    prompt = (
        "For every Chicago community area listed below, rate the average monthly "
        "number of reported incidents over January 2022 through December 2024 "
        "from 1 (fewest) to 5 (most), and estimate incidents per month. "
        "Use integer ratings and non-negative numeric monthly estimates. "
        'Return {"neighbourhoods": [{"neighbourhood": "EXACT LISTED NAME", '
        '"rating": 1, "estimated_monthly_incidents": 0}]}. '
        "Return each listed name exactly once and no extra names.\n\n"
        "COMMUNITY AREAS:\n" + "\n".join(averages.neighbourhood)
    )
    # Only the grounded condition receives the actual incident averages.
    if with_data:
        prompt += (
            "\n\nUse these Task 1 monthly averages as the source for your answer. "
            "CSV DATA:\n" + averages.to_csv(index=False)
        )
    else:
        prompt += "\n\nNo incident data is supplied. Give your own estimates."

    return prompt


def validate_answer(content: str) -> pd.DataFrame:
    """Reject malformed values; preserve missing/invented names for evaluation."""
    # Check the response shape before inspecting individual predictions.
    answer = json.loads(content)
    if not isinstance(answer, dict) or set(answer) != {"neighbourhoods"}:
        raise ValueError("Expected a JSON object containing only neighbourhoods.")

    entries = answer["neighbourhoods"]
    if not isinstance(entries, list):
        raise ValueError("neighbourhoods must be an array.")

    # Validate numeric fields without silently correcting model answers.
    expected = {"neighbourhood", "rating", "estimated_monthly_incidents"}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != expected:
            raise ValueError("Each neighbourhood must have the three required fields.")

        name = entry["neighbourhood"]
        rating = entry["rating"]
        estimate = entry["estimated_monthly_incidents"]

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Neighbourhood names must be non-empty strings.")
        if type(rating) is not int or not 1 <= rating <= 5:
            raise ValueError("Ratings must be integers between 1 and 5.")
        if (
            type(estimate) not in (int, float)
            or not math.isfinite(estimate)
            or estimate < 0
        ):
            raise ValueError("Monthly estimates must be finite non-negative numbers.")

    # Allow harmless name formatting but reject duplicate predictions.
    predictions = pd.DataFrame(entries, columns=sorted(expected))
    normalized_names = predictions.neighbourhood.str.strip().str.casefold()
    if normalized_names.duplicated().any():
        raise ValueError("Duplicate neighbourhood names in response.")

    return predictions


def compare_answer(
    averages: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, JSONValue]]:
    # Case and surrounding whitespace are harmless; do not fuzzy-match invented names.
    actual = averages.copy()
    predicted = predictions.copy()
    actual["match_name"] = actual.neighbourhood.str.strip().str.casefold()
    predicted["match_name"] = predicted.neighbourhood.str.strip().str.casefold()

    # Keep every real area, including those the model skipped.
    comparison = actual.merge(
        predicted.drop(columns="neighbourhood"),
        on="match_name",
        how="left",
        validate="one_to_one",
    )

    # Percentage error is undefined when the actual average is zero.
    matched = comparison.dropna(subset=["rating"]).copy()
    positive_actuals = matched.actual_monthly_average > 0
    absolute_errors = (
        matched.estimated_monthly_incidents - matched.actual_monthly_average
    ).abs()
    denominators = matched.actual_monthly_average.where(positive_actuals)
    matched["absolute_percentage_error"] = absolute_errors / denominators * 100

    comparison = comparison.merge(
        matched[["match_name", "absolute_percentage_error"]],
        on="match_name",
        how="left",
    )

    correlation: float | None = None
    ratings_vary = matched.rating.nunique() > 1
    actuals_vary = matched.actual_monthly_average.nunique() > 1
    if len(matched) >= 2 and ratings_vary and actuals_vary:
        # Spearman is Pearson correlation of average ranks, including tied ratings.
        rating_ranks = matched.rating.rank()
        actual_ranks = matched.actual_monthly_average.rank()
        correlation = float(rating_ranks.corr(actual_ranks))

    actual_ranking = actual.sort_values(
        ["actual_monthly_average", "match_name"],
        ascending=[False, True],
    )
    real_top = set(actual_ranking.head(5).match_name)

    # Rank the entire answer, including invented names, so inventions cannot improve it.
    model_ranking = predicted.sort_values(
        ["rating", "estimated_monthly_incidents", "match_name"],
        ascending=[False, False, True],
    )
    model_top = set(model_ranking.head(5).match_name)

    # Summarize estimation error separately from coverage problems.
    percentage_errors = matched.absolute_percentage_error.dropna()
    median_error: float | None = None
    if not percentage_errors.empty:
        median_error = float(percentage_errors.median())

    skipped = ~actual.match_name.isin(predicted.match_name)
    invented = ~predicted.match_name.isin(actual.match_name)
    skipped_names = actual.loc[skipped, "neighbourhood"].tolist()
    invented_names = predicted.loc[invented, "neighbourhood"].tolist()

    metrics: dict[str, JSONValue] = {
        "matched_neighbourhoods": len(matched),
        "spearman_rating_vs_actual": correlation,
        "top_5_overlap": len(real_top & model_top),
        "median_absolute_percentage_error": median_error,
        "zero_actual_excluded_from_percentage_error": int((~positive_actuals).sum()),
        "skipped_neighbourhoods": skipped_names,
        "invented_neighbourhoods": invented_names,
    }

    return comparison.drop(columns="match_name"), metrics


def request_answer(
    provider: str,
    model: str,
    prompt: str,
    cache_dir: Path,
    offline: bool,
) -> dict[str, JSONValue]:
    """Cache raw HTTP responses and prompts, without headers or credentials."""
    # Each condition starts a fresh conversation.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    request_spec = {
        "provider": provider,
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }

    # Cache by the exact model, prompt, and generation settings.
    serialized_request = json.dumps(request_spec, sort_keys=True).encode()
    digest = hashlib.sha256(serialized_request).hexdigest()
    cache_file = cache_dir / f"{provider}_{digest}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("status_code") == 200:
            return cached
        raise ValueError(f"Cached HTTP failure: inspect {cache_file} before retrying.")

    if offline:
        raise FileNotFoundError(f"No cached response for {provider}: {cache_file.name}")

    # Credentials are needed only when a matching cache entry is unavailable.
    key_name = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"
    api_key = os.getenv(key_name)
    if not api_key:
        raise ValueError(f"{key_name} is missing; set it in the project .env file.")

    # Persist the last call time so separate invocations also respect the interval.
    cache_dir.mkdir(parents=True, exist_ok=True)
    throttle_path = cache_dir / f".{provider}_last_call"
    if throttle_path.exists():
        last_call_time = float(throttle_path.read_text())
        elapsed_seconds = time.time() - last_call_time
        delay = MIN_REQUEST_INTERVAL_SECONDS - elapsed_seconds
        if delay > 0:
            time.sleep(delay)

    throttle_path.write_text(str(time.time()))

    if provider == "groq":
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": messages,
                "temperature": 0,
                "max_completion_tokens": MAX_OUTPUT_TOKENS,
                "response_format": {"type": "json_object"},
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    else:
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": api_key},
            json={
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0,
                    "maxOutputTokens": MAX_OUTPUT_TOKENS,
                    "responseMimeType": "application/json",
                },
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

    # Store raw responses for reproducibility without persisting credentials.
    cached = {
        "request": request_spec,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "status_code": response.status_code,
        "response_text": response.text,
    }
    cache_file.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    response.raise_for_status()

    return cached


def response_content(provider: str, response_text: str) -> str:
    # Reject truncated generations before attempting answer validation.
    response = json.loads(response_text)

    if provider == "groq":
        choice = response["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError(
                "Groq did not finish normally; inspect the cached response."
            )
        content = choice["message"]["content"]
    else:
        candidate = response["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            raise ValueError(
                "Gemini did not finish normally; inspect the cached response."
            )
        content = "".join(
            part.get("text", "")
            for part in candidate["content"]["parts"]
            if not part.get("thought", False)
        )

    if not isinstance(content, str) or not content.strip():
        raise ValueError("The provider returned an empty answer.")

    return content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Use cached responses only."
    )
    parser.add_argument(
        "--prepare-only", action="store_true", help="Validate inputs without API calls."
    )
    parser.add_argument(
        "--gemini-model", default=None, help="Flash model available on your free tier."
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    # Prepare local inputs before contacting either provider.
    load_dotenv(ROOT / ".env")
    averages = load_averages(INPUT_PATH, BOUNDARY_PATH)

    if args.prepare_only:
        print(
            f"Validated {len(averages)} community areas and {STUDY_MONTHS}-month averages."
        )
        print(
            "Both prompts prepared; the without-data prompt contains no incident figures."
        )
        build_prompt(averages, False)
        build_prompt(averages, True)
        return

    gemini_model = args.gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if "flash" not in gemini_model.lower():
        print("The assignment requires a Gemini Flash model.")
        return

    runs: list[dict[str, JSONValue]] = []
    comparisons: list[pd.DataFrame] = []

    # Evaluate both models independently, with and without the baseline data.
    for provider, model in [("groq", GROQ_MODEL), ("gemini", gemini_model)]:
        for with_data in (False, True):
            condition = "with_data" if with_data else "without_data"
            print(f"Running {provider} / {condition}...", flush=True)
            run: dict[str, JSONValue] = {
                "provider": provider,
                "model": model,
                "condition": condition,
                "label": "LLM estimates; not established incident figures",
            }

            try:
                prompt = build_prompt(averages, with_data)
                cached = request_answer(
                    provider,
                    model,
                    prompt,
                    CACHE_DIR,
                    args.offline,
                )
                run["cached_response"] = cached
                content = response_content(provider, str(cached["response_text"]))
                run["answer_text"] = content

                predictions = validate_answer(content)
                comparison, metrics = compare_answer(averages, predictions)

                comparison.insert(0, "condition", condition)
                comparison.insert(0, "model", model)
                comparison.insert(0, "provider", provider)
                comparisons.append(comparison)

                run["metrics"] = metrics
                run["status"] = "validated"
            except (
                ValueError,
                KeyError,
                IndexError,
                FileNotFoundError,
                requests.RequestException,
            ) as error:
                run["status"] = "failed"
                run["error"] = str(error)
                print(f"  Failed: {error}", flush=True)

            runs.append(run)

    # Preserve successful and failed conditions in the same experiment report.
    write_outputs(args.output_dir, runs, comparisons)
    print(f"Results saved to {args.output_dir}")


def write_outputs(
    output_dir: Path,
    runs: list[dict[str, JSONValue]],
    comparisons: list[pd.DataFrame],
) -> None:
    """Save experimental answers, comparison rows, and the report methodology."""
    # Keep the original answers alongside the per-neighbourhood comparisons.
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "t3_llm_answers.json").write_text(
        json.dumps(runs, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    csv_path = output_dir / "t3_comparison.csv"
    if comparisons:
        combined_comparisons = pd.concat(comparisons, ignore_index=True)
        combined_comparisons.to_csv(csv_path, index=False)
    elif csv_path.exists():
        csv_path.unlink()  # A failed rerun must not leave old comparisons as current.

    # Record metric definitions so the output is interpretable on its own.
    report = [
        "TASK 3: CHICAGO LLM ESTIMATES VERSUS REPORTED INCIDENTS",
        "Source: task1/data/neighbourhood_month.parquet; January 2022-December 2024.",
        "Names: official Chicago community boundaries, dataset igwz-8jzy.",
        "Actual average = total incidents / 36, including missing zero months.",
        "Spearman uses average ranks for ties; constant/insufficient ranks give null.",
        "Top 5: descending rating, then estimate, then alphabetical name.",
        "Real top 5: descending actual average, then alphabetical name.",
        "Median error = median(abs(estimate - actual) / actual * 100).",
        "Percentage error excludes zero actual averages; no undefined value is set to zero.",
        "Correlation/error use matched names only; coverage is reported separately.",
        "Invented names remain in model top 5. Missing names cannot score overlap.",
        "Malformed answers fail validation without a repair call or invented replacement.",
        "",
    ]
    for run in runs:
        run_summary = {
            key: value
            for key, value in run.items()
            if key not in {"cached_response", "answer_text"}
        }
        report.append(json.dumps(run_summary, indent=2))

    complete = all(run["status"] == "validated" for run in runs)
    if complete:
        conclusion = (
            "\nAll four responses validated. Use the metrics above for the report conclusion. "
            "Even agreement in this experiment does not establish reliable LLM memory; "
            "the final system should use the processed data as its source of figures."
        )
    else:
        conclusion = (
            "\nINCOMPLETE: model comparisons failed. No empirical conclusion is available "
            "until all four genuine provider responses have been evaluated."
        )

    report.append(conclusion)
    (output_dir / "t3_metrics.txt").write_text("\n".join(report) + "\n", "utf-8")


if __name__ == "__main__":
    main()
