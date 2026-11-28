"""
Task 2: Monthly Neighbourhood Outlook
Group 19 - Chicago

Reads task1/data/neighbourhood_month.parquet and creates January and July
outlooks across 2022-2024. Missing neighbourhood/month combinations are
filled with zero before calculating 36-month seasonal averages.
"""

import csv
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

import requests
from dotenv import load_dotenv
from pyspark.sql import SparkSession, functions as F


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "task1" / "data" / "neighbourhood_month.parquet"
OUTPUT_DIR = ROOT / "task2" / "output"
YEARS = [2022, 2023, 2024]
MONTHS = {
    1: "january",
    7: "july",
}

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"


def decimal_value(value):
    """Convert a numeric value to Decimal for safe comparison."""
    try:
        return Decimal(str(value).replace(",", "").replace("%", "").strip())
    except (InvalidOperation, ValueError):
        return None


def allowed_numbers(rows):
    """Numbers explicitly present in the 15 submitted rows."""
    values = set()
    numeric_columns = [
        "rank",
        "community_area",
        "avg_incidents",
        "city_share_pct",
        "seasonal_ratio",
        "avg_persons",
        "avg_property",
    ]
    for row in rows:
        for column in numeric_columns:
            number = decimal_value(row[column])
            if number is not None:
                values.add(number.normalize())
    return values


def validate_summary(summary, rows):
    """
    Pass only if every numeric token in the LLM response appears as a value
    in the submitted 15 rows. This is intentionally strict.
    """
    permitted = allowed_numbers(rows)
    tokens = re.findall(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?%?", summary)

    unexpected = []
    for token in tokens:
        number = decimal_value(token)
        if number is not None and number.normalize() not in permitted:
            unexpected.append(token)

    return len(unexpected) == 0, unexpected


def make_llm_summary(rows, month_name, api_key):
    """Send exactly the 15 selected rows to Groq and validate its response."""
    columns = [
        "list_type",
        "rank",
        "community_area",
        "avg_incidents",
        "city_share_pct",
        "seasonal_ratio",
        "avg_persons",
        "avg_property",
    ]

    csv_lines = [",".join(columns)]
    for row in rows:
        csv_lines.append(",".join(str(row[column]) for column in columns))
    submitted_csv = "\n".join(csv_lines)

    base_prompt = (
        f"You are writing a short, traveler-friendly overview of reported "
        f"incidents in Chicago for {month_name}. The CSV below contains "
        f"three separate ranked lists: highest average incident counts, "
        f"largest seasonal ratios, and lowest average incident counts. "
        f"Rows may refer to the same community area because the lists "
        f"are separate.\\n\\n"
        f"Use only the figures and facts explicitly present in the CSV. "
        f"Do not calculate, estimate, round, add, or infer any new numbers. "
        f"When using a figure, reproduce its numeric value exactly (trailing "
        f"zeroes may be omitted). Do not introduce dates, years, rankings, "
        f"counts, percentages, or other numeric claims that are not present "
        f"in the rows. Describe these as reported incidents, not as measures "
        f"of danger or safety. Keep the explanation to a few short paragraphs. "
        f"Explain that the seasonal ratio compares this month's average with "
        f"the neighbourhood's average monthly count over the full study "
        f"period. Do not claim that a neighbourhood is safe or dangerous. "
        f"Do not use numeric claims unless the exact value appears in the CSV.\\n\\n"
        f"CSV DATA:\\n{submitted_csv}"
    )

    for attempt in range(2):
        prompt = base_prompt
        if attempt == 1:
            prompt += (
                "\n\nYour previous response contained numeric values that "
                "were not in the CSV. Rewrite it using only numeric values "
                "that appear verbatim in the CSV. If needed, avoid numbers "
                "entirely."
            )

        response = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a careful data-grounded city travel "
                            "writer. Never invent statistics."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 1200,
            },
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()
        choice = result["choices"][0]
        message = choice.get("message", {})
        content = message.get("content")
        summary = content.strip() if isinstance(content, str) else ""

        # An empty response has no numbers to reject, but it is not a usable
        # summary. Do not let an empty string pass numeric validation.
        if not summary:
            finish_reason = choice.get("finish_reason", "unknown")
            print(
                f"Groq returned an empty summary on attempt {attempt + 1}. "
                f"finish_reason={finish_reason}; "
                f"message_fields={list(message.keys())}"
            )
            unexpected = ["<empty summary>"]
            continue

        passed, unexpected = validate_summary(summary, rows)
        if passed:
            return summary, True, []

        print(
            f"Groq summary validation failed on attempt {attempt + 1}. "
            f"Unexpected numbers: {unexpected}"
        )

    return None, False, unexpected


def write_month_outputs(month_number, month_name, rows, summary, passed):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / f"t2_outlook_{month_name}.csv"
    md_path = OUTPUT_DIR / f"t2_summary_{month_name}.md"

    fieldnames = [
        "list_type",
        "rank",
        "community_area",
        "avg_incidents",
        "city_share_pct",
        "seasonal_ratio",
        "avg_persons",
        "avg_property",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with md_path.open("w", encoding="utf-8") as file:
        file.write(f"# Chicago Monthly Neighbourhood Outlook: {month_name.title()}\n\n")
        file.write(
            "Period: 2022-2024. Average incident counts are calculated across "
            "the three occurrences of the selected month. City share is the "
            "neighbourhood's average divided by the sum of neighbourhood "
            "averages for that month. Seasonal ratio compares the selected "
            "month's average with the neighbourhood's average monthly count "
            "across all 36 months, including zero-incident months.\n\n"
        )
        file.write(
            "The three ranked lists are stored as 15 rows in the companion "
            f"CSV: `{csv_path.name}`. A neighbourhood may appear in more than "
            "one list.\n\n"
        )

        if passed and summary:
            file.write("## Grounded traveller-friendly summary\n\n")
            file.write(summary)
            file.write("\n")
        else:
            file.write("## Grounded summary withheld\n\n")
            file.write(
                "The LLM response did not pass numeric validation, or the "
                "Groq request was unavailable. The ranked data is available "
                "in the companion CSV; no unverified explanation is shown.\n"
            )

    print(f"Created: {csv_path}")
    print(f"Created: {md_path}")


def main():
    # Ensure Spark worker processes use this project virtual environment on Windows.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Task 1 Parquet not found: {INPUT_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("Group19Task2MonthlyOutlook")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        source = spark.read.parquet(str(INPUT_PATH))

        # Ensure the analysis covers all 77 official community areas and
        # every month in the three-year study period, including zero months.
        areas = spark.range(1, 78).select(
            F.col("id").cast("string").alias("community_area")
        )
        calendar = spark.createDataFrame(
            [(year, month) for year in YEARS for month in range(1, 13)],
            ["year", "month"],
        )
        complete_grid = areas.crossJoin(calendar)

        monthly = (
            source.groupBy("community_area", "year", "month")
            .agg(
                F.sum("total_incidents").alias("total_incidents"),
                F.sum("persons_incidents").alias("persons_incidents"),
                F.sum("property_incidents").alias("property_incidents"),
            )
        )

        complete = (
            complete_grid.join(
                monthly,
                ["community_area", "year", "month"],
                "left",
            )
            .fillna(
                0,
                subset=[
                    "total_incidents",
                    "persons_incidents",
                    "property_incidents",
                ],
            )
        )

        # Per-neighbourhood average for each calendar month across 2022-2024.
        month_averages = (
            complete.groupBy("community_area", "month")
            .agg(
                F.avg("total_incidents").alias("avg_incidents"),
                F.avg("persons_incidents").alias("avg_persons"),
                F.avg("property_incidents").alias("avg_property"),
            )
        )

        # Average monthly incident count over all 36 months.
        all_month_averages = (
            complete.groupBy("community_area")
            .agg(F.avg("total_incidents").alias("avg_all_months"))
        )

        for month_number, month_name in MONTHS.items():
            selected = (
                month_averages.filter(F.col("month") == month_number)
                .join(all_month_averages, "community_area")
            )

            city_total = selected.agg(
                F.sum("avg_incidents").alias("city_total")
            ).first()["city_total"]

            if not city_total or city_total == 0:
                raise ValueError(f"City total is zero for {month_name}")

            metrics = (
                selected
                .withColumn(
                    "city_share_pct",
                    F.col("avg_incidents") / F.lit(city_total) * 100.0,
                )
                .withColumn(
                    "seasonal_ratio",
                    F.when(
                        F.col("avg_all_months") > 0,
                        F.col("avg_incidents") / F.col("avg_all_months"),
                    ).otherwise(F.lit(0.0)),
                )
                .select(
                    "community_area",
                    "avg_incidents",
                    "city_share_pct",
                    "seasonal_ratio",
                    "avg_persons",
                    "avg_property",
                )
            )

            # Each list is independently ranked. Concatenating them produces
            # exactly 15 rows, retaining overlaps between the lists.
            top_count = (
                metrics.orderBy(
                    F.desc("avg_incidents"),
                    F.asc("community_area"),
                ).limit(5).collect()
            )
            top_seasonal = (
                metrics.orderBy(
                    F.desc("seasonal_ratio"),
                    F.desc("avg_incidents"),
                    F.asc("community_area"),
                ).limit(5).collect()
            )
            bottom_count = (
                metrics.orderBy(
                    F.asc("avg_incidents"),
                    F.asc("community_area"),
                ).limit(5).collect()
            )

            rows = []
            for list_type, ranked in [
                ("top_5_incidents", top_count),
                ("top_5_seasonal_increase", top_seasonal),
                ("bottom_5_incidents", bottom_count),
            ]:
                for rank, record in enumerate(ranked, start=1):
                    rows.append(
                        {
                            "list_type": list_type,
                            "rank": rank,
                            "community_area": int(record["community_area"]),
                            "avg_incidents": round(float(record["avg_incidents"]), 2),
                            "city_share_pct": round(float(record["city_share_pct"]), 2),
                            "seasonal_ratio": round(float(record["seasonal_ratio"]), 3),
                            "avg_persons": round(float(record["avg_persons"]), 2),
                            "avg_property": round(float(record["avg_property"]), 2),
                        }
                    )

            if len(rows) != 15:
                raise RuntimeError(
                    f"Expected 15 ranked rows for {month_name}, got {len(rows)}"
                )

            print(f"\n{month_name.title()} outlook: 15 ranked rows")
            for row in rows:
                print(row)

            summary = None
            passed = False
            if api_key:
                try:
                    summary, passed, _ = make_llm_summary(
                        rows, month_name, api_key
                    )
                except requests.RequestException as error:
                    print(f"Groq request failed for {month_name}: {error}")
                except (KeyError, ValueError) as error:
                    print(f"Could not process Groq response: {error}")
            else:
                print(
                    "GROQ_API_KEY is not set in .env. "
                    "Writing the ranked CSV and withholding the LLM summary."
                )

            if passed:
                print(f"Groq summary passed numeric validation for {month_name}.")
            else:
                print(
                    f"No verified LLM summary will be shown for {month_name}."
                )

            write_month_outputs(
                month_number, month_name, rows, summary, passed
            )

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
