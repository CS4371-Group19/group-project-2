"""Task 8: Places to Visit and Best Neighbourhoods (Group 19 - Chicago)."""

import argparse
import json
import math
import os
import re
import statistics
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

try:
    from task4.geography import find_community_area, haversine_km, load_boundaries
except ImportError:
    from task4.geography import find_community_area, haversine_km, load_boundaries


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OSM_CACHE = ROOT / "task8" / "cache" / "overpass_attractions.json"
DEFAULT_BOUNDARIES = ROOT / "task1" / "cache" / "chicago_boundaries.geojson"
DEFAULT_MONTHLY_PARQUET = ROOT / "task1" / "data" / "neighbourhood_month.parquet"
DEFAULT_HOTELS_CSV = ROOT / "task4" / "output" / "t4_hotels.csv"
DEFAULT_OUTPUT_DIR = ROOT / "task8" / "output"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"
YEARS = [2022, 2023, 2024]

MONTH_NAME_TO_NUM = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def resolve_path(path: Path | str, fallback: Path) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    if fallback.exists():
        return fallback
    return candidate


def parse_attractions(osm_path: Path, areas) -> pd.DataFrame:
    """Extract named OSM places with coordinates, wiki flag, and community area."""
    raw = json.loads(osm_path.read_text(encoding="utf-8"))
    seen_ids: set[tuple[str, int]] = set()
    rows: list[dict] = []

    for el in raw.get("elements", []):
        osm_type = el.get("type", "")
        osm_id = el.get("id")
        if (osm_type, osm_id) in seen_ids:
            continue

        tags = el.get("tags") or {}
        name = (tags.get("name") or "").strip()
        if not name:
            continue

        if "lat" in el and "lon" in el:
            lat, lon = el["lat"], el["lon"]
        elif isinstance(el.get("center"), dict):
            lat, lon = el["center"].get("lat"), el["center"].get("lon")
        else:
            continue

        if type(lat) not in (int, float) or type(lon) not in (int, float):
            continue
        lat, lon = float(lat), float(lon)
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue

        area = find_community_area(lat, lon, areas)
        if area is None:
            continue

        seen_ids.add((osm_type, osm_id))
        has_wiki = bool((tags.get("wikipedia") or "").strip() or (tags.get("wikidata") or "").strip())
        category = tags.get("tourism") or tags.get("leisure") or "attraction"

        rows.append(
            {
                "osm_type": osm_type,
                "osm_id": osm_id,
                "name": name,
                "category": category,
                "latitude": lat,
                "longitude": lon,
                "community_area": int(area.number),
                "neighbourhood": area.name,
                "has_wikipedia_or_wikidata": int(has_wiki),
            }
        )

    df = pd.DataFrame(rows)
    if len(df) < 30:
        raise ValueError(f"Expected at least 30 attractions in Chicago, found {len(df)}.")
    return df


def compute_monthly_area_incidents(monthly_parquet: Path, month: int) -> pd.DataFrame:
    """Compute 2022-2024 average reported incidents per community area for a month."""
    monthly = pd.read_parquet(
        monthly_parquet,
        columns=["community_area", "year", "month", "total_incidents"],
    )
    monthly["area_num"] = pd.to_numeric(monthly["community_area"], errors="coerce")
    filtered = monthly[
        monthly["year"].isin(YEARS)
        & (monthly["month"] == month)
        & monthly["area_num"].between(1, 77)
    ]
    sums = filtered.groupby("area_num")["total_incidents"].sum()

    records = []
    for area_num in range(1, 78):
        avg_inc = float(sums.get(area_num, 0.0)) / len(YEARS)
        records.append(
            {
                "community_area": area_num,
                "month_avg_incidents": round(avg_inc, 2),
            }
        )
    return pd.DataFrame(records)


def attach_hotel_context(attractions_df: pd.DataFrame, hotels_df: pd.DataFrame) -> pd.DataFrame:
    """Add 1 km hotel count, cheapest nearby hotel, and nightly price per attraction."""
    priced_hotels = hotels_df.copy()
    priced_hotels["nightly_price_num"] = pd.to_numeric(
        priced_hotels.get("nightly_price"), errors="coerce"
    )

    counts_1km: list[int] = []
    cheapest_names: list[str] = []
    cheapest_prices: list[float | None] = []

    for att in attractions_df.itertuples():
        within_1km = []
        for h in priced_hotels.itertuples():
            if pd.isna(h.latitude) or pd.isna(h.longitude):
                continue
            dist = haversine_km(att.latitude, att.longitude, float(h.latitude), float(h.longitude))
            if dist <= 1.0:
                price_val = None if pd.isna(h.nightly_price_num) else float(h.nightly_price_num)
                within_1km.append((price_val if price_val is not None else float("inf"), str(h.hotel), price_val))

        counts_1km.append(len(within_1km))
        priced_within = [item for item in within_1km if item[2] is not None]
        if priced_within:
            priced_within.sort(key=lambda x: (x[0], x[1]))
            cheapest_names.append(priced_within[0][1])
            cheapest_prices.append(round(priced_within[0][2], 2))
        else:
            cheapest_names.append("")
            cheapest_prices.append(None)

    out = attractions_df.copy()
    out["hotels_within_1km"] = counts_1km
    out["cheapest_1km_hotel"] = cheapest_names
    out["cheapest_1km_price"] = cheapest_prices
    return out


def score_attractions(df: pd.DataFrame) -> pd.DataFrame:
    """Rank attractions using wiki presence, 1 km hotel access, and relative incident volume."""
    max_inc = max(float(df["month_avg_incidents"].max()), 1.0)
    max_hotels = max(float(df["hotels_within_1km"].max()), 1.0)

    scores: list[float] = []
    for row in df.itertuples():
        wiki_pts = 40.0 * float(row.has_wikipedia_or_wikidata)
        hotel_pts = 35.0 * (float(row.hotels_within_1km) / max_hotels)
        incident_moderation = 25.0 * (1.0 - min(float(row.month_avg_incidents) / max_inc, 1.0))
        scores.append(round(wiki_pts + hotel_pts + incident_moderation, 2))

    ranked = df.copy()
    ranked["attraction_score"] = scores
    return ranked.sort_values(
        ["attraction_score", "has_wikipedia_or_wikidata", "hotels_within_1km", "name"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def build_neighbourhood_ranking(
    attractions_df: pd.DataFrame,
    incidents_df: pd.DataFrame,
    hotels_df: pd.DataFrame,
    areas,
    budget: float,
) -> pd.DataFrame:
    """Compute per-neighbourhood attraction, incident, and budget-hotel metrics and rank."""
    att_counts = attractions_df.groupby("community_area").size().to_dict()

    h_df = hotels_df.copy()
    h_df["area_num"] = pd.to_numeric(h_df.get("community_area"), errors="coerce")
    h_df["price_num"] = pd.to_numeric(h_df.get("nightly_price"), errors="coerce")

    inc_map = dict(zip(incidents_df["community_area"], incidents_df["month_avg_incidents"]))
    max_att = max(max(att_counts.values(), default=1), 1)
    max_inc = max(max(inc_map.values(), default=1.0), 1.0)

    rows: list[dict] = []
    for area in areas:
        num_att = int(att_counts.get(area.number, 0))
        avg_inc = float(inc_map.get(area.number, 0.0))
        area_hotels = h_df[h_df["area_num"] == area.number]
        valid_prices = [float(p) for p in area_hotels["price_num"].dropna() if math.isfinite(float(p))]
        budget_hotels = sum(1 for p in valid_prices if p <= budget)
        median_price = round(float(statistics.median(valid_prices)), 2) if valid_prices else None

        score = (
            45.0 * (num_att / max_att)
            + 30.0 * (1.0 - min(avg_inc / max_inc, 1.0))
            + 25.0 * (1.0 if budget_hotels > 0 else 0.0)
        )

        rows.append(
            {
                "community_area": area.number,
                "neighbourhood": area.name,
                "attractions_count": num_att,
                "month_avg_incidents": round(avg_inc, 2),
                "budget_hotels_count": budget_hotels,
                "median_nightly_price": median_price,
                "neighbourhood_score": round(score, 2),
            }
        )

    nb_df = pd.DataFrame(rows)
    return nb_df.sort_values(
        ["neighbourhood_score", "attractions_count", "budget_hotels_count", "community_area"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def to_decimal(val) -> Decimal | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    try:
        return Decimal(str(val).replace(",", "").replace("%", "").strip())
    except (InvalidOperation, ValueError):
        return None


def validate_numbers_in_summary(
    summary: str,
    allowed_df: pd.DataFrame,
    extra_allowed: set[Decimal] | None = None,
) -> tuple[bool, list[str]]:
    """Ensure every numeric token in the LLM summary is grounded in the table or allowed context."""
    allowed: set[Decimal] = set(extra_allowed or set())
    for col_name in allowed_df.select_dtypes(include=["number"]).columns:
        for val in allowed_df[col_name].dropna():
            dec = to_decimal(val)
            if dec is not None:
                allowed.add(dec.normalize())

    tokens = re.findall(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?%?", summary)
    unexpected: list[str] = []
    for tok in tokens:
        dec = to_decimal(tok)
        if dec is not None and dec.normalize() not in allowed:
            unexpected.append(tok)

    return len(unexpected) == 0, unexpected


def generate_grounded_summary(
    month_name: str,
    top10_df: pd.DataFrame,
    top5_df: pd.DataFrame,
    api_key: str | None,
    budget: float | None = None,
) -> tuple[str | None, bool]:
    """Ask Groq (temperature=0) for a responsible, number-grounded summary."""
    if not api_key:
        return None, False

    combined_for_check = pd.concat([top10_df, top5_df], ignore_index=True)
    payload_text = (
        f"TOP 10 ATTRACTIONS ({month_name.upper()}):\n"
        + top10_df.to_csv(index=False)
        + f"\nTOP 5 NEIGHBOURHOODS ({month_name.upper()}):\n"
        + top5_df.to_csv(index=False)
    )

    extra_allowed: set[Decimal] = {Decimal("1"), Decimal("5"), Decimal("10")}
    if budget is not None:
        dec_budget = to_decimal(budget)
        if dec_budget is not None:
            extra_allowed.add(dec_budget.normalize())

    system_msg = (
        "You are a careful travel assistant for Chicago. Use ONLY numbers that appear "
        "in the provided CSV tables (or 1, 5, 10, and the nightly budget). Do NOT cite "
        "years, area numbers not in the tables, or any other numbers. Never invent, "
        "round, or compute new numbers. Describe areas in terms of reported incidents, "
        "never as safe or dangerous."
    )
    user_msg = (
        f"Write a brief, traveler-friendly prose summary (no tables, under 220 words) for "
        f"{month_name.title()} highlighting top places to visit and top neighbourhoods to "
        "explore or stay in. Cite ONLY numbers that appear verbatim in the CSV rows below.\n\n"
        f"{payload_text}"
    )

    for attempt in range(2):
        prompt = user_msg
        if attempt == 1:
            prompt += (
                "\n\nYour previous reply included numbers not allowed by the CSV rows. "
                "Write a brief summary using ONLY exact numbers from the CSV rows above."
            )

        resp = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0,
                "max_tokens": 2500,
            },
            timeout=60,
        )
        resp.raise_for_status()
        content = (
            resp.json()
            .get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        summary = content.strip() if isinstance(content, str) else ""
        if not summary:
            print(f"[WARN] [{month_name}] attempt {attempt + 1} returned empty summary.")
            continue

        ok, unexpected = validate_numbers_in_summary(
            summary,
            combined_for_check,
            extra_allowed=extra_allowed,
        )
        if ok:
            return summary, True

        print(
            f"[WARN] [{month_name}] attempt {attempt + 1} unexpected numbers: {unexpected} | "
            f"summary={summary!r}"
        )

    return None, False


def build_task8_outputs(
    month: int | str,
    budget: float,
    osm_path: Path = DEFAULT_OSM_CACHE,
    boundaries_path: Path = DEFAULT_BOUNDARIES,
    monthly_parquet: Path = DEFAULT_MONTHLY_PARQUET,
    hotels_csv: Path = DEFAULT_HOTELS_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    groq_api_key: str | None = None,
) -> dict[str, pd.DataFrame | str | bool]:
    """Run Task 8 for one month and write CSV and Markdown outputs."""
    if isinstance(month, str):
        month_key = month.strip().lower()
        if month_key not in MONTH_NAME_TO_NUM:
            raise ValueError(f"Unsupported month name: {month}")
        month_num = MONTH_NAME_TO_NUM[month_key]
        month_name = month_key
    else:
        if month not in range(1, 13):
            raise ValueError(f"Month number must be 1..12, got {month}")
        month_num = month
        month_name = {v: k for k, v in MONTH_NAME_TO_NUM.items()}[month]

    osm_file = resolve_path(osm_path, ROOT / "overpass_attractions.json")
    bnd_file = resolve_path(boundaries_path, ROOT / "chicago_boundaries.geojson")
    m_parquet = resolve_path(monthly_parquet, ROOT / "neighbourhood_month.parquet")
    h_csv = resolve_path(hotels_csv, ROOT / "t4_hotels.csv")

    areas = load_boundaries(bnd_file)
    hotels_df = pd.read_csv(h_csv)
    incidents_df = compute_monthly_area_incidents(m_parquet, month_num)

    attractions_df = parse_attractions(osm_file, areas)
    attractions_df = attractions_df.merge(incidents_df, on="community_area", how="left")
    attractions_df["month_avg_incidents"] = attractions_df["month_avg_incidents"].fillna(0.0)
    attractions_df = attach_hotel_context(attractions_df, hotels_df)
    ranked_attractions = score_attractions(attractions_df)

    ranked_neighbourhoods = build_neighbourhood_ranking(
        ranked_attractions, incidents_df, hotels_df, areas, budget
    )

    top10_attractions = ranked_attractions.head(10).copy()
    top5_neighbourhoods = ranked_neighbourhoods.head(5).copy()

    summary, passed = generate_grounded_summary(
        month_name,
        top10_attractions,
        top5_neighbourhoods,
        groq_api_key,
        budget=budget,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    att_csv_path = output_dir / f"t8_attractions_{month_name}.csv"
    nb_csv_path = output_dir / f"t8_neighbourhoods_{month_name}.csv"
    md_path = output_dir / f"t8_summary_{month_name}.md"

    ranked_attractions.to_csv(att_csv_path, index=False)
    ranked_neighbourhoods.to_csv(nb_csv_path, index=False)

    with md_path.open("w", encoding="utf-8") as f:
        f.write(f"# Chicago Places to Visit & Best Neighbourhoods: {month_name.title()}\n\n")
        f.write(
            "Sources: OpenStreetMap contributors (ODbL) via Overpass API; "
            "Chicago police incident reports (2022-2024); Xotelo hotel prices.\n\n"
        )
        f.write(
            "Scoring rules: Attraction score weights Wikipedia/Wikidata presence (40 pts), "
            "nearby Task 4 hotels within 1 km (up to 35 pts), and lower monthly neighbourhood "
            "reported incident volume (up to 25 pts). Neighbourhood score weights attraction "
            "count (up to 45 pts), lower monthly reported incidents (up to 30 pts), and "
            f"availability of hotels within USD {budget:.2f}/night (25 pts).\n\n"
        )
        if passed and summary:
            f.write("## Grounded Summary\n\n")
            f.write(summary + "\n")
        else:
            f.write("## Summary Withheld\n\n")
            f.write(
                "No verified LLM summary was generated or it did not pass the numeric check; "
                f"see `{att_csv_path.name}` and `{nb_csv_path.name}`.\n"
            )

    return {
        "month_name": month_name,
        "attractions": ranked_attractions,
        "top10_attractions": top10_attractions,
        "neighbourhoods": ranked_neighbourhoods,
        "top5_neighbourhoods": top5_neighbourhoods,
        "summary": summary,
        "summary_passed": passed,
    }


def main() -> None:
    load_dotenv(ROOT / ".env")
    groq_key = os.getenv("GROQ_API_KEY")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=["july", "january"])
    parser.add_argument("--budget", type=float, default=200.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    for m in args.months:
        result = build_task8_outputs(
            month=m,
            budget=args.budget,
            output_dir=args.output_dir,
            groq_api_key=groq_key,
        )
        print(
            f"[{result['month_name']}] Top 10 attractions & Top 5 neighbourhoods written "
            f"(LLM summary verified={result['summary_passed']})."
        )


if __name__ == "__main__":
    main()