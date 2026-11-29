"""Search Chicago hotel prices and nearby alternatives using Xotelo."""

import argparse
import calendar
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

if __package__:
    from .api import HotelAPI, JSONValue
    from .geography import find_community_area, haversine_km, load_boundaries
else:
    from api import HotelAPI, JSONValue
    from geography import find_community_area, haversine_km, load_boundaries


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "task4/cache"
OUTPUT_DIR = ROOT / "task4/output"
BOUNDARY_PATH = ROOT / "task1/cache/chicago_boundaries.geojson"
MONTHLY_PATH = ROOT / "task1/data/neighbourhood_month.parquet"
LOCATION_KEY = "g35805"
PAGE_SIZE = 100
NEARBY_RADIUS_KM = 2.0
HotelRow = dict[str, str | int | float | None]


def validate_search(
    city: str,
    check_in: date,
    nights: int,
    guests: int,
    budget: float,
) -> str | None:
    if city.strip().casefold() != "chicago":
        return "This project only supports Chicago."

    # Use calendar months rather than a fixed number of days for the booking window.
    today = datetime.now(ZoneInfo("America/Chicago")).date()
    last_month_index = today.year * 12 + today.month - 1 + 11
    last_year, last_month = divmod(last_month_index, 12)
    last_month += 1
    last_day = min(today.day, calendar.monthrange(last_year, last_month)[1])
    last_check_in = date(last_year, last_month, last_day)

    # Return a user-facing message for unsupported search inputs.
    if not today < check_in <= last_check_in:
        return "Choose a future check-in within the next 11 months."

    if nights < 1 or nights > 30:
        return "Choose between 1 and 30 nights for this search."

    if not 1 <= guests <= 32:
        return "Choose between 1 and 32 adult guests."

    if not math.isfinite(budget) or budget <= 0:
        return "The nightly budget must be a positive finite amount in USD."

    return None


def collect_hotels(api: HotelAPI, limit: int) -> tuple[list[HotelRow], list[str]]:
    # Use official boundaries to exclude listings outside Chicago.
    areas = load_boundaries(BOUNDARY_PATH)
    hotels: list[HotelRow] = []
    seen_keys: set[str] = set()
    warnings: list[str] = []
    offset = 0

    # Page until enough valid hotels are collected or the provider runs out.
    while len(hotels) < limit:
        parameters = {
            "location_key": LOCATION_KEY,
            "limit": PAGE_SIZE,
            "offset": offset,
        }
        payload, provenance = api.fetch("list", parameters)
        if provenance.get("error"):
            warnings.append(provenance["error"])
        if payload is None:
            break

        listings = payload.get("list", [])
        if not listings:
            break

        for listing in listings:
            hotel_key = listing.get("key")
            name = listing.get("name")
            coordinates = listing.get("geo") or {}
            latitude = coordinates.get("latitude")
            longitude = coordinates.get("longitude")

            # Ignore duplicates and listings that cannot be placed on the map.
            if not hotel_key or not name or hotel_key in seen_keys:
                continue
            if listing.get("accommodation_type") != "Hotel":
                continue
            if not valid_coordinates(latitude, longitude):
                continue

            # Assign the hotel using our own ray-casting implementation.
            area = find_community_area(float(latitude), float(longitude), areas)
            if area is None:
                continue

            seen_keys.add(hotel_key)
            hotels.append(
                {
                    "hotel_key": hotel_key,
                    "hotel": name,
                    "latitude": float(latitude),
                    "longitude": float(longitude),
                    "community_area": area.number,
                    "neighbourhood": area.name,
                    "listing_source": provenance["source"],
                    "listing_retrieved_at": provenance["retrieved_at"],
                }
            )
            if len(hotels) == limit:
                break

        offset += len(listings)
        if offset >= payload.get("total_count", offset):
            break

    if len(hotels) < limit:
        warnings.append(
            f"Only {len(hotels)} of {limit} requested Chicago hotels were retrieved."
        )

    return hotels, warnings


def valid_coordinates(latitude: JSONValue, longitude: JSONValue) -> bool:
    if type(latitude) not in (int, float) or type(longitude) not in (int, float):
        return False
    return -90 <= latitude <= 90 and -180 <= longitude <= 180


def task2_top_areas(month: int) -> set[int]:
    """Apply Task 2's three-year average and string-ID tie break to any month."""
    # Read the small Task 1 summary and select the requested calendar month.
    monthly = pd.read_parquet(
        MONTHLY_PATH,
        columns=["community_area", "year", "month", "total_incidents"],
    )
    in_period = monthly.year.between(2022, 2024)
    selected = monthly.loc[in_period & (monthly.month == month)]
    totals = selected.groupby("community_area").total_incidents.sum()

    # Include zero-incident areas and retain Task 2's string-ID tie break.
    outlook = pd.DataFrame({"community_area": [str(area) for area in range(1, 78)]})
    outlook["average"] = outlook.community_area.map(totals).fillna(0) / 3
    ranked = outlook.sort_values(["average", "community_area"], ascending=[False, True])
    return set(ranked.head(5).community_area.astype(int))


def parse_rates(payload: dict[str, JSONValue]) -> list[dict[str, JSONValue]]:
    # Keep every usable booking-site quote; preserve tax values without guessing.
    rates: list[dict[str, JSONValue]] = []
    for offer in payload.get("rates", []):
        amount = offer.get("rate")
        if type(amount) not in (int, float):
            continue
        if not math.isfinite(amount) or amount <= 0:
            continue

        rates.append(
            {
                "site": offer.get("name") or offer.get("code") or "Unnamed site",
                "code": offer.get("code", ""),
                "nightly_rate": amount,
                "tax": offer.get("tax"),
            }
        )

    return sorted(rates, key=lambda offer: (offer["nightly_rate"], offer["site"]))


def price_hotels(
    api: HotelAPI,
    hotels: list[HotelRow],
    check_in: date,
    nights: int,
    guests: int,
    budget: float,
) -> list[HotelRow]:
    check_out = check_in + timedelta(days=nights)
    excluded_areas = task2_top_areas(check_in.month)
    priced_hotels: list[HotelRow] = []

    for index, hotel in enumerate(hotels, start=1):
        # Request the same stay, currency, and adult occupancy for every hotel.
        parameters = {
            "hotel_key": str(hotel["hotel_key"]),
            "chk_in": check_in.isoformat(),
            "chk_out": check_out.isoformat(),
            "adults": guests,
            "rooms": 1,
            "currency": "USD",
        }
        payload, provenance = api.fetch("rates", parameters)
        offers: list[dict[str, JSONValue]] = []
        error = provenance.get("error", "")

        # Only compare prices returned for the requested dates and currency.
        if payload is not None:
            matching_dates = (
                payload.get("chk_in") == check_in.isoformat()
                and payload.get("chk_out") == check_out.isoformat()
            )
            if matching_dates and payload.get("currency") == "USD":
                offers = parse_rates(payload)
            else:
                error = "Provider response dates or currency do not match the search."

        # Derive the cheapest site and stay total from the returned nightly rates.
        cheapest_rate = float(offers[0]["nightly_rate"]) if offers else None
        cheapest_site = str(offers[0]["site"]) if offers else ""
        total = round(cheapest_rate * nights, 2) if cheapest_rate is not None else None
        within_budget = cheapest_rate is not None and cheapest_rate <= budget

        # Keep prices and provenance together for CSV output and the later web app.
        row = dict(hotel)
        row.update(
            {
                "check_in": check_in.isoformat(),
                "check_out": check_out.isoformat(),
                "nights": nights,
                "guests": guests,
                "rooms": 1,
                "currency": "USD",
                "prices_by_site": json.dumps(offers),
                "cheapest_site": cheapest_site,
                "nightly_price": cheapest_rate,
                "stay_total": total,
                "within_budget": int(within_budget),
                "in_task2_top_five": int(hotel["community_area"] in excluded_areas),
                "price_source": provenance["source"],
                "price_retrieved_at": provenance.get("retrieved_at", ""),
                "provider_timestamp": provenance.get("provider_timestamp", ""),
                "price_status": "available" if offers else "unavailable",
                "warning": error,
            }
        )
        priced_hotels.append(row)
        print(
            f"[{index}/{len(hotels)}] {hotel['hotel']}: {row['price_status']} ({row['price_source']})",
            flush=True,
        )

    return priced_hotels


def nearby_hotels(hotels: pd.DataFrame, hotel_key: str) -> pd.DataFrame:
    # Find the chosen hotel and exclude it from its own alternatives.
    selected = hotels.loc[hotels.hotel_key == hotel_key]
    if selected.empty:
        return pd.DataFrame()

    origin = selected.iloc[0]
    alternatives = hotels.loc[hotels.hotel_key != hotel_key].copy()
    # Filter on full-precision distance before sorting by price.
    distances: list[float] = []
    for hotel in alternatives.itertuples():
        distance = haversine_km(
            origin.latitude,
            origin.longitude,
            hotel.latitude,
            hotel.longitude,
        )
        distances.append(distance)

    alternatives["distance_km"] = distances
    alternatives = alternatives.loc[alternatives.distance_km <= NEARBY_RADIUS_KM].copy()
    alternatives.insert(0, "chosen_hotel_key", hotel_key)
    alternatives.insert(1, "chosen_hotel", origin.hotel)

    return alternatives.sort_values(
        ["nightly_price", "distance_km", "hotel_key"],
        na_position="last",
    )


def write_outputs(
    hotels: pd.DataFrame,
    output_dir: Path,
    selected_keys: list[str],
    budget: float,
    warnings: list[str],
) -> None:
    # Export both the complete search and alternatives for each chosen hotel.
    output_dir.mkdir(parents=True, exist_ok=True)
    hotels.to_csv(output_dir / "t4_hotels.csv", index=False)

    nearby_tables = [nearby_hotels(hotels, key) for key in selected_keys]
    nearby = pd.concat(nearby_tables, ignore_index=True)
    nearby.to_csv(output_dir / "t4_nearby.csv", index=False)

    # The input table is already ordered from cheapest to most expensive.
    affordable = hotels.loc[hotels.within_budget == 1]
    outside_top_five = affordable.loc[affordable.in_task2_top_five == 0]
    summary = [
        "TASK 4: CHICAGO HOTEL SEARCH",
        f"Search: {hotels.iloc[0].check_in} to {hotels.iloc[0].check_out}; "
        f"{hotels.iloc[0].guests} adults, one room; nightly budget USD {budget:.2f}.",
        f"Hotels searched: {len(hotels)}; hotels with prices: {hotels.nightly_price.notna().sum()}.",
        "Prices: Xotelo rates endpoint; USD per room per night as returned by the provider.",
        "Stay totals = nightly rate times nights; taxes/fees are not assumed included.",
        "Per-site tax values are preserved as supplied; null means not supplied.",
        "Cheapest means cheapest among the retrieved hotels with returned prices.",
        "Area context: Task 2 methodology using Task 1 reported incidents, 2022-2024.",
        "Reported incident counts are not a measure of visitor safety.",
        "Nearby results cover every other retrieved hotel within 2 km; unpriced hotels sort last.",
        "",
    ]

    # Report both requested recommendations, including an explicit no-match case.
    for label, choices in [
        ("Cheapest within budget", affordable),
        ("Cheapest outside Task 2 top five within budget", outside_top_five),
    ]:
        if choices.empty:
            summary.append(f"{label}: no matching priced hotel in this search.")
            continue

        best = choices.iloc[0]
        summary.append(
            f"{label}: {best.hotel} ({best.hotel_key}), {best.neighbourhood}; "
            f"USD {best.nightly_price:.2f}/night via {best.cheapest_site}; "
            f"stay total USD {best.stay_total:.2f}; {best.price_source}, "
            f"retrieved {best.price_retrieved_at}; cache age {best.price_age_hours:.2f} hours."
        )

    for key, table in zip(selected_keys, nearby_tables, strict=True):
        summary.append(f"Nearby alternatives for {key}: {len(table)}.")

    for warning in warnings:
        summary.append(f"Warning: {warning}")

    # Surface API failures even when cached prices allowed the search to finish.
    failures = hotels.loc[hotels.warning != "", ["hotel_key", "warning"]]
    for failure in failures.itertuples():
        summary.append(f"Warning for {failure.hotel_key}: {failure.warning}")

    text = "\n".join(summary) + "\n"
    (output_dir / "t4_summary.txt").write_text(text, encoding="utf-8")
    print(text)


def search_hotels(
    check_in: date,
    nights: int,
    guests: int,
    budget: float,
    limit: int = 50,
    offline: bool = False,
    refresh: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    # Collect hotels first, then price the same set for this stay.
    api = HotelAPI(CACHE_DIR, offline=offline, refresh=refresh)
    hotels, warnings = collect_hotels(api, limit)
    if not hotels:
        return pd.DataFrame(), warnings

    rows = price_hotels(api, hotels, check_in, nights, guests, budget)
    table = pd.DataFrame(rows)
    # Recalculate cache age on every search without changing retrieval timestamps.
    retrieved = pd.to_datetime(table.price_retrieved_at, utc=True, errors="coerce")
    now = pd.Timestamp(datetime.now(timezone.utc))
    table["price_age_hours"] = (now - retrieved).dt.total_seconds() / 3600

    ranked = table.sort_values(["nightly_price", "hotel_key"], na_position="last")
    return ranked.reset_index(drop=True), warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="Chicago")
    parser.add_argument("--check-in", type=date.fromisoformat, required=True)
    parser.add_argument("--nights", type=int, required=True)
    parser.add_argument(
        "--guests", type=int, required=True, help="Adult guests sharing one room."
    )
    parser.add_argument(
        "--budget", type=float, required=True, help="USD per room per night."
    )
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--nearby", nargs="+", help="Hotel keys; defaults to two cheapest hotels."
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    # Check inputs before making API calls.
    problem = validate_search(
        args.city, args.check_in, args.nights, args.guests, args.budget
    )
    if problem:
        print(problem)
        return
    if args.limit < 2:
        print("Choose at least two hotels to produce nearby examples.")
        return
    if not BOUNDARY_PATH.exists():
        print(
            "First run python task1/download_boundaries.py to cache official boundaries."
        )
        return

    if not MONTHLY_PATH.exists():
        print("First run Task 1 to produce the monthly incident summary.")
        return

    hotels, warnings = search_hotels(
        args.check_in,
        args.nights,
        args.guests,
        args.budget,
        limit=args.limit,
        offline=args.offline,
        refresh=args.refresh,
    )
    if hotels.empty:
        print("No hotel data is available. " + " ".join(warnings))
        return

    # Default to two examples; explicit hotel keys support the live demo.
    selected_keys = args.nearby or hotels.head(2).hotel_key.tolist()
    selected_keys = list(dict.fromkeys(selected_keys))
    if any(key not in set(hotels.hotel_key) for key in selected_keys):
        print("Choose --nearby hotel keys from the retrieved hotel list.")
        return

    write_outputs(hotels, args.output_dir, selected_keys, args.budget, warnings)


if __name__ == "__main__":
    main()
