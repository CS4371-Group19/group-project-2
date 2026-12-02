"""Download Chicago community-area boundaries, reusing the cache by default."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "task1" / "cache"
URL = "https://data.cityofchicago.org/resource/igwz-8jzy.geojson"
COMMUNITY_AREA_COUNT = 77


def validate_boundaries(geojson: object) -> None:
    if not isinstance(geojson, dict) or geojson.get("type") != "FeatureCollection":
        raise ValueError("Unexpected boundary response format.")

    features = geojson.get("features")
    if not isinstance(features, list):
        raise ValueError("Expected a list of community-area features.")

    if len(features) != COMMUNITY_AREA_COUNT:
        raise ValueError(
            f"Expected {COMMUNITY_AREA_COUNT} community areas, received {len(features)}"
        )


def download_boundaries(refresh: bool = False) -> None:
    output_file = CACHE_DIR / "chicago_boundaries.geojson"
    metadata_file = CACHE_DIR / "chicago_boundaries.meta.json"

    # Require retrieval metadata as well as the response, as in the incident cache.
    if not refresh and output_file.is_file() and metadata_file.is_file():
        geojson = json.loads(output_file.read_text(encoding="utf-8"))
        validate_boundaries(geojson)
        print(f"Using cached Chicago community-area boundaries: {output_file}")
        print("Use --refresh to download the boundaries again.")
        return

    load_dotenv(ROOT / ".env")
    app_token = os.getenv("CHICAGO_APP_TOKEN")
    headers: dict[str, str] = {}
    if app_token:
        headers["X-App-Token"] = app_token

    print("Downloading Chicago community-area boundaries...")
    response = requests.get(
        URL,
        headers=headers,
        params={"$limit": 100},
        timeout=60,
    )
    response.raise_for_status()

    geojson = response.json()
    validate_boundaries(geojson)

    # A failed request or invalid response must not replace the existing cache.
    metadata = {
        "source": URL,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "records": COMMUNITY_AREA_COUNT,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(geojson), encoding="utf-8")
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Boundary features: {COMMUNITY_AREA_COUNT}")
    print(f"Saved: {output_file}")
    print("Boundary download successful.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download again instead of using the cache.",
    )
    args = parser.parse_args()
    download_boundaries(refresh=args.refresh)


if __name__ == "__main__":
    main()
