
import os
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

# Project directories
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

API_URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.json"
TOKEN = os.getenv("CHICAGO_APP_TOKEN")

if not TOKEN:
    raise ValueError("Chicago API token not found!")

CACHE_DIR = ROOT / "task1" / "cache"
DATA_DIR = ROOT / "task1" / "data"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

LIMIT = 50000

WHERE = (
    "date >= '2022-01-01T00:00:00' "
    "AND date < '2025-01-01T00:00:00'"
)

headers = {"X-App-Token": TOKEN}

session = requests.Session()

offset = 0
total_records = 0
request_count = 0

print("Starting Chicago incident download...")
print("Date range: 2022-2024")

while True:

    cache_file = CACHE_DIR / f"incidents_{offset}.json"
    metadata_file = CACHE_DIR / f"incidents_{offset}.meta.json"

    if cache_file.exists() and metadata_file.exists():

        print(f"Loading cached batch: {offset}")

        with open(cache_file, "r", encoding="utf-8") as f:
            records = json.load(f)

    else:

        if request_count > 0:
            time.sleep(1)

        params = {
            "$where": WHERE,
            "$limit": LIMIT,
            "$offset": offset,
            "$order": "date, id"
        }

        print(f"Requesting offset {offset}...")

        response = session.get(
            API_URL,
            headers=headers,
            params=params,
            timeout=180
        )

        response.raise_for_status()
        records = response.json()
        request_count += 1

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(records, f)

        metadata = {
            "retrieved_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "offset": offset,
            "record_count": len(records)
        }

        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

    count = len(records)
    total_records += count

    print(f"Batch records: {count:,}")
    print(f"Total records: {total_records:,}")

    if count < LIMIT:
        break

    offset += LIMIT

print("\nDOWNLOAD COMPLETE")
print(f"Total records: {total_records:,}")
print(f"New API requests: {request_count}")
print(f"Cache: {CACHE_DIR}")
