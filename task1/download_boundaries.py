
import json
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
import os

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "task1" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT / ".env")
APP_TOKEN = os.getenv("CHICAGO_APP_TOKEN")

URL = "https://data.cityofchicago.org/resource/igwz-8jzy.geojson"

headers = {}
if APP_TOKEN:
    headers["X-App-Token"] = APP_TOKEN

params = {"$limit": 100}

print("Downloading Chicago community-area boundaries...")

response = requests.get(
    URL,
    headers=headers,
    params=params,
    timeout=60
)
response.raise_for_status()

geojson = response.json()

if geojson.get("type") != "FeatureCollection":
    raise ValueError("Unexpected boundary response format.")

features = geojson.get("features", [])

if len(features) != 77:
    raise ValueError(
        f"Expected 77 community areas, received {len(features)}"
    )

output_file = CACHE_DIR / "chicago_boundaries.geojson"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(geojson, f)

metadata = {
    "source": URL,
    "retrieved_at": datetime.now(timezone.utc).isoformat(),
    "records": len(features)
}

with open(
    CACHE_DIR / "chicago_boundaries.meta.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print(f"Boundary features: {len(features)}")
print(f"Saved: {output_file}")
print("Boundary download successful.")
