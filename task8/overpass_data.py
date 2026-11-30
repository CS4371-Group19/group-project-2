import json
import time
from pathlib import Path
import requests

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
CACHE_FILE = Path("cache/overpass_attractions.json")

OVERPASS_QL = """
[out:json][timeout:25];
(
  nwr["tourism"="museum"](41.64,-87.94,42.02,-87.52);
  nwr["tourism"="attraction"](41.64,-87.94,42.02,-87.52);
  nwr["leisure"="park"](41.64,-87.94,42.02,-87.52);
);
out center;
"""


def get_overpass_data(
    query: str = OVERPASS_QL,
    cache_path: Path = CACHE_FILE,
    endpoints: list[str] = OVERPASS_URLS,
) -> dict:
    # 1. Return cached data if already downloaded
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    headers = {
        "User-Agent": "ChicagoTask8App/1.0 (student-project@example.edu)",
        "Accept": "application/json, text/plain, */*",
    }

    last_error = None
    for url in endpoints:
        try:
            time.sleep(1.0)
            response = requests.post(
                url,
                data={"data": query},
                headers=headers,
                timeout=30,
            )
            if response.status_code == 200:
                data = response.json()
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                return data

            print(f"[WARN] {url} -> HTTP {response.status_code}: {response.text[:250]}")
            last_error = requests.HTTPError(
                f"{response.status_code} for {url}", response=response
            )
        except requests.RequestException as exc:
            print(f"[WARN] {url} -> {exc}")
            last_error = exc

    raise RuntimeError("All Overpass endpoints failed.") from last_error

if __name__ == "__main__":
    raw_data = get_overpass_data()
    elements = raw_data.get("elements", [])
    print(f"Loaded {len(elements)} raw elements.")
    for p in elements[:5]:
        print(p)