"""Throttled Xotelo requests with timestamped disk caching."""

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias

import requests


JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)
API_URL = "https://data.xotelo.com/api"
REQUEST_TIMEOUT_SECONDS = 45
MIN_REQUEST_INTERVAL_SECONDS = 1.0


class HotelAPI:
    def __init__(
        self,
        cache_dir: Path,
        offline: bool = False,
        refresh: bool = False,
    ) -> None:
        self.cache_dir = cache_dir
        self.offline = offline
        self.refresh = refresh
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "CS4371-Group19-SafeStay/1.0"})
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(
        self,
        endpoint: str,
        parameters: dict[str, str | int],
    ) -> tuple[dict[str, JSONValue] | None, dict[str, str]]:
        # Include every search parameter in the cache identity.
        request_spec = {"endpoint": endpoint, "parameters": parameters}
        serialized_request = json.dumps(request_spec, sort_keys=True).encode()
        digest = hashlib.sha256(serialized_request).hexdigest()
        cache_path = self.cache_dir / f"{endpoint}_{digest}.json"

        # Reuse an exact match unless a live refresh was requested.
        cached: dict[str, JSONValue] | None = None
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))

        if cached is not None and (self.offline or not self.refresh):
            return self.unpack(cached, "cached")

        if self.offline:
            return None, {
                "source": "unavailable",
                "error": "No matching cached response.",
            }

        # Keep network access sequential and respect the service interval.
        self.wait_for_service()
        url = f"{API_URL}/{endpoint}"
        try:
            response = self.session.get(
                url,
                params=parameters,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            received_at = datetime.now(timezone.utc).isoformat()
            envelope = {
                "request": request_spec,
                "retrieved_at": received_at,
                "status_code": response.status_code,
                "response_text": response.text,
            }

            # Failed refreshes must not replace the last usable response.
            attempt_id = time.time_ns()
            attempt_path = self.cache_dir / f"{endpoint}_{digest}_{attempt_id}.json"
            attempt_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
            response.raise_for_status()

            # An HTTP success can still contain an API-level failure.
            payload = response.json()
            if not isinstance(payload, dict):
                return self.fallback(
                    cached, "Xotelo returned an unexpected response format."
                )

            if payload.get("error") or not isinstance(payload.get("result"), dict):
                error = f"Xotelo returned an error: {payload.get('error')}"
                return self.fallback(cached, error)

            # Do not replace an exact-search cache with mismatched provider prices.
            if endpoint == "rates":
                rates_result = payload["result"]
                expected_fields = ("chk_in", "chk_out", "currency")
                matches_search = all(
                    rates_result.get(field) == parameters.get(field)
                    for field in expected_fields
                )
                if not matches_search:
                    return self.fallback(
                        cached, "Provider dates or currency do not match the search."
                    )

            cache_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
            return self.unpack(envelope, "live")

        except (requests.RequestException, ValueError) as error:
            return self.fallback(cached, str(error))

    def wait_for_service(self) -> None:
        # Persist timing so a new process does not immediately repeat a call.
        throttle_path = self.cache_dir / ".last_request"
        if throttle_path.exists():
            last_request = float(throttle_path.read_text())
            delay = MIN_REQUEST_INTERVAL_SECONDS - (time.time() - last_request)
            if delay > 0:
                time.sleep(delay)

        throttle_path.write_text(str(time.time()))

    def fallback(
        self,
        cached: dict[str, JSONValue] | None,
        error: str,
    ) -> tuple[dict[str, JSONValue] | None, dict[str, str]]:
        if cached is None:
            return None, {"source": "unavailable", "error": error}

        # Preserve the original retrieval time when using older prices.
        payload, provenance = self.unpack(cached, "cached_fallback")
        provenance["error"] = error
        return payload, provenance

    @staticmethod
    def unpack(
        envelope: dict[str, JSONValue],
        source: str,
    ) -> tuple[dict[str, JSONValue], dict[str, str]]:
        # Keep source metadata separate from the provider result.
        payload = json.loads(str(envelope["response_text"]))
        provenance = {
            "source": source,
            "retrieved_at": str(envelope["retrieved_at"]),
            "provider_timestamp": str(payload.get("timestamp", "")),
            "error": "",
        }
        return payload["result"], provenance
