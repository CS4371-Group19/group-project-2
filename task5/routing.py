"""Select supported trip-planning features before collecting their inputs."""

import re


def request_topic(question: str) -> str | None:
    """Return None for a short follow-up that does not identify a new feature."""
    text = question.casefold()

    if re.search(r"\b(poem|poetry|birthday|code|recipe|politics)\b", text):
        return "unsupported"

    if re.search(
        r"\b(best|ideal|most comfortable)\s+(time|months?)\b"
        r"|\bmonths?\b[^?]*\b(best|ideal|most comfortable)\b",
        text,
    ):
        return "best_months"

    if re.search(r"\b(incidents?|crime|seasonal)\b", text):
        if re.search(r"\b(rise|increase|seasonal)\b", text):
            return "seasonal_outlook"

        if re.search(r"\b(fewest|lowest|least)\b", text):
            return "lowest_outlook"

        if not re.search(r"\bhotels?\b", text):
            return "outlook"

    if (
        re.search(r"\b(neighbou?rhoods?|areas?)\b", text)
        and re.search(r"\b(best|recommend|stay|attractions?|museums?)\b", text)
        and not re.search(r"\b(find|cheapest|book)\b.*\bhotels?\b", text)
    ):
        return "neighbourhoods"

    if re.search(
        r"\b(hotels?|lodging|stay|cheaper|book|booking|motels?|accommodation)\b", text
    ):
        if re.search(r"\b(near|nearby)\b", text):
            return "nearby"

        return "hotels"

    if re.search(r"\b(attractions?|places|museums?|parks?|galleries|visit)\b", text):
        return "attractions"

    return None
