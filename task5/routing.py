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


def request_topics(question: str) -> list[str]:
    """Include additional supported features explicitly requested together."""
    primary = request_topic(question)
    if primary is None:
        return []

    if primary == "unsupported":
        return [primary]

    topics = [primary]
    text = question.casefold()

    # Temperature/incident criteria describe the best-month score itself.
    if primary != "best_months" and re.search(r"\b(incidents?|crime|seasonal)\b", text):
        incident_topic = "outlook"
        if re.search(r"\b(rise|increase|seasonal)\b", text):
            incident_topic = "seasonal_outlook"
        elif re.search(r"\b(fewest|lowest|least)\b", text):
            incident_topic = "lowest_outlook"

        if incident_topic not in topics:
            topics.append(incident_topic)

    if primary != "neighbourhoods" and re.search(
        r"\b(hotels?|lodging|booking|motel)\b", text
    ):
        hotel_topic = "hotels"
        if re.search(r"\b(near|nearby)\b", text):
            hotel_topic = "nearby"

        if hotel_topic not in topics:
            topics.append(hotel_topic)

    asks_to_visit = re.search(r"\bvisit\b", text)
    names_places = re.search(r"\b(places|museums?|parks?|attractions?)\b", text)
    if (
        primary != "neighbourhoods"
        and asks_to_visit
        and names_places
        and "attractions" not in topics
    ):
        topics.append("attractions")

    if primary != "neighbourhoods" and re.search(
        r"\brecommend\s+(?:chicago\s+)?neighbou?rhoods?\b", text
    ):
        topics.append("neighbourhoods")

    return topics
