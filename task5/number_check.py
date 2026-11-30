"""Check that every numeric token in a reply is present in the supplied facts."""

import re
from decimal import Decimal

NUMBER = re.compile(
    r"(?<![\d.])[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
)


def _fact_values(facts):
    if isinstance(facts, dict):
        for value in facts.values():
            yield from _fact_values(value)
    elif isinstance(facts, list):
        for value in facts:
            yield from _fact_values(value)
    elif facts is not None and not isinstance(facts, bool):
        yield str(facts)


def unsupported_numbers(reply: str, facts: dict[str, object]) -> list[str]:
    allowed = {
        Decimal(token.replace(",", ""))
        for value in _fact_values(facts)
        for token in NUMBER.findall(value)
    }
    return [
        token
        for token in NUMBER.findall(reply)
        if Decimal(token.replace(",", "")) not in allowed
    ]
