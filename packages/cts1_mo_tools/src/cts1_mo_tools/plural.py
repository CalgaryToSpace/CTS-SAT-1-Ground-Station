"""Counts for display, with the noun pluralized to match: "1 window", "2 windows"."""

from __future__ import annotations

__all__ = ["plural"]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from decimal import Decimal


def plural(count: float | Decimal, noun: str) -> str:
    """`count` (with thousands separators) and `noun`, plus "s" unless it's 1:
    e.g. plural(1, "packet") == "1 packet", plural(1200, "packet") == "1,200 packets".
    """
    return f"{count:,} {noun}{'' if count == 1 else 's'}"
