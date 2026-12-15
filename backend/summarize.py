"""Splits a whole document into a bounded number of summary batches."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

from config import Settings


@dataclass(frozen=True, slots=True)
class Batch:
    text: str
    first_page: int
    last_page: int


@dataclass(frozen=True, slots=True)
class Plan:
    batches: list[Batch]
    sampled: bool  # True when some of the document had to be skipped.


def _pieces(pages: dict[int, str], size: int) -> Iterator[tuple[int, str]]:
    for number in sorted(pages):
        text = pages[number].strip()
        header = f"[Page {number}]\n"
        step = size - len(header)
        for start in range(0, len(text), step):
            yield number, header + text[start : start + step]


def _pack(pages: dict[int, str], size: int) -> list[Batch]:
    batches: list[Batch] = []
    parts: list[str] = []
    length = first = last = 0
    for page, piece in _pieces(pages, size):
        if parts and length + len(piece) + 2 > size:
            batches.append(Batch("\n\n".join(parts), first, last))
            parts, length = [], 0
        if not parts:
            first = page
        parts.append(piece)
        length += len(piece) + 2
        last = page
    if parts:
        batches.append(Batch("\n\n".join(parts), first, last))
    return batches


def plan_batches(pages: dict[int, str], settings: Settings) -> Plan:
    """Grow the batch size until everything fits; sample evenly only if it cannot."""
    limit = settings.max_global_batches
    ceiling = max(settings.global_batch_chars, settings.global_batch_chars_ceiling)
    total = sum(len(text) for text in pages.values())
    size = min(ceiling, max(settings.global_batch_chars, math.ceil(total / limit)))
    batches = _pack(pages, size)
    while len(batches) > limit and size < ceiling:
        size = min(ceiling, math.ceil(size * 1.15))
        batches = _pack(pages, size)
    if len(batches) <= limit:
        return Plan(batches, sampled=False)
    if limit == 1:
        return Plan(batches[:1], sampled=True)
    step = (len(batches) - 1) / (limit - 1)
    return Plan([batches[round(i * step)] for i in range(limit)], sampled=True)
