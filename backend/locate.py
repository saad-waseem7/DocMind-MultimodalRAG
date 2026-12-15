"""Deterministic page and line lookups over the extracted text layer."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PAGE = re.compile(r"\b(?:page|pg\.?|p\.)\s*#?\s*(\d{1,6})(?!\d)", re.IGNORECASE)
_LINE = re.compile(r"\bline\s*#?\s*(\d{1,6})(?!\d)", re.IGNORECASE)
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
# Words that, right before "page N", show the request is about this document.
_CUES = frozenset(
    "about and at compare describe explain from in on or read see summarise summarize "
    "translate".split()
)
# A request made only of these words (plus the references) is a pure lookup.
_FILLER = frozenset(
    "a all and are at can content contents could display does exact exactly from full get "
    "give in is it me number of on please print quote read say said says show tell "
    "text the there what what's whats written you".split()
)
MAX_PAGES_PER_QUESTION = 5


@dataclass(frozen=True, slots=True)
class Location:
    pages: tuple[int, ...]
    line: int | None
    pure: bool  # True: answer with the stored text alone, no model involved.


def parse_location(question: str) -> Location | None:
    pages = tuple(dict.fromkeys(int(m) for m in _PAGE.findall(question)))
    if not pages:
        return None
    lines = [int(m) for m in _LINE.findall(question)]
    rest = _LINE.sub(" ", _PAGE.sub(" ", question)).lower()
    pure = len(lines) <= 1 and all(word in _FILLER for word in _WORD.findall(rest))
    line = lines[0] if len(lines) == 1 and len(pages) == 1 else None
    if not (pure or lines or _refers_to_document(question)):
        return None
    return Location(pages[:MAX_PAGES_PER_QUESTION], line, pure)


def _refers_to_document(question: str) -> bool:
    """Tells "explain page 3" apart from "how do I return a page 404?"."""
    if any(char.isalpha() and not char.isascii() for char in question):
        return True  # The English cue words cannot judge other scripts.
    for match in _PAGE.finditer(question):
        before = _WORD.findall(question[: match.start()].lower())
        if not before or before[-1] in _CUES:
            return True
    return False


def fenced(text: str) -> str:
    """Markdown code block that the content cannot break out of."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"
