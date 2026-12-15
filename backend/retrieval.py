"""Combine semantic matches with literal matches in the leased page snapshot."""

from __future__ import annotations

import re
from collections import Counter

from store import Chunk

_STOP = frozenset(
    "about after and are can could did does explain for from how into more please "
    "tell that the their them there these this was were "
    "what when where which who why with would you".split()
)
_WORD = re.compile(r"[\w-]{3,}")
_CITATION = re.compile(r"\[p\.\s*(\d{1,6})\]", re.I)


def matches(pages: dict[int, str], term: str) -> list[dict[str, int | str]]:
    """One literal hit per matching page. Bound both the query and the response."""
    needle = re.compile(re.escape(term), re.I)
    results: list[dict[str, int | str]] = []
    for number, text in pages.items():
        hit = needle.search(text)
        if hit:
            results.append(
                {"page": number, "snippet": text[max(0, hit.start() - 65) : hit.end() + 95]}
            )
            if len(results) == 50:
                break
    return results


def select_chunks(
    pages: dict[int, str], semantic: list[Chunk], question: str, k: int
) -> list[Chunk]:
    # Repeated boilerplate must not dominate. Reward rare terms and quoted phrases.
    terms = list(
        dict.fromkeys(t for t in _WORD.findall(question.lower()) if t not in _STOP)
    )[:10]
    phrases = re.findall(r'"([^"\n]{2,120})"', question.lower())[:3]
    candidates: dict[int, dict[str, int]] = {}
    frequency: Counter[str] = Counter()
    if terms or phrases:
        for number, text in pages.items():
            lower = text.lower()
            hits = {term: pos for term in terms + phrases if (pos := lower.find(term)) >= 0}
            if hits:
                candidates[number] = hits
                frequency.update(hits.keys())

    def is_identifier(term: str) -> bool:
        return any(c.isdigit() or c in "_-" for c in term)

    def weight(term: str) -> float:
        # An exact ticket ID should beat a page containing "support ticket".
        boost = 16 if term in phrases else 8 if is_identifier(term) else 1
        return boost / frequency[term]

    def score(number: int) -> float:
        return sum(map(weight, candidates[number]))

    lexical = sorted(candidates, key=score, reverse=True)
    ranked = list(semantic)
    # Promote exact identifiers even when the encoder truncates or misses them.
    for page in reversed(lexical[: min(3, k)]):
        hits = candidates[page]
        best = max(hits, key=weight)
        if (
            k == 1
            and best not in phrases
            and not is_identifier(best)
            and len(hits) < len(terms)
        ):
            continue
        if any(chunk.page == page and best in chunk.text.lower() for chunk in ranked[:k]):
            continue
        start = max(0, hits[best] - 330)
        ranked.insert(
            0,
            Chunk(
                page,
                f"[Source: PDF Viewer Page {page}]\n{pages[page][start : start + 850]}",
            ),
        )
    seen: set[tuple[int, str]] = set()
    result: list[Chunk] = []
    for chunk in ranked:
        key = (chunk.page, chunk.text)
        if chunk.page in pages and key not in seen:
            seen.add(key)
            result.append(chunk)
            if len(result) == k:
                break
    return result


def validate_citations(text: str, allowed: set[int]) -> tuple[str, list[int]]:
    """Only turn explicit page markers from supplied context into navigation."""
    cited: set[int] = set()

    def check(match: re.Match[str]) -> str:
        page = int(match[1])
        if page not in allowed:
            return "[unverified page]"
        cited.add(page)
        return f"[p. {page}]"

    cleaned = _CITATION.sub(check, text)
    return cleaned, sorted(cited)
