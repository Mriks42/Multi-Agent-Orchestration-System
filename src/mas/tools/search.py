"""Web search, the one real-world tool the Research Agent is given.

Search is a hard dependency to test against, so it is a small Protocol with two
implementations: a live DuckDuckGo backend and a no-op used when search is
disabled or unavailable.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Protocol

from ..state import Source

log = logging.getLogger(__name__)

# DuckDuckGo has no official API and throttles automated use. Under throttling
# it answers "No results found" -- the same words as a genuinely empty search --
# which is how a live run lost 3 of its 5 queries, the earnings-release query
# among them, minutes after several earlier runs. A short backoff recovers most
# of these; a genuinely empty query only costs a few seconds before it gives up.
RETRIES = 2
BACKOFF_SECONDS = 1.5
_sleep = time.sleep  # replaced in tests


class SearchTool(Protocol):
    def __call__(self, query: str, max_results: int = 5) -> list[Source]: ...


def _null_search(query: str, max_results: int = 5) -> list[Source]:
    """Return nothing; the Research Agent then falls back to model knowledge."""
    return []


def _duckduckgo_search(query: str, max_results: int = 5) -> list[Source]:
    try:
        from ddgs import DDGS
    except ImportError:  # pragma: no cover - depends on the install
        log.warning("ddgs is not installed; continuing without web search")
        return []

    for attempt in range(RETRIES + 1):
        try:
            with DDGS() as ddgs:
                hits = list(ddgs.text(query, max_results=max_results))
            break
        except Exception as exc:  # network flakiness must not kill a report run
            if attempt == RETRIES:
                log.warning("search failed for %r after %d attempts: %s", query, attempt + 1, exc)
                return []
            # Doubling, with jitter so parallel queries do not retry in step
            # and hit the throttle together again.
            _sleep(BACKOFF_SECONDS * 2 ** attempt + random.uniform(0, 0.5))

    return [
        Source(
            title=hit.get("title", "") or query,
            url=hit.get("href", "") or hit.get("url", ""),
            snippet=(hit.get("body", "") or "")[:600],
        )
        for hit in hits
    ]


def build_search_tool(backend: str) -> SearchTool:
    """Resolve a backend name to a callable search tool."""
    if backend == "duckduckgo":
        return _duckduckgo_search
    if backend in ("none", "off", ""):
        return _null_search
    raise ValueError(f"unknown search backend: {backend!r}")
