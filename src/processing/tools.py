"""Built-in tools available to enrichment blocks."""

import asyncio
import os
import random
import threading
import time
from dataclasses import dataclass
from datetime import timezone
import logging
from math import ceil
from pathlib import Path
from time import monotonic
from typing import Any

from ddgs import DDGS

from ..common.links import http_link
from ..models import ContentItem
from .history import HistorySearchTool

logger = logging.getLogger(__name__)

DEFAULT_WEB_SEARCH_MIN_INTERVAL_SEC = 5.0
MAX_WEB_SEARCH_ATTEMPTS = 5
WEB_SEARCH_BACKOFF_JITTER_SEC = 1.5

_search_lock = threading.Lock()
_last_search_started = 0.0


@dataclass(frozen=True)
class ToolResult:
    request_id: str
    block_id: str
    tool: str
    results: list[dict[str, str]]


def _env_float(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


def _is_rate_limit_error(exc: Exception) -> bool:
    message = str(exc).lower()
    class_name = type(exc).__name__.lower()
    return (
        "ratelimitexception" in class_name
        or "202" in message and "ratelimit" in message
        or "rate limit" in message
        or "rate-limit" in message
        or "429" in message
    )


def _wait_for_search_slot(deadline: float) -> bool:
    """Serialize DDGS calls and enforce the process-wide request floor."""
    global _last_search_started

    interval = _env_float(
        "HORIZON_WEB_SEARCH_MIN_INTERVAL_SEC",
        DEFAULT_WEB_SEARCH_MIN_INTERVAL_SEC,
    )
    now = monotonic()
    wait = max(0.0, interval - (now - _last_search_started))
    remaining = deadline - now
    if wait > 0:
        if wait > remaining:
            return False
        time.sleep(wait)
        now = monotonic()
    _last_search_started = now
    return deadline - now >= 0


def _search_links(query: str, timeout: float) -> list[dict[str, str]]:
    """Up to three results the summarizer can link.

    DuckDuckGo 202 responses are soft blocks. Serialize calls, pace them, and retry with
    bounded exponential backoff and jitter. Relative links are retried once for an absolute
    result.
    """
    deadline = monotonic() + timeout

    with _search_lock:
        for attempt in range(MAX_WEB_SEARCH_ATTEMPTS):
            if not _wait_for_search_slot(deadline):
                return []

            left = deadline - monotonic()
            if left <= 0:
                return []

            try:
                found = DDGS(timeout=max(1, ceil(left))).text(
                    query,
                    max_results=10,
                    backend="duckduckgo",
                ) or []
            except Exception as exc:
                if not _is_rate_limit_error(exc) or attempt >= MAX_WEB_SEARCH_ATTEMPTS - 1:
                    raise
                delay = (2 ** attempt) + random.uniform(0, WEB_SEARCH_BACKOFF_JITTER_SEC)
                remaining = deadline - monotonic()
                if delay > remaining:
                    logger.warning(
                        "web_search rate limited for %r; retry delay %.1fs exceeds "
                        "%.1fs remaining",
                        query,
                        delay,
                        remaining,
                    )
                    return []
                logger.warning(
                    "web_search rate limited for %r; retrying in %.1fs (%d/%d)",
                    query,
                    delay,
                    attempt + 1,
                    MAX_WEB_SEARCH_ATTEMPTS,
                )
                time.sleep(delay)
                continue

            linked = [
                {**result, "href": link}
                for result in found
                if (link := http_link(result.get("href", "")))
            ]
            left = deadline - monotonic()
            if linked or not found or attempt > 0 or left <= 0:
                return linked[:3]
    return []


class WebSearchTool:
    name = "web_search"
    default_timeout_sec = 60.0

    @staticmethod
    def validate_arguments(arguments: dict[str, Any]) -> None:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("web_search requires a non-empty query")

    async def execute(self, arguments: dict[str, Any]) -> list[dict[str, str]]:
        self.validate_arguments(arguments)
        query = arguments["query"]
        try:
            timeout_sec = max(0.1, float(os.getenv("HORIZON_WEB_SEARCH_TIMEOUT", self.default_timeout_sec)))
        except ValueError:
            timeout_sec = self.default_timeout_sec
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(_search_links, query.strip(), timeout_sec),
                timeout=timeout_sec,
            )
        except asyncio.TimeoutError:
            logger.warning("web_search timed out after %.1fs for %r", timeout_sec, query)
            return []
        except Exception as exc:
            logger.warning("web_search failed for %r: %s", query, exc)
            return []
        return [
            {
                "title": str(result.get("title", "")),
                "url": result["href"],
                "text": str(result.get("body", "")),
            }
            for result in raw
        ]


class ToolRegistry:
    """Small allowlisted registry for executable profile tools."""

    def __init__(self, summaries_dir: Path | None = None):
        self._tools = {
            WebSearchTool.name: WebSearchTool(),
            HistorySearchTool.name: HistorySearchTool(summaries_dir),
        }

    @property
    def names(self) -> set[str]:
        return set(self._tools)

    def validate_arguments(self, tool: str, arguments: dict[str, Any]) -> None:
        """Raise ValueError if the tool would reject these arguments."""
        self._tools[tool].validate_arguments(arguments)

    async def execute(
        self,
        request_id: str,
        block_id: str,
        tool: str,
        arguments: dict[str, Any],
        current_item: ContentItem | None = None,
    ) -> ToolResult:
        try:
            implementation = self._tools[tool]
        except KeyError as exc:
            raise ValueError(f"Unknown enrichment tool: {tool}") from exc
        if isinstance(implementation, HistorySearchTool) and current_item is not None:
            results = await implementation.execute(
                arguments,
                before=current_item.published_at.astimezone(timezone.utc).date(),
                exclude_url=str(current_item.url),
            )
        else:
            results = await implementation.execute(arguments)
        return ToolResult(
            request_id=request_id,
            block_id=block_id,
            tool=tool,
            results=results,
        )
