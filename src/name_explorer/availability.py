"""Lazy async PyPI and npm package name availability checker with TTL cache."""

from __future__ import annotations

import asyncio
import re
import time
from collections import OrderedDict
from typing import Any, Sequence

import httpx

_SLUG_RE = re.compile(r"[^a-z0-9-]+")
_MULTI_DASH_RE = re.compile(r"-{2,}")

PYPI_URL_TEMPLATE = "https://pypi.org/pypi/{slug}/json"
NPM_URL_TEMPLATE = "https://registry.npmjs.org/{slug}"


def normalize_package_name(word: str) -> str:
    """Normalize a candidate word or phrase to a PyPI/npm package slug."""
    slug = _SLUG_RE.sub("-", word.lower()).strip("-")
    slug = _MULTI_DASH_RE.sub("-", slug)
    return slug


class AvailabilityChecker:
    """Bounded-concurrency PyPI and npm availability checker with TTL caching."""

    def __init__(
        self,
        *,
        concurrency: int = 6,
        timeout: float = 4.0,
        ttl_seconds: float = 1800.0,
        max_cache_size: int = 2000,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.concurrency = max(1, int(concurrency))
        self.timeout = float(timeout)
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.max_cache_size = max(0, int(max_cache_size))
        self._transport = transport
        self._cache: OrderedDict[str, tuple[float, dict[str, str]]] = OrderedDict()
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop: asyncio.AbstractEventLoop | None = None

    def clear_cache(self) -> None:
        self._cache.clear()

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem = asyncio.Semaphore(self.concurrency)
            self._sem_loop = loop
        return self._sem

    def _get_cached(self, slug: str, now: float) -> dict[str, str] | None:
        entry = self._cache.get(slug)
        if entry is None:
            return None
        expires_at, payload = entry
        if now >= expires_at:
            self._cache.pop(slug, None)
            return None
        self._cache.move_to_end(slug)
        return dict(payload)

    def _set_cached(self, slug: str, payload: dict[str, str], now: float) -> None:
        if self.ttl_seconds <= 0 or self.max_cache_size <= 0:
            return
        self._cache[slug] = (now + self.ttl_seconds, dict(payload))
        self._cache.move_to_end(slug)
        while len(self._cache) > self.max_cache_size:
            self._cache.popitem(last=False)

    @staticmethod
    async def _probe_registry(
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        url: str,
    ) -> str:
        async with sem:
            try:
                resp = await client.get(url)
                if resp.status_code == 200:
                    return "taken"
                if resp.status_code == 404:
                    return "free"
                return "unknown"
            except (httpx.HTTPError, asyncio.TimeoutError):
                return "unknown"

    async def check(
        self,
        words: Sequence[str],
        *,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Check PyPI and npm availability for each word, returning word -> status dict."""
        now = time.monotonic()
        results: dict[str, dict[str, Any]] = {}
        slug_to_words: dict[str, list[str]] = {}

        for raw_word in words:
            word = str(raw_word)
            slug = normalize_package_name(word)
            if not slug:
                results[word] = {"slug": "", "pypi": "unknown", "npm": "unknown", "cached": False}
                continue
            cached = self._get_cached(slug, now)
            if cached is not None:
                results[word] = {**cached, "cached": True}
            else:
                slug_to_words.setdefault(slug, []).append(word)

        if not slug_to_words:
            return results

        sem = self._get_semaphore()

        async def _check_one(active_client: httpx.AsyncClient, slug: str) -> tuple[str, dict[str, str]]:
            pypi_status, npm_status = await asyncio.gather(
                self._probe_registry(active_client, sem, PYPI_URL_TEMPLATE.format(slug=slug)),
                self._probe_registry(active_client, sem, NPM_URL_TEMPLATE.format(slug=slug)),
            )
            payload = {"slug": slug, "pypi": pypi_status, "npm": npm_status}
            return slug, payload

        if client is not None:
            checked = await asyncio.gather(
                *(_check_one(client, slug) for slug in slug_to_words)
            )
        else:
            client_kwargs: dict[str, Any] = {
                "timeout": self.timeout,
                "follow_redirects": True,
                "headers": {"User-Agent": "name-explorer/0.1 (+availability-check)"},
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            async with httpx.AsyncClient(**client_kwargs) as owned_client:
                checked = await asyncio.gather(
                    *(_check_one(owned_client, slug) for slug in slug_to_words)
                )

        done_time = time.monotonic()
        for slug, payload in checked:
            if payload["pypi"] != "unknown" or payload["npm"] != "unknown":
                self._set_cached(slug, payload, done_time)
            for word in slug_to_words[slug]:
                results[word] = {**payload, "cached": False}

        return results


_DEFAULT_CHECKER = AvailabilityChecker()


def clear_availability_cache() -> None:
    """Clear the module-level default availability cache."""
    _DEFAULT_CHECKER.clear_cache()


async def check_availability(
    words: Sequence[str],
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, dict[str, Any]]:
    """Check PyPI and npm availability for a list of candidate words."""
    return await _DEFAULT_CHECKER.check(words, client=client)
