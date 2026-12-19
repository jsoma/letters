"""Optional LLM lateral angle expander with clean offline category fallback."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx

from name_explorer.engine import LexiconEngine, _normalize_seeds

_CACHE_MAX = 512
_ANGLE_CACHE: OrderedDict[tuple[tuple[tuple[str, str], ...], int], dict[str, Any]] = OrderedDict()

_ENV_KEY_SOURCES: tuple[tuple[str, tuple[str, ...], Path], ...] = (
    (
        "google",
        ("GOOGLE_AI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
        Path.home() / ".config" / "google" / ".env",
    ),
    ("groq", ("GROQ_API_KEY",), Path.home() / ".config" / "groq" / ".env"),
    (
        "openrouter",
        ("OPENROUTER_API_KEY",),
        Path.home() / ".config" / "openrouter" / "openrouter.env",
    ),
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_LEAD_NUM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def clear_angle_cache() -> None:
    """Clear the in-memory angle expansion cache."""
    _ANGLE_CACHE.clear()


def _read_key_from_dotenv(path: Path, key_names: Sequence[str]) -> str | None:
    if not path.is_file():
        return None
    wanted = set(key_names)
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key not in wanted:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1].strip()
        if val:
            return val
    return None


def _discover_providers() -> list[tuple[str, str]]:
    """Return all configured (provider_name, api_key) pairs without logging secrets."""
    if os.environ.get("NAME_EXPLORER_DISABLE_LLM", "").strip().lower() in ("1", "true", "yes"):
        return []

    found: list[tuple[str, str]] = []
    for provider, env_names, dotenv_path in _ENV_KEY_SOURCES:
        key_val: str | None = None
        for env_name in env_names:
            val = os.environ.get(env_name, "").strip()
            if val:
                key_val = val
                break
        if not key_val:
            key_val = _read_key_from_dotenv(dotenv_path, env_names)
        if key_val:
            found.append((provider, key_val))
    return found


def _discover_provider() -> tuple[str, str] | None:
    """Return first configured (provider_name, api_key) without logging or leaking secrets."""
    providers = _discover_providers()
    return providers[0] if providers else None


def _build_prompt(norm_seeds: list[dict[str, str]], count: int) -> str:
    positives = [s["text"] for s in norm_seeds if s["mode"] != "repel"]
    negatives = [s["text"] for s in norm_seeds if s["mode"] == "repel"]
    pos_str = ", ".join(positives) if positives else "craft, tools, naming"
    avoid_clause = f" Avoid concepts related to: {', '.join(negatives)}." if negatives else ""
    return (
        f"Given these naming seed concepts: {pos_str}.{avoid_clause} "
        f"Return a JSON array of exactly {count} concise 2-3 word lateral craft, material, "
        f"historical workshop, natural phenomenon, or metaphorical domain phrases for discovering "
        f"evocative product names. Do NOT return direct synonyms or repeat the seed words. "
        f"Respond ONLY with a valid JSON array of strings."
    )


def _parse_and_clean_angles(
    raw_text: str,
    seed_lowers: set[str],
    count: int,
) -> list[str]:
    text = raw_text.strip()
    if not text:
        return []
    text = _FENCE_RE.sub("", text).strip()

    candidates: list[str] = []
    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                parsed = None

    if isinstance(parsed, list):
        candidates = [str(x) for x in parsed]
    elif isinstance(parsed, dict):
        for key in ("angles", "phrases", "items"):
            val = parsed.get(key)
            if isinstance(val, list):
                candidates = [str(x) for x in val]
                break

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        phrase = _LEAD_NUM_RE.sub("", item).strip().strip("\"'.,;:")
        phrase = " ".join(phrase.split())
        if not phrase:
            continue
        words = phrase.split()
        if len(phrase) < 3 or len(phrase) > 48 or len(words) > 5:
            continue
        low = phrase.lower()
        if low in seen or low in seed_lowers:
            continue
        seen.add(low)
        cleaned.append(phrase)
        if len(cleaned) >= count:
            break
    return cleaned


async def _call_provider(
    provider: str,
    api_key: str,
    prompt: str,
    client: httpx.AsyncClient,
) -> str:
    if provider == "groq":
        resp = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": os.environ.get("NAME_EXPLORER_GROQ_MODEL", "openai/gpt-oss-20b"),
                "messages": [
                    {
                        "role": "system",
                        "content": "You output only compact JSON arrays of short naming domain phrases.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.7,
                "max_tokens": 220,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])

    if provider == "openrouter":
        resp = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": os.environ.get(
                    "NAME_EXPLORER_OPENROUTER_MODEL", "google/gemini-2.5-flash-lite"
                ),
                "messages": [
                    {
                        "role": "system",
                        "content": "You output only compact JSON arrays of short naming domain phrases.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.7,
                "max_tokens": 220,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])

    if provider == "google":
        model = os.environ.get("NAME_EXPLORER_GOOGLE_MODEL", "gemini-2.5-flash-lite")
        resp = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.7,
                    "maxOutputTokens": 220,
                    "responseMimeType": "application/json",
                },
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["candidates"][0]["content"]["parts"][0]["text"])

    raise ValueError(f"Unsupported angle provider: {provider}")


async def expand_angles(
    seeds: Sequence[Mapping[str, Any] | str] | None,
    engine: LexiconEngine,
    count: int = 8,
    *,
    refresh: bool = False,
    allow_llm: bool = True,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Generate lateral craft/material/metaphor angle chips, falling back to local categories."""
    limit = max(1, min(16, int(count)))
    norm_seeds = _normalize_seeds(seeds)
    seeds_key = tuple(sorted((s["text"].lower(), s["mode"]) for s in norm_seeds))
    cache_key = (seeds_key, limit)

    if not refresh and cache_key in _ANGLE_CACHE:
        _ANGLE_CACHE.move_to_end(cache_key)
        cached_val = _ANGLE_CACHE[cache_key]
        return {
            "angles": list(cached_val["angles"]),
            "provider": cached_val["provider"],
            "cached": True,
        }

    seed_lowers = {s["text"].lower() for s in norm_seeds}
    angles: list[str] = []
    provider_used = "local-categories"

    if allow_llm and norm_seeds:
        providers = _discover_providers()
        if providers:
            prompt = _build_prompt(norm_seeds, limit)
            for provider_name, api_key in providers:
                try:
                    if client is not None:
                        raw_text = await _call_provider(provider_name, api_key, prompt, client)
                    else:
                        async with httpx.AsyncClient(timeout=8.0) as owned_client:
                            raw_text = await _call_provider(
                                provider_name, api_key, prompt, owned_client
                            )
                    parsed_angles = _parse_and_clean_angles(raw_text, seed_lowers, limit)
                    if parsed_angles:
                        angles = parsed_angles
                        provider_used = provider_name
                        break
                except Exception:
                    angles = []

    if not angles:
        angles = await asyncio.to_thread(engine.local_angles, norm_seeds, limit)
        provider_used = "local-categories"

    result = {
        "angles": angles,
        "provider": provider_used,
        "cached": False,
    }
    _ANGLE_CACHE[cache_key] = {"angles": list(angles), "provider": provider_used}
    _ANGLE_CACHE.move_to_end(cache_key)
    while len(_ANGLE_CACHE) > _CACHE_MAX:
        _ANGLE_CACHE.popitem(last=False)

    return result
