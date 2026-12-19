"""FastAPI integration tests for all Name Explorer endpoints."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from name_explorer.angles import clear_angle_cache
from name_explorer.app import create_app
from name_explorer.availability import AvailabilityChecker


@pytest.fixture()
def api_client(synthetic_data_dir: Path, fake_embedder) -> TestClient:
    clear_angle_cache()

    def _mock_registry(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "pypi.org" in url and "/quoin/" in url:
            return httpx.Response(404)
        if "npmjs.org" in url and url.endswith("/quoin"):
            return httpx.Response(404)
        if "pypi.org" in url and "/vellum/" in url:
            return httpx.Response(200, json={"info": {"name": "vellum"}})
        if "npmjs.org" in url and url.endswith("/vellum"):
            return httpx.Response(200, json={"name": "vellum"})
        return httpx.Response(404)

    checker = AvailabilityChecker(transport=httpx.MockTransport(_mock_registry))
    app = create_app(
        data_dir=synthetic_data_dir,
        embedder=fake_embedder,
        availability_checker=checker,
        allow_llm=False,
    )
    return TestClient(app)


def test_index_and_mockup_routes(api_client: TestClient) -> None:
    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]

    mockup = api_client.get("/docs/ui-mockup.jpg")
    assert mockup.status_code == 200
    assert mockup.headers["content-type"] == "image/jpeg"
    assert len(mockup.content) > 1000


def test_stats_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 25
    assert data["total_entries"] == 25
    assert data["has_word_vecs"] is True
    assert data["domains_count"] >= 5
    assert isinstance(data["compass_axes"], list)
    assert all("id" in a and "label" in a for a in data["compass_axes"])
    assert any(a["id"] == "tactile" for a in data["compass_axes"])


def test_search_endpoint_filters_regex_and_pagination(api_client: TestClient) -> None:
    # Basic search with positive + repel seeds + regex filter
    resp = api_client.post(
        "/api/search",
        json={
            "seeds": [
                {"text": "ledger", "mode": "pin"},
                {"text": "corporate", "mode": "repel"},
            ],
            "regex": "^[a-z]{5,7}$",
            "obscurity": 0.8,
            "lateral": 0.7,
            "pos": ["noun"],
            "ngrams": [1],
            "blend": "centroid",
            "offset": 0,
            "limit": 4,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["regex_error"] is None
    assert body["total_matching"] > 4
    assert body["has_more"] is True
    assert len(body["items"]) == 4
    assert isinstance(body["elapsed_ms"], float)
    for item in body["items"]:
        assert item["pos"] == "noun"
        assert item["ngrams"] == 1
        assert 5 <= len(item["word"]) <= 7
        assert item["origin"] in ("angle", "link", "gloss", "direct")
        assert item["rarity"] in (1, 2, 3)

    # Second page has no overlap with first page
    page2 = api_client.post(
        "/api/search",
        json={
            "seeds": [
                {"text": "ledger", "mode": "pin"},
                {"text": "corporate", "mode": "repel"},
            ],
            "regex": "^[a-z]{5,7}$",
            "obscurity": 0.8,
            "lateral": 0.7,
            "pos": ["noun"],
            "ngrams": [1],
            "blend": "centroid",
            "offset": 4,
            "limit": 4,
        },
    )
    assert page2.status_code == 200
    ids1 = {it["id"] for it in body["items"]}
    ids2 = {it["id"] for it in page2.json()["items"]}
    assert ids1.isdisjoint(ids2)


def test_search_invalid_regex_returns_http_200_with_error(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/search",
        json={"seeds": [{"text": "ledger", "mode": "pin"}], "regex": "(unclosed"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["regex_error"] is not None
    assert body["total_matching"] == 0
    assert body["items"] == []
    assert body["has_more"] is False


def test_word_inspector_endpoint(api_client: TestClient) -> None:
    by_id = api_client.get("/api/word/2")
    assert by_id.status_code == 200
    data = by_id.json()
    assert data["id"] == 2
    assert data["word"] == "vellum"
    assert data["rarity_label"] == "rare"
    assert len(data["glosses"]) == 2
    assert len(data["neighbors"]) >= 3

    by_word = api_client.get("/api/word/vellum")
    assert by_word.status_code == 200
    assert by_word.json() == data

    by_phrase = api_client.get("/api/word/galley%20proof")
    assert by_phrase.status_code == 200
    assert by_phrase.json()["word"] == "galley proof"

    missing = api_client.get("/api/word/not-in-lexicon")
    assert missing.status_code == 404


def test_expand_angles_endpoint(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/expand-angles",
        json={"seeds": [{"text": "ledger", "mode": "pin"}], "count": 6},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "local-categories"
    assert isinstance(data["angles"], list)
    assert 1 <= len(data["angles"]) <= 6
    assert all(isinstance(a, dict) and "label" in a and "query" in a for a in data["angles"])

    # /api/search accepts both structured {label, query} angles and plain string angles
    search_structured = api_client.post(
        "/api/search",
        json={
            "seeds": [{"text": "ledger", "mode": "pin"}],
            "angles": [
                {"label": "Oakgall ink", "query": "iron gall, oakgall, botanical pigment"},
                "bookbinding paper",
            ],
            "lateral": 0.65,
            "limit": 10,
        },
    )
    assert search_structured.status_code == 200
    items = search_structured.json()["items"]
    assert len(items) > 0
    assert any(it["origin"] == "angle" for it in items)


def test_availability_endpoint(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/availability",
        json={"words": ["quoin", "vellum", "galley proof"]},
    )
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert results["quoin"]["slug"] == "quoin"
    assert results["quoin"]["pypi"] == "free"
    assert results["quoin"]["npm"] == "free"
    assert results["vellum"]["pypi"] == "taken"
    assert results["vellum"]["npm"] == "taken"
    assert results["galley proof"]["slug"] == "galley-proof"
    assert results["galley proof"]["pypi"] == "free"
    assert results["galley proof"]["npm"] == "free"


def test_request_bounds_and_safe_503(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regex > 200 chars is rejected with 422.
    too_long_regex = api_client.post("/api/search", json={"regex": "a" * 201})
    assert too_long_regex.status_code == 422

    # Availability list > 50 words is rejected with 422.
    too_many_words = api_client.post(
        "/api/availability",
        json={"words": [f"w{i}" for i in range(51)]},
    )
    assert too_many_words.status_code == 422

    # Missing lexicon.db returns 503 without leaking raw filesystem paths.
    empty_dir = tmp_path / "missing_secret_path_12345"
    empty_dir.mkdir()
    monkeypatch.setenv("NAME_EXPLORER_DATA_DIR", str(empty_dir))
    unbuilt_client = TestClient(create_app(allow_llm=False))
    resp = unbuilt_client.get("/api/stats")
    assert resp.status_code == 503
    assert "missing_secret_path_12345" not in resp.json()["detail"]


def test_search_zero_llm_levers_api(api_client: TestClient) -> None:
    # Sense selection + focus_senses + suggested_domains + steer_toward/away + compass + domains
    resp = api_client.post(
        "/api/search",
        json={
            "seeds": [{"text": "ledger", "mode": "pin", "sense_idx": 1}],
            "steer_toward": "botanical ink pigment",
            "steer_away": "corporate enterprise",
            "compass": "tactile",
            "compass_strength": 0.55,
            "domains": ["Nautical"],
            "lateral": 0.6,
            "limit": 15,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["focus_senses"] is not None
    assert body["focus_senses"]["word"] == "ledger"
    assert body["focus_senses"]["selected"] == 1
    assert len(body["focus_senses"]["senses"]) == 2
    assert isinstance(body["suggested_domains"], list)
    assert len(body["suggested_domains"]) >= 1
    assert any(it["origin"] == "domain" for it in body["items"])

    # Bounds checks on new fields
    bad_steer = api_client.post("/api/search", json={"steer_toward": "x" * 201})
    assert bad_steer.status_code == 422
    bad_compass_str = api_client.post("/api/search", json={"compass_strength": 0.95})
    assert bad_compass_str.status_code == 422
