"""Unit tests for LexiconEngine, OnnxEmbedder, angle expansion, and availability checks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from name_explorer.angles import clear_angle_cache, expand_angles
from name_explorer.availability import AvailabilityChecker, normalize_package_name
from name_explorer.embedder import DEFAULT_MODEL_DIR, OnnxEmbedder
from name_explorer.engine import LexiconEngine


def _words(result: dict) -> list[str]:
    return [item["word"] for item in result["items"]]


def _item_map(result: dict) -> dict[str, dict]:
    return {item["word"]: item for item in result["items"]}


def test_engine_loads_metadata_and_stats(engine: LexiconEngine) -> None:
    stats = engine.stats()
    assert stats["count"] == 25
    assert stats["total_entries"] == 25
    assert stats["dim"] == 8
    assert stats["has_word_vecs"] is True
    assert stats["embedder_ready"] is True
    assert stats["pos_counts"]["noun"] == 19
    assert stats["pos_counts"]["verb"] == 3
    assert stats["pos_counts"]["adj"] == 3
    assert stats["ngram_counts"][2] == 3
    assert stats["meta"]["fixture"] == "synthetic-25"


def test_exact_regex_prefilter_and_invalid_regex(engine: LexiconEngine) -> None:
    # Exact regex matching 5-6 letter lowercase words starting with v/q/f/d
    res = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        regex=r"^[vqfd][a-z]{4,5}$",
        limit=50,
    )
    assert res["regex_error"] is None
    matched = set(_words(res))
    assert matched == {"vellum", "quoin", "folio", "deckle"}
    assert res["total_matching"] == 4
    assert res["has_more"] is False

    # Leading/trailing JS-style /pattern/flags are stripped cleanly.
    res_slashed = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        regex=r"/^[vqfd][a-z]{4,5}$/i",
        limit=50,
    )
    assert res_slashed["regex_error"] is None
    assert set(_words(res_slashed)) == matched

    # Empty stripped pattern "//" or "//i" skips regex loop and matches all entries.
    res_empty_slash = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        regex="//i",
        limit=50,
    )
    assert res_empty_slash["regex_error"] is None
    assert res_empty_slash["total_matching"] == 24

    # Invalid regex returns cleanly with regex_error and empty items (never raises).
    bad = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], regex=r"[unclosed")
    assert bad["regex_error"] is not None
    assert bad["total_matching"] == 0
    assert bad["items"] == []
    assert bad["has_more"] is False


def test_regex_redos_timeout_returns_gracefully(
    tmp_path: Path, fake_embedder
) -> None:
    import sqlite3

    from conftest import build_synthetic_lexicon

    data_dir = build_synthetic_lexicon(tmp_path / "redos_lex")
    conn = sqlite3.connect(str(data_dir / "lexicon.db"))
    # Insert a long pathological string into one existing word to trigger backtracking timeout.
    conn.execute("UPDATE entries SET word = ? WHERE id = 24", ("a" * 35 + "c",))
    conn.commit()
    conn.close()

    eng = LexiconEngine(data_dir, embedder=fake_embedder)
    res = eng.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        regex=r"^(a|aa)+b$",
        limit=10,
    )
    assert res["regex_error"] == "Regex timed out (try a simpler pattern)"
    assert res["total_matching"] == 0
    assert res["items"] == []
    assert res["has_more"] is False


def test_seed_words_are_excluded_from_results(engine: LexiconEngine) -> None:
    res = engine.search(
        seeds=[
            {"text": "ledger", "mode": "pin"},
            {"text": "corporate", "mode": "repel"},
        ],
        limit=50,
    )
    returned = set(_words(res))
    assert "ledger" not in returned
    assert "corporate" not in returned
    assert res["total_matching"] == 23


def test_centroid_vs_any_blend(engine: LexiconEngine) -> None:
    seeds = [
        {"text": "ledger", "mode": "pin"},
        {"text": "bollard", "mode": "pin"},
    ]
    res_centroid = engine.search(seeds=seeds, blend="centroid", lateral=0.0, obscurity=0.5, limit=30)
    res_any = engine.search(seeds=seeds, blend="any", lateral=0.0, obscurity=0.5, limit=30)

    # In "any" mode, a pure nautical specialist ("belay") gets full similarity to "bollard",
    # whereas in "centroid" mode its similarity is diluted by the 45-degree average vector.
    belay_any = _item_map(res_any)["belay"]["score"]
    belay_centroid = _item_map(res_centroid)["belay"]["score"]
    assert belay_any > belay_centroid + 0.15


def test_focus_weight_vs_pin_and_repel_penalty(engine: LexiconEngine) -> None:
    # Focusing "printing" pulls typography craft above accounting-only terms.
    focus_print = engine.search(
        seeds=[
            {"text": "ledger", "mode": "pin"},
            {"text": "printing", "mode": "focus"},
        ],
        lateral=0.5,
        limit=25,
    )
    # Focusing "ledger" pulls accounting/ledger terms up relative to printing.
    focus_ledger = engine.search(
        seeds=[
            {"text": "ledger", "mode": "focus"},
            {"text": "printing", "mode": "pin"},
        ],
        lateral=0.5,
        limit=25,
    )
    fp_scores = _item_map(focus_print)
    fl_scores = _item_map(focus_ledger)
    assert (fp_scores["quoin"]["score"] - fp_scores["accountbook"]["score"]) > (
        fl_scores["quoin"]["score"] - fl_scores["accountbook"]["score"]
    )

    # Repel seed "corporate" strongly penalizes "enterprise" and "balance sheet".
    no_repel = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], limit=25)
    with_repel = engine.search(
        seeds=[
            {"text": "ledger", "mode": "pin"},
            {"text": "corporate", "mode": "repel"},
        ],
        limit=25,
    )
    assert _item_map(with_repel)["enterprise"]["score"] < _item_map(no_repel)["enterprise"]["score"] - 0.30
    assert _item_map(with_repel)["balance sheet"]["score"] < _item_map(no_repel)["balance sheet"]["score"] - 0.30
    # Craft paper "vellum" is barely affected compared to corporate "enterprise",
    # and ranks comfortably ahead of "enterprise" once "corporate" is repelled.
    vellum_drop = _item_map(no_repel)["vellum"]["score"] - _item_map(with_repel)["vellum"]["score"]
    ent_drop = _item_map(no_repel)["enterprise"]["score"] - _item_map(with_repel)["enterprise"]["score"]
    assert vellum_drop < ent_drop * 0.25
    assert _item_map(with_repel)["vellum"]["score"] > _item_map(with_repel)["enterprise"]["score"] + 0.30


def test_lateral_slider_suppresses_synonyms_and_boosts_links(engine: LexiconEngine) -> None:
    direct = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        lateral=0.0,
        obscurity=0.5,
        limit=25,
    )
    lateral = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        lateral=1.0,
        obscurity=0.5,
        limit=25,
    )
    direct_map = _item_map(direct)
    lateral_map = _item_map(lateral)

    # Bare-word synonym "accountbook" drops strongly under high lateral;
    # Wiktionary 1-hop link neighbor "folio" rises above it, and "vellum" gains strongly relative to it.
    assert lateral_map["accountbook"]["score"] < direct_map["accountbook"]["score"] - 0.15
    assert lateral_map["folio"]["score"] > lateral_map["accountbook"]["score"]
    assert (lateral_map["vellum"]["score"] - lateral_map["accountbook"]["score"]) > (
        direct_map["vellum"]["score"] - direct_map["accountbook"]["score"]
    ) + 0.15
    assert lateral_map["folio"]["origin"] == "link"
    assert lateral_map["vellum"]["origin"] == "link"
    assert direct_map["accountbook"]["origin"] == "direct"

    # Shared-prefix morphological clones ("printer", "printed", "printshop") are penalized for seed "printing".
    print_lat = engine.search(
        seeds=[{"text": "printing", "mode": "pin"}],
        lateral=0.8,
        obscurity=0.5,
        limit=25,
    )
    pl_map = _item_map(print_lat)
    assert pl_map["colophon"]["score"] > pl_map["printer"]["score"]
    assert pl_map["quoin"]["score"] > pl_map["printshop"]["score"]


def test_obscurity_slider_shifts_common_vs_rare(engine: LexiconEngine) -> None:
    common_res = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        obscurity=0.0,
        lateral=0.3,
        limit=25,
    )
    rare_res = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        obscurity=1.0,
        lateral=0.3,
        limit=25,
    )
    c_map = _item_map(common_res)
    r_map = _item_map(rare_res)

    # Sliding Obscurity from 0.0 (Common) to 1.0 (Rare) lowers common "journal" (zipf 5.1)
    # and raises rare "vellum" (zipf 2.3) and "colophon" (zipf 1.9).
    assert r_map["journal"]["score"] < c_map["journal"]["score"] - 0.10
    assert r_map["vellum"]["score"] > c_map["vellum"]["score"] + 0.05
    assert c_map["journal"]["rarity"] == 1
    assert c_map["journal"]["rarity_label"] == "common"
    assert r_map["vellum"]["rarity"] == 3
    assert r_map["vellum"]["rarity_label"] == "rare"
    assert r_map["letterpress"]["rarity"] == 2
    assert r_map["letterpress"]["rarity_label"] == "uncommon"


def test_angles_boost_structured_and_string_and_origin_tagging(engine: LexiconEngine) -> None:
    base = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], lateral=0.6, limit=25)

    # Backwards-compatible plain string angle
    angled_str = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        angles=["botanical ink pigment"],
        lateral=0.6,
        limit=25,
    )
    assert _item_map(angled_str)["iron gall"]["score"] > _item_map(base)["iron gall"]["score"] + 0.25
    assert _item_map(angled_str)["oakgall"]["score"] > _item_map(base)["oakgall"]["score"] + 0.25
    assert _item_map(angled_str)["iron gall"]["origin"] == "angle"
    assert _item_map(angled_str)["oakgall"]["origin"] == "angle"

    # Structured {label, query} angle with multiple in-vocab comma-separated anchors
    # (exercises angle centroid + 2nd-highest anchor similarity `top2_anc`)
    angled_obj = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        angles=[
            {
                "label": "Oakgall ink craft",
                "query": "iron gall, oakgall, botanical pigment, ledger",
            }
        ],
        lateral=0.65,
        limit=25,
    )
    assert _item_map(angled_obj)["iron gall"]["origin"] == "angle"
    assert _item_map(angled_obj)["oakgall"]["origin"] == "angle"
    assert {"iron gall", "oakgall"}.issubset(set(_words(angled_obj)[:4]))

    # At high lateral (0.9), the structured angle pulls both anchors to the very top two slots.
    angled_high = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        angles=[
            {
                "label": "Oakgall ink craft",
                "query": "iron gall, oakgall, botanical pigment, ledger",
            }
        ],
        lateral=0.9,
        limit=25,
    )
    assert set(_words(angled_high)[:2]) == {"iron gall", "oakgall"}

    # Even at lateral=0.0, explicitly clicked angles still visibly steer results.
    base_lat0 = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], lateral=0.0, limit=25)
    angled_lat0 = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        angles=[{"label": "Oakgall ink craft", "query": "iron gall, oakgall"}],
        lateral=0.0,
        limit=25,
    )
    assert _item_map(angled_lat0)["iron gall"]["score"] > _item_map(base_lat0)["iron gall"]["score"] + 0.20


def test_synonym_centroid_deflation_without_angles(engine: LexiconEngine) -> None:
    # Even without word_vecs bare-word suppression, c_syn deflation at lateral > 0
    # lowers pure synonym-cluster alignment relative to orthogonal craft neighbors.
    direct = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        lateral=0.0,
        obscurity=0.5,
        limit=25,
    )
    deflated = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        lateral=1.0,
        obscurity=0.5,
        limit=25,
    )
    d_map = _item_map(direct)
    l_map = _item_map(deflated)
    # Direct synonym "accountbook" is deflated strongly while craft paper "vellum" gains relative rank.
    acct_drop = d_map["accountbook"]["score"] - l_map["accountbook"]["score"]
    vellum_drop = d_map["vellum"]["score"] - l_map["vellum"]["score"]
    assert acct_drop > vellum_drop + 0.15


def test_pos_ngrams_and_exclude_ids_filters(engine: LexiconEngine) -> None:
    verbs = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], pos=["verb"], limit=25)
    assert set(_words(verbs)) == {"belay", "emboss", "burnish"}

    adjs = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], pos=["adj"], limit=25)
    assert set(_words(adjs)) == {"corporate", "printed", "tactile"}

    phrases = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], ngrams=[2], limit=25)
    assert set(_words(phrases)) == {"galley proof", "balance sheet", "iron gall"}

    single_words = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], ngrams=[1], limit=25)
    assert all(item["ngrams"] == 1 for item in single_words["items"])

    excluded = engine.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        exclude_ids=[2, 16],
        limit=25,
    )
    assert "vellum" not in _words(excluded)
    assert "folio" not in _words(excluded)


def test_stem_diversity_prevents_clumping_and_pagination_is_exact(engine: LexiconEngine) -> None:
    # With no printing seed (so printer/printed/printshop aren't prefix-penalized),
    # stem-diversity should prevent print* words from clumping consecutively.
    res = engine.search(
        seeds=[{"text": "letterpress", "mode": "pin"}],
        lateral=0.0,
        limit=25,
    )
    words = _words(res)
    print_positions = [i for i, w in enumerate(words) if w.startswith("print")]
    assert len(print_positions) >= 3
    # No two consecutive positions should share the "print" stem when other stems exist.
    for a, b in zip(print_positions, print_positions[1:]):
        assert b - a > 1

    # Paginating 5 items at a time matches full listing with zero duplicates or drops.
    full = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], offset=0, limit=50)
    paginated_ids: list[int] = []
    offset = 0
    while True:
        page = engine.search(seeds=[{"text": "ledger", "mode": "pin"}], offset=offset, limit=5)
        paginated_ids.extend(item["id"] for item in page["items"])
        offset += len(page["items"])
        if not page["has_more"]:
            break
    assert paginated_ids == [item["id"] for item in full["items"]]
    assert len(paginated_ids) == full["total_matching"]
    assert len(set(paginated_ids)) == len(paginated_ids)


def test_freeform_oov_seed_uses_embedder(engine: LexiconEngine, fake_embedder) -> None:
    res = engine.search(
        seeds=[{"text": "maritime rigging", "mode": "pin"}],
        lateral=0.4,
        limit=5,
    )
    top_two = set(_words(res)[:2])
    assert top_two == {"bollard", "belay"}
    assert any("maritime rigging" in call for call in fake_embedder.calls)


def test_get_word_by_id_and_string(engine: LexiconEngine) -> None:
    by_id = engine.get_word("2")
    assert by_id is not None
    assert by_id["id"] == 2
    assert by_id["word"] == "vellum"
    assert by_id["rarity_label"] == "rare"
    assert len(by_id["glosses"]) == 2
    assert {n["word"] for n in by_id["neighbors"]} == {"ledger", "deckle", "buckram", "folio"}

    by_word = engine.get_word("VELLUM")
    assert by_word == by_id

    phrase = engine.get_word("galley proof")
    assert phrase is not None
    assert phrase["id"] == 7
    assert phrase["ngrams"] == 2

    assert engine.get_word("nonexistent-word") is None


def test_engine_works_without_word_vecs_file(tmp_path: Path, fake_embedder) -> None:
    from conftest import build_synthetic_lexicon

    data_dir = build_synthetic_lexicon(tmp_path / "no_word_vecs")
    (data_dir / "word_vecs.npy").unlink()

    eng = LexiconEngine(data_dir, embedder=fake_embedder)
    assert eng.has_word_vecs is False
    res = eng.search(seeds=[{"text": "ledger", "mode": "pin"}], limit=5)
    assert len(res["items"]) == 5


def test_string_neighbors_and_phrase_pos_compatibility(tmp_path: Path, fake_embedder) -> None:
    import sqlite3

    from conftest import build_synthetic_lexicon

    data_dir = build_synthetic_lexicon(tmp_path / "str_neighbors")
    conn = sqlite3.connect(str(data_dir / "lexicon.db"))
    # Mirror live lexicon.db: string-word neighbors and pos='phrase' for multi-word entries.
    conn.execute(
        "UPDATE entries SET neighbors_json = ? WHERE word_lower = 'vellum'",
        (json.dumps(["ledger", "deckle", "buckram"]),),
    )
    conn.execute("UPDATE entries SET pos = 'phrase' WHERE ngrams >= 2")
    conn.commit()
    conn.close()

    eng = LexiconEngine(data_dir, embedder=fake_embedder)
    detail = eng.get_word("vellum")
    assert detail is not None
    assert {n["word"] for n in detail["neighbors"]} == {"ledger", "deckle", "buckram"}

    # pos=['noun'] + ngrams=[2, 3] still surfaces pos='phrase' multi-word entries cleanly.
    res = eng.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        pos=["noun"],
        ngrams=[2, 3],
        limit=10,
    )
    assert set(_words(res)) == {"galley proof", "balance sheet", "iron gall"}

    # pos=['noun', 'phrase'] with ngrams=[] unions unigram nouns AND multi-word phrases.
    union_res = eng.search(
        seeds=[{"text": "ledger", "mode": "pin"}],
        pos=["noun", "phrase"],
        ngrams=[],
        limit=50,
    )
    union_words = set(_words(union_res))
    assert "vellum" in union_words
    assert "colophon" in union_words
    assert "galley proof" in union_words
    assert "belay" not in union_words  # verb excluded
    assert "tactile" not in union_words  # adj excluded


def test_local_angles_and_expand_angles_fallback_and_mock_llm(
    engine: LexiconEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_angle_cache()

    local = engine.local_angles([{"text": "ledger", "mode": "pin"}], count=6)
    assert 1 <= len(local) <= 6
    assert all(isinstance(a, dict) and "label" in a and "query" in a for a in local)
    local_labels = [a["label"] for a in local]
    assert "Bookbinding" in local_labels or "Accounting" in local_labels

    # Force fallback (allow_llm=False)
    out = asyncio.run(
        expand_angles(
            [{"text": "ledger", "mode": "pin"}],
            engine,
            count=6,
            allow_llm=False,
        )
    )
    assert out["provider"] == "local-categories"
    assert out["cached"] is False
    assert len(out["angles"]) >= 3
    assert all(isinstance(a, dict) and a["label"] == a["query"] for a in out["angles"])

    # Second call hits cache
    out_cached = asyncio.run(
        expand_angles(
            [{"text": "ledger", "mode": "pin"}],
            engine,
            count=6,
            allow_llm=False,
        )
    )
    assert out_cached["cached"] is True
    assert out_cached["angles"] == out["angles"]

    # Mocked Groq LLM success path returning structured {label, query} JSON array
    clear_angle_cache()
    monkeypatch.setenv("GROQ_API_KEY", "test-secret-do-not-leak")
    monkeypatch.delenv("NAME_EXPLORER_DISABLE_LLM", raising=False)

    def _mock_groq(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-secret-do-not-leak"
        req_body = json.loads(request.content.decode("utf-8"))
        assert req_body["max_tokens"] == 700
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            [
                                {
                                    "label": "Bookbinding materials",
                                    "query": "vellum, parchment, buckram, folio, deckle, awl, glue",
                                },
                                {
                                    "label": "Writing instruments",
                                    "query": "quill, nib, inkwell, stylus, iron gall, blotter",
                                },
                                {
                                    "label": "ledger",  # exact seed should be stripped
                                    "query": "ledger, book",
                                },
                            ]
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=payload)

    async def _run_mocked() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_groq)) as client:
            return await expand_angles(
                [{"text": "ledger", "mode": "pin"}],
                engine,
                count=4,
                allow_llm=True,
                client=client,
            )

    llm_out = asyncio.run(_run_mocked())
    assert llm_out["provider"] == "groq"
    labels = [a["label"] for a in llm_out["angles"]]
    assert "Bookbinding materials" in labels
    assert "Writing instruments" in labels
    assert "ledger" not in [lbl.lower() for lbl in labels]
    assert "vellum" in llm_out["angles"][0]["query"]

    # Fallback plain string array from LLM is also normalized to [{label, query}]
    clear_angle_cache()

    def _mock_plain_strings(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(["copperplate engraving", "abacus beads"])}}
                ]
            },
        )

    async def _run_plain() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_plain_strings)) as client:
            return await expand_angles(
                [{"text": "ledger", "mode": "pin"}],
                engine,
                count=4,
                allow_llm=True,
                client=client,
            )

    plain_out = asyncio.run(_run_plain())
    assert plain_out["provider"] == "groq"
    assert plain_out["angles"] == [
        {"label": "copperplate engraving", "query": "copperplate engraving"},
        {"label": "abacus beads", "query": "abacus beads"},
    ]

    # Mocked LLM HTTP 500 cleanly falls back to local-categories
    clear_angle_cache()

    def _mock_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    async def _run_error() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_error)) as client:
            return await expand_angles(
                [{"text": "ledger", "mode": "pin"}],
                engine,
                count=4,
                allow_llm=True,
                client=client,
            )

    fb_out = asyncio.run(_run_error())
    assert fb_out["provider"] == "local-categories"
    assert len(fb_out["angles"]) >= 3


def test_availability_normalization_and_mocked_http_with_cache() -> None:
    assert normalize_package_name("Galley Proof!") == "galley-proof"
    assert normalize_package_name("  Vellum__2 ") == "vellum-2"
    assert normalize_package_name("colophon") == "colophon"
    assert normalize_package_name("!!!") == ""

    hits: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        hits.append(url)
        if "pypi.org" in url and "/vellum/" in url:
            return httpx.Response(200, json={"info": {"name": "vellum"}})
        if "npmjs.org" in url and url.endswith("/vellum"):
            return httpx.Response(404)
        if "pypi.org" in url and "/galley-proof/" in url:
            return httpx.Response(404)
        if "npmjs.org" in url and url.endswith("/galley-proof"):
            return httpx.Response(200, json={"name": "galley-proof"})
        return httpx.Response(503)

    checker = AvailabilityChecker(transport=httpx.MockTransport(_handler), ttl_seconds=60.0)
    first = asyncio.run(checker.check(["Vellum", "Galley Proof!", "!!!"]))

    assert first["Vellum"]["slug"] == "vellum"
    assert first["Vellum"]["pypi"] == "taken"
    assert first["Vellum"]["npm"] == "free"
    assert first["Vellum"]["cached"] is False

    assert first["Galley Proof!"]["slug"] == "galley-proof"
    assert first["Galley Proof!"]["pypi"] == "free"
    assert first["Galley Proof!"]["npm"] == "taken"

    assert first["!!!"]["slug"] == ""
    assert first["!!!"]["pypi"] == "unknown"
    assert first["!!!"]["npm"] == "unknown"
    assert len(hits) == 4

    # Repeat call uses TTL cache (zero extra HTTP requests).
    second = asyncio.run(checker.check(["vellum", "Galley Proof!"]))
    assert second["vellum"]["cached"] is True
    assert second["vellum"]["pypi"] == "taken"
    assert second["Galley Proof!"]["cached"] is True
    assert len(hits) == 4

    # Bounded cache evicts oldest slug when max_cache_size is exceeded.
    bounded = AvailabilityChecker(
        transport=httpx.MockTransport(_handler),
        ttl_seconds=60.0,
        max_cache_size=1,
    )
    asyncio.run(bounded.check(["vellum"]))
    asyncio.run(bounded.check(["galley proof"]))
    assert len(bounded._cache) == 1
    assert "galley-proof" in bounded._cache
    assert "vellum" not in bounded._cache


@pytest.mark.skipif(not DEFAULT_MODEL_DIR.exists(), reason="Local BGE ONNX model not cached")
def test_onnx_embedder_real_model_and_lru_cache() -> None:
    emb = OnnxEmbedder()
    assert "input_ids" in emb.input_names
    assert "attention_mask" in emb.input_names

    vecs = emb.embed(["vellum parchment", "bookbinding craft", "quantum plasma"])
    assert vecs.shape == (3, 384)
    assert vecs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert float(vecs[0] @ vecs[1]) > float(vecs[0] @ vecs[2])

    # Cached repeat returns identical vector; empty input returns (0, 384)
    cached = emb.embed(["vellum parchment"])
    np.testing.assert_allclose(cached[0], vecs[0], atol=1e-6)
    empty = emb.embed([])
    assert empty.shape == (0, 384)
