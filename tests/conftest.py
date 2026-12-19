"""Shared synthetic 25-word lexicon fixture and deterministic fake embedder for tests."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from name_explorer.engine import LexiconEngine


def _unit(vals: list[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else arr


class FakeEmbedder:
    """Deterministic 8-D keyword embedder matching the synthetic fixture basis."""

    dim = 8

    # Basis axes:
    # 0: bookbinding/paper craft
    # 1: accounting/ledger
    # 2: typography/letterpress
    # 3: corporate/enterprise
    # 4: botanical/ink/pigment
    # 5: nautical/maritime
    # 6: craft action/verbs
    # 7: tactile/material quality
    _KEYWORD_AXES: dict[str, list[float]] = {
        "book": [1.0, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.2],
        "paper": [1.0, 0.0, 0.1, 0.0, 0.1, 0.0, 0.0, 0.3],
        "vellum": [1.0, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.4],
        "ledger": [0.3, 1.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
        "account": [0.1, 1.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
        "print": [0.4, 0.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.0],
        "type": [0.3, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "letterpress": [0.4, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.2],
        "corporate": [0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "enterprise": [0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "botanical": [0.1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1],
        "ink": [0.2, 0.0, 0.1, 0.0, 1.0, 0.0, 0.0, 0.0],
        "pigment": [0.1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1],
        "nautical": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "maritime": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "sea": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "rigging": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0],
        "wharf": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0],
        "mooring": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0],
        "craft": [0.6, 0.0, 0.3, 0.0, 0.1, 0.0, 0.4, 0.6],
        "stone": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 1.0],
        "tomb": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "masonry": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 1.0],
    }

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str], max_length: int = 64) -> np.ndarray:
        self.calls.append(list(texts))
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = []
        for text in texts:
            low = text.lower()
            acc = np.zeros(self.dim, dtype=np.float32)
            matched = False
            for kw, vec in self._KEYWORD_AXES.items():
                if kw in low:
                    acc += np.asarray(vec, dtype=np.float32)
                    matched = True
            if not matched:
                acc = np.asarray([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)
            rows.append(_unit(acc.tolist()))
        return np.vstack(rows).astype(np.float32)


def build_synthetic_lexicon(data_dir: Path) -> Path:
    """Create a deterministic 25-word lexicon.db + gloss_vecs.npy + word_vecs.npy."""
    data_dir.mkdir(parents=True, exist_ok=True)

    # Each tuple: (id, word, pos, zipf, syllables, gloss, glosses, domain, cats, neighbors, gloss_v, word_v)
    specs: list[dict[str, Any]] = [
        {
            "id": 0,
            "word": "ledger",
            "pos": "noun",
            "zipf": 4.1,
            "syllables": 2,
            "gloss": "A bound book for keeping financial accounts and records.",
            "glosses": [
                "A bound book for keeping financial accounts and records.",
                "A flat horizontal stone slab over a tomb.",
            ],
            "domain": "Accounting",
            "categories": ["Accounting", "Bookbinding", "Record keeping"],
            "neighbors": [1, 2, 16],
            "gloss_v": [0.45, 0.88, 0.10, 0.05, 0.0, 0.0, 0.0, 0.0],
            "word_v": [0.10, 0.99, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 1,
            "word": "printing",
            "pos": "noun",
            "zipf": 4.9,
            "syllables": 2,
            "gloss": "The craft and process of transferring ink onto paper with type.",
            "glosses": ["The craft and process of transferring ink onto paper with type."],
            "domain": "Printing",
            "categories": ["Printing", "Typography"],
            "neighbors": [3, 4, 7, 24],
            "gloss_v": [0.45, 0.05, 0.88, 0.0, 0.10, 0.0, 0.10, 0.0],
            "word_v": [0.10, 0.0, 0.99, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 2,
            "word": "vellum",
            "pos": "noun",
            "zipf": 2.3,
            "syllables": 2,
            "gloss": "Fine translucent parchment prepared from calfskin for manuscripts.",
            "glosses": [
                "Fine translucent parchment prepared from calfskin for manuscripts.",
                "Heavy cream paper resembling parchment.",
            ],
            "domain": "Bookbinding",
            "categories": ["Bookbinding", "Paper", "Craft materials"],
            "neighbors": [0, 5, 6, 16],
            "gloss_v": [0.85, 0.45, 0.20, 0.0, 0.05, 0.0, 0.0, 0.25],
            "word_v": [0.92, 0.10, 0.10, 0.0, 0.0, 0.0, 0.0, 0.35],
        },
        {
            "id": 3,
            "word": "colophon",
            "pos": "noun",
            "zipf": 1.9,
            "syllables": 3,
            "gloss": "A publisher's emblem or inscription at the end of a printed book.",
            "glosses": ["A publisher's emblem or inscription at the end of a printed book."],
            "domain": "Typography",
            "categories": ["Typography", "Bookbinding", "Printing"],
            "neighbors": [1, 4, 7, 24],
            "gloss_v": [0.65, 0.20, 0.72, 0.0, 0.0, 0.0, 0.0, 0.10],
            "word_v": [0.80, 0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 0.50],
        },
        {
            "id": 4,
            "word": "quoin",
            "pos": "noun",
            "zipf": 1.6,
            "syllables": 1,
            "gloss": "An expanding metal wedge used to lock type into a letterpress chase.",
            "glosses": [
                "An expanding metal wedge used to lock type into a letterpress chase.",
                "An external corner stone of a masonry wall.",
            ],
            "domain": "Letterpress",
            "categories": ["Printing", "Typography", "Letterpress"],
            "neighbors": [1, 3, 7, 24],
            "gloss_v": [0.50, 0.15, 0.84, 0.0, 0.0, 0.0, 0.05, 0.15],
            "word_v": [0.60, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.75],
        },
        {
            "id": 5,
            "word": "deckle",
            "pos": "noun",
            "zipf": 1.8,
            "syllables": 2,
            "gloss": "The feathery untrimmed edge of handmade paper formed in a wooden frame.",
            "glosses": ["The feathery untrimmed edge of handmade paper formed in a wooden frame."],
            "domain": "Papermaking",
            "categories": ["Paper", "Bookbinding", "Papermaking"],
            "neighbors": [2, 6],
            "gloss_v": [0.90, 0.20, 0.25, 0.0, 0.05, 0.0, 0.0, 0.30],
            "word_v": [0.85, 0.0, 0.10, 0.0, 0.0, 0.0, 0.0, 0.50],
        },
        {
            "id": 6,
            "word": "buckram",
            "pos": "noun",
            "zipf": 2.1,
            "syllables": 2,
            "gloss": "Stiffened coarse linen cloth used for durable hardcover book bindings.",
            "glosses": ["Stiffened coarse linen cloth used for durable hardcover book bindings."],
            "domain": "Bookbinding",
            "categories": ["Bookbinding", "Textiles", "Craft materials"],
            "neighbors": [2, 5, 22],
            "gloss_v": [0.88, 0.25, 0.20, 0.0, 0.0, 0.0, 0.0, 0.35],
            "word_v": [0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.65],
        },
        {
            "id": 7,
            "word": "galley proof",
            "pos": "noun",
            "zipf": 2.3,
            "syllables": 3,
            "gloss": "A preliminary printed proof pulled from set type for proofreading.",
            "glosses": ["A preliminary printed proof pulled from set type for proofreading."],
            "domain": "Typography",
            "categories": ["Printing", "Typography"],
            "neighbors": [1, 3, 4],
            "gloss_v": [0.45, 0.15, 0.86, 0.0, 0.0, 0.0, 0.10, 0.0],
            "word_v": [0.35, 0.0, 0.40, 0.0, 0.0, 0.0, 0.0, 0.80],
        },
        {
            "id": 8,
            "word": "corporate",
            "pos": "adj",
            "zipf": 5.0,
            "syllables": 3,
            "gloss": "Relating to a large business corporation or commercial enterprise.",
            "glosses": ["Relating to a large business corporation or commercial enterprise."],
            "domain": "Business",
            "categories": ["Business", "Finance"],
            "neighbors": [9, 10],
            "gloss_v": [0.0, 0.25, 0.0, 0.96, 0.0, 0.0, 0.0, 0.0],
            "word_v": [0.0, 0.20, 0.0, 0.98, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 9,
            "word": "enterprise",
            "pos": "noun",
            "zipf": 4.8,
            "syllables": 3,
            "gloss": "A commercial corporate venture or large financial business organization.",
            "glosses": ["A commercial corporate venture or large financial business organization."],
            "domain": "Business",
            "categories": ["Business", "Finance", "Accounting"],
            "neighbors": [8, 10],
            "gloss_v": [0.05, 0.60, 0.0, 0.80, 0.0, 0.0, 0.0, 0.0],
            "word_v": [0.0, 0.35, 0.0, 0.93, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 10,
            "word": "balance sheet",
            "pos": "noun",
            "zipf": 3.6,
            "syllables": 3,
            "gloss": "A corporate financial statement summarizing assets and liabilities.",
            "glosses": ["A corporate financial statement summarizing assets and liabilities."],
            "domain": "Accounting",
            "categories": ["Accounting", "Finance", "Business"],
            "neighbors": [0, 8, 9],
            "gloss_v": [0.05, 0.65, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0],
            "word_v": [0.0, 0.50, 0.0, 0.86, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 11,
            "word": "accountbook",
            "pos": "noun",
            "zipf": 3.1,
            "syllables": 3,
            "gloss": "A record book used to enter credits, debits, and accounts.",
            "glosses": ["A record book used to enter credits, debits, and accounts."],
            "domain": "Accounting",
            "categories": ["Accounting"],
            "neighbors": [],
            "gloss_v": [0.35, 0.92, 0.0, 0.10, 0.0, 0.0, 0.0, 0.0],
            "word_v": [0.12, 0.98, 0.0, 0.08, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 12,
            "word": "journal",
            "pos": "noun",
            "zipf": 5.1,
            "syllables": 2,
            "gloss": "A daily log or record book of transactions and personal entries.",
            "glosses": ["A daily log or record book of transactions and personal entries."],
            "domain": "Accounting",
            "categories": ["Accounting", "Publishing"],
            "neighbors": [],
            "gloss_v": [0.42, 0.89, 0.10, 0.05, 0.0, 0.0, 0.0, 0.0],
            "word_v": [0.14, 0.97, 0.0, 0.08, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 13,
            "word": "printer",
            "pos": "noun",
            "zipf": 4.7,
            "syllables": 2,
            "gloss": "A person or machine that reproduces text and images in ink.",
            "glosses": ["A person or machine that reproduces text and images in ink."],
            "domain": "Printing",
            "categories": ["Printing"],
            "neighbors": [],
            "gloss_v": [0.44, 0.05, 0.89, 0.0, 0.05, 0.0, 0.05, 0.0],
            "word_v": [0.10, 0.0, 0.98, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 14,
            "word": "printed",
            "pos": "adj",
            "zipf": 4.6,
            "syllables": 2,
            "gloss": "Produced on paper using ink and mechanical type.",
            "glosses": ["Produced on paper using ink and mechanical type."],
            "domain": "Printing",
            "categories": ["Printing"],
            "neighbors": [],
            "gloss_v": [0.42, 0.05, 0.88, 0.0, 0.05, 0.0, 0.0, 0.10],
            "word_v": [0.10, 0.0, 0.97, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 15,
            "word": "printshop",
            "pos": "noun",
            "zipf": 2.6,
            "syllables": 2,
            "gloss": "A small workshop equipped with presses for commercial printing.",
            "glosses": ["A small workshop equipped with presses for commercial printing."],
            "domain": "Printing",
            "categories": ["Printing"],
            "neighbors": [],
            "gloss_v": [0.45, 0.05, 0.88, 0.0, 0.0, 0.0, 0.05, 0.05],
            "word_v": [0.12, 0.0, 0.96, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        {
            "id": 16,
            "word": "folio",
            "pos": "noun",
            "zipf": 2.4,
            "syllables": 3,
            "gloss": "A sheet of paper folded once to form two leaves of a ledger or codex.",
            "glosses": ["A sheet of paper folded once to form two leaves of a ledger or codex."],
            "domain": "Bookbinding",
            "categories": ["Bookbinding", "Printing", "Accounting"],
            "neighbors": [0, 2, 3],
            "gloss_v": [0.68, 0.65, 0.30, 0.0, 0.0, 0.0, 0.0, 0.15],
            "word_v": [0.70, 0.25, 0.20, 0.0, 0.0, 0.0, 0.0, 0.62],
        },
        {
            "id": 17,
            "word": "iron gall",
            "pos": "noun",
            "zipf": 1.7,
            "syllables": 3,
            "gloss": "Permanent purple-black ink brewed from oak galls and ferrous sulfate.",
            "glosses": ["Permanent purple-black ink brewed from oak galls and ferrous sulfate."],
            "domain": "Pigments",
            "categories": ["Botany", "Pigments", "Ink"],
            "neighbors": [18],
            "gloss_v": [0.22, 0.05, 0.12, 0.0, 0.96, 0.0, 0.0, 0.10],
            "word_v": [0.10, 0.0, 0.05, 0.0, 0.98, 0.0, 0.0, 0.10],
        },
        {
            "id": 18,
            "word": "oakgall",
            "pos": "noun",
            "zipf": 1.4,
            "syllables": 2,
            "gloss": "A tannin-rich round growth on oak trees harvested for traditional ink.",
            "glosses": ["A tannin-rich round growth on oak trees harvested for traditional ink."],
            "domain": "Botany",
            "categories": ["Botany", "Pigments", "Ink"],
            "neighbors": [17],
            "gloss_v": [0.15, 0.0, 0.05, 0.0, 0.98, 0.0, 0.0, 0.05],
            "word_v": [0.05, 0.0, 0.0, 0.0, 0.99, 0.0, 0.0, 0.05],
        },
        {
            "id": 19,
            "word": "bollard",
            "pos": "noun",
            "zipf": 2.9,
            "syllables": 2,
            "gloss": "A sturdy vertical post on a wharf for securing ship mooring lines.",
            "glosses": ["A sturdy vertical post on a wharf for securing ship mooring lines."],
            "domain": "Nautical",
            "categories": ["Nautical", "Maritime"],
            "neighbors": [20],
            "gloss_v": [0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.10, 0.05],
            "word_v": [0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.0, 0.05],
        },
        {
            "id": 20,
            "word": "belay",
            "pos": "verb",
            "zipf": 2.2,
            "syllables": 2,
            "gloss": "To secure a running nautical rope around a cleat or pin.",
            "glosses": ["To secure a running nautical rope around a cleat or pin."],
            "domain": "Nautical",
            "categories": ["Nautical", "Maritime"],
            "neighbors": [19],
            "gloss_v": [0.0, 0.0, 0.0, 0.0, 0.0, 0.95, 0.30, 0.0],
            "word_v": [0.0, 0.0, 0.0, 0.0, 0.0, 0.94, 0.32, 0.0],
        },
        {
            "id": 21,
            "word": "emboss",
            "pos": "verb",
            "zipf": 3.0,
            "syllables": 2,
            "gloss": "To stamp or raise a relief pattern onto heavy paper or leather.",
            "glosses": ["To stamp or raise a relief pattern onto heavy paper or leather."],
            "domain": "Bookbinding",
            "categories": ["Bookbinding", "Printing"],
            "neighbors": [1, 6],
            "gloss_v": [0.65, 0.05, 0.45, 0.0, 0.0, 0.0, 0.60, 0.10],
            "word_v": [0.40, 0.0, 0.30, 0.0, 0.0, 0.0, 0.85, 0.10],
        },
        {
            "id": 22,
            "word": "burnish",
            "pos": "verb",
            "zipf": 2.8,
            "syllables": 2,
            "gloss": "To polish gilded book edges or metal to a warm sheen by rubbing.",
            "glosses": ["To polish gilded book edges or metal to a warm sheen by rubbing."],
            "domain": "Bookbinding",
            "categories": ["Bookbinding", "Craft materials"],
            "neighbors": [2, 6],
            "gloss_v": [0.60, 0.05, 0.25, 0.0, 0.05, 0.0, 0.72, 0.20],
            "word_v": [0.35, 0.0, 0.10, 0.0, 0.0, 0.0, 0.90, 0.20],
        },
        {
            "id": 23,
            "word": "tactile",
            "pos": "adj",
            "zipf": 3.5,
            "syllables": 2,
            "gloss": "Perceptible by touch; having a distinct physical texture or grain.",
            "glosses": ["Perceptible by touch; having a distinct physical texture or grain."],
            "domain": "Craft materials",
            "categories": ["Craft materials", "Bookbinding"],
            "neighbors": [2, 6],
            "gloss_v": [0.55, 0.05, 0.15, 0.0, 0.0, 0.0, 0.10, 0.82],
            "word_v": [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.96],
        },
        {
            "id": 24,
            "word": "letterpress",
            "pos": "noun",
            "zipf": 2.9,
            "syllables": 3,
            "gloss": "Relief printing where inked metal type presses directly into paper.",
            "glosses": ["Relief printing where inked metal type presses directly into paper."],
            "domain": "Typography",
            "categories": ["Typography", "Printing", "Letterpress"],
            "neighbors": [1, 3, 4],
            "gloss_v": [0.55, 0.05, 0.80, 0.0, 0.05, 0.0, 0.05, 0.20],
            "word_v": [0.40, 0.0, 0.55, 0.0, 0.0, 0.0, 0.0, 0.70],
        },
    ]

    db_path = data_dir / "lexicon.db"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE entries (
            id INTEGER PRIMARY KEY,
            word TEXT NOT NULL,
            word_lower TEXT NOT NULL,
            pos TEXT NOT NULL,
            ngrams INTEGER NOT NULL,
            zipf REAL NOT NULL,
            syllables INTEGER NOT NULL,
            length INTEGER NOT NULL,
            gloss TEXT NOT NULL,
            glosses_json TEXT NOT NULL,
            domain TEXT NOT NULL,
            categories_json TEXT NOT NULL,
            neighbors_json TEXT NOT NULL
        );
        """
    )

    rows = []
    gloss_vecs = []
    word_vecs = []
    for item in specs:
        w = item["word"]
        rows.append(
            (
                item["id"],
                w,
                w.lower(),
                item["pos"],
                len(w.split()),
                item["zipf"],
                item["syllables"],
                len(w),
                item["gloss"],
                json.dumps(item["glosses"]),
                item["domain"],
                json.dumps(item["categories"]),
                json.dumps(item["neighbors"]),
            )
        )
        gloss_vecs.append(_unit(item["gloss_v"]))
        word_vecs.append(_unit(item["word_v"]))

    conn.executemany(
        """
        INSERT INTO entries (
            id, word, word_lower, pos, ngrams, zipf, syllables, length,
            gloss, glosses_json, domain, categories_json, neighbors_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        rows,
    )
    conn.commit()
    conn.close()

    np.save(data_dir / "gloss_vecs.npy", np.vstack(gloss_vecs).astype(np.float32))
    np.save(data_dir / "word_vecs.npy", np.vstack(word_vecs).astype(np.float32))
    (data_dir / "meta.json").write_text(
        json.dumps({"fixture": "synthetic-25", "model": "fake-8d"}),
        encoding="utf-8",
    )
    return data_dir


@pytest.fixture()
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture()
def synthetic_data_dir(tmp_path: Path) -> Path:
    return build_synthetic_lexicon(tmp_path / "lexicon_data")


@pytest.fixture()
def engine(synthetic_data_dir: Path, fake_embedder: FakeEmbedder) -> LexiconEngine:
    return LexiconEngine(synthetic_data_dir, embedder=fake_embedder)
