"""Vectorized Wiktionary semantic search engine with regex pre-filtering and lateral leaps."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import regex as rx

from name_explorer.embedder import Embedder

_ALPHA_RE = re.compile(r"[^a-z]+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")
_JS_REGEX_RE = re.compile(r"^/(.*)/([gimsuy]*)$", re.DOTALL)
_REGEX_MATCH_TIMEOUT_S = 0.02
_REGEX_SCAN_BUDGET_S = 0.5

_GENERIC_CATEGORIES = frozenset(
    {
        "english lemmas",
        "english nouns",
        "english verbs",
        "english adjectives",
        "english adverbs",
        "english terms",
        "english multiword terms",
        "english countable nouns",
        "english uncountable nouns",
        "english entries with incorrect language header",
        "pages with entries",
        "pages with 1 entry",
        "en:all topics",
        "en:fundamental",
        "en:all sets",
    }
)

_DOMAIN_EXCLUDED = frozenset(
    {
        "en",
        "terms",
        "words",
        "english",
        "english lemmas",
        "english nouns",
        "english verbs",
        "english adjectives",
        "english adverbs",
        "english terms",
        "english multiword terms",
        "english countable nouns",
        "english uncountable nouns",
        "english entries with incorrect language header",
        "pages with entries",
        "pages with 1 entry",
        "all topics",
        "fundamental",
        "all sets",
        "business",
        "sciences",
        "natural sciences",
        "physical sciences",
        "human sciences",
        "lifestyle",
        "mathematics",
        "people",
        "society",
        "culture",
        "human",
        "time",
        "language",
        "linguistics",
        "grammar",
        "slang",
        "colloquial",
        "informal",
        "archaic",
        "obsolete",
        "dated",
        "derogatory",
        "vulgar",
        "jargon",
        "idioms",
        "proverbs",
        "abbreviations",
        "acronyms",
        "initialisms",
        "lemmas",
        "nouns",
        "verbs",
        "adjectives",
        "adverbs",
        "misc",
        "other",
        "occupations",
        "collectives",
        "emotions",
        "personality",
        "sex",
        "phonology",
        "etymology",
        "semantics",
        "syntax",
        "morphology",
        "orthography",
        "lexicography",
        "punctuation",
    }
)

_DOMAIN_NORM_RE = re.compile(r"[-_\s]+")

_COMPASS_SPECS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "tactile",
        "Tactile Craft",
        (
            "material",
            "tool",
            "leather",
            "paper",
            "wood",
            "metal",
            "cloth",
            "workshop",
            "handmade",
            "instrument",
        ),
        (
            "corporate",
            "financial",
            "software",
            "digital",
            "abstract",
            "bureaucracy",
            "business",
            "management",
            "system",
            "strategy",
        ),
    ),
    (
        "oldworld",
        "Old-World",
        (
            "antique",
            "medieval",
            "traditional",
            "iron",
            "brass",
            "guild",
            "heirloom",
            "ink",
            "timber",
            "bronze",
        ),
        (
            "digital",
            "electronic",
            "internet",
            "software",
            "app",
            "crypto",
            "virtual",
            "cyber",
            "modern",
        ),
    ),
    (
        "poetic",
        "Poetic",
        (
            "river",
            "moss",
            "ember",
            "feather",
            "dusk",
            "bloom",
            "pebble",
            "reed",
            "mist",
        ),
        (
            "clinical",
            "technical",
            "industrial",
            "corporate",
            "statistical",
            "administrative",
            "legal",
        ),
    ),
    (
        "concrete",
        "Concrete Object",
        (
            "tool",
            "vessel",
            "blade",
            "cloth",
            "stone",
            "frame",
            "instrument",
            "artifact",
        ),
        (
            "process",
            "concept",
            "theory",
            "system",
            "practice",
            "activity",
            "condition",
            "state",
        ),
    ),
)

_POS_ALIASES: dict[str, set[str]] = {
    "noun": {"noun", "n"},
    "verb": {"verb", "v"},
    "adj": {"adj", "adjective", "a"},
    "adjective": {"adj", "adjective", "a"},
    "adv": {"adv", "adverb"},
    "adverb": {"adv", "adverb"},
    "other": {"other", "intj", "prep", "conj", "pron", "det", "num", "name", "proper noun"},
}


def _estimate_syllables(word: str) -> int:
    total = 0
    for token in word.lower().split():
        alpha = _ALPHA_RE.sub("", token)
        if not alpha:
            continue
        groups = _VOWEL_GROUP_RE.findall(alpha)
        count = len(groups)
        if alpha.endswith("e") and count > 1 and not alpha.endswith("le"):
            count -= 1
        total += max(1, count)
    return max(1, total)


def _parse_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        sep = "|" if "|" in text else ","
        return [part.strip() for part in text.split(sep) if part.strip()]
    return []


def _parse_raw_list(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass
        sep = "|" if "|" in text else ","
        return [part.strip() for part in text.split(sep) if part.strip()]
    return []


def _clean_category_label(cat: str) -> str:
    label = cat.strip()
    if label.lower().startswith("en:"):
        label = label[3:].strip()
    return label


def _norm_domain_key(cat: str) -> str:
    cleaned = _clean_category_label(cat).lower()
    return _DOMAIN_NORM_RE.sub(" ", cleaned).strip()


def _display_domain_name(cat: str) -> str:
    cleaned = _clean_category_label(cat)
    return _DOMAIN_NORM_RE.sub(" ", cleaned).strip()


def _l2_normalize_matrix(mat: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    arr = arr / norms
    return np.ascontiguousarray(arr, dtype=np.float32)


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr


def _rarity_from_zipf(zipf: float) -> tuple[int, str]:
    if zipf >= 4.0:
        return 1, "common"
    if zipf >= 2.5:
        return 2, "uncommon"
    return 3, "rare"


def _strip_js_regex(raw: str) -> str:
    """Strip optional JS-style /pattern/flags wrapper (case-insensitive by default)."""
    text = (raw or "").strip()
    if not text:
        return ""
    match = _JS_REGEX_RE.match(text)
    if match:
        return match.group(1)
    return text


def _stem_key(word_lower: str) -> str:
    first = word_lower.split()[0] if word_lower else ""
    alpha = _ALPHA_RE.sub("", first)
    if len(alpha) >= 5:
        return alpha[:5]
    return alpha or first


def _normalize_seeds(seeds: Sequence[Mapping[str, Any] | str] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not seeds:
        return out
    for item in seeds:
        if isinstance(item, str):
            text = item.strip()
            mode = "pin"
            if text.startswith("-") and len(text) > 1:
                text = text[1:].strip()
                mode = "repel"
            if text:
                out.append({"text": text, "mode": mode, "sense_idx": None})
        elif isinstance(item, Mapping):
            text = str(item.get("text", "")).strip()
            mode = str(item.get("mode", "pin")).strip().lower()
            if mode not in ("pin", "focus", "repel"):
                mode = "pin"
            raw_sense = item.get("sense_idx")
            sense_idx: int | None = None
            if raw_sense is not None and raw_sense != "":
                try:
                    sense_idx = max(0, int(raw_sense))
                except (TypeError, ValueError):
                    sense_idx = None
            if text:
                out.append({"text": text, "mode": mode, "sense_idx": sense_idx})
    return out


class LexiconEngine:
    """In-memory semantic lexicon search engine over Wiktionary + BGE vectors."""

    def __init__(self, data_dir: Path | str, embedder: Embedder | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.embedder = embedder

        db_path = self.data_dir / "lexicon.db"
        gloss_path = self.data_dir / "gloss_vecs.npy"
        word_path = self.data_dir / "word_vecs.npy"

        if not db_path.exists():
            raise FileNotFoundError(f"lexicon.db not found in {self.data_dir}")
        if not gloss_path.exists():
            raise FileNotFoundError(f"gloss_vecs.npy not found in {self.data_dir}")

        self.meta: dict[str, str] = {}
        meta_json_path = self.data_dir / "meta.json"
        if meta_json_path.is_file():
            try:
                loaded_meta = json.loads(meta_json_path.read_text(encoding="utf-8"))
                if isinstance(loaded_meta, dict):
                    self.meta.update({str(k): v for k, v in loaded_meta.items()})
            except (OSError, json.JSONDecodeError):
                pass
        self._load_sqlite(db_path)

        raw_gloss = np.load(gloss_path)
        if len(raw_gloss) != len(self.ids):
            raise ValueError(
                f"gloss_vecs row count ({len(raw_gloss)}) does not match lexicon.db ({len(self.ids)})"
            )
        self.gloss_vecs: np.ndarray = _l2_normalize_matrix(raw_gloss)
        self.dim: int = int(self.gloss_vecs.shape[1]) if self.gloss_vecs.ndim == 2 else 0

        if word_path.exists():
            raw_word = np.load(word_path)
            if len(raw_word) != len(self.ids):
                raise ValueError(
                    f"word_vecs row count ({len(raw_word)}) does not match lexicon.db ({len(self.ids)})"
                )
            self.word_vecs: np.ndarray = _l2_normalize_matrix(raw_word)
            self.has_word_vecs: bool = True
        else:
            self.word_vecs = self.gloss_vecs
            self.has_word_vecs = False

        self._build_compass_axes()
        self._build_domain_centroids()
        self._build_sym_graph()

    def _build_compass_axes(self) -> None:
        """Precompute leak-free in-lexicon anchor-averaged compass unit vectors."""
        self.compass_vecs: dict[str, np.ndarray] = {}
        self.compass_axes: list[dict[str, str]] = []
        if self.dim <= 0 or len(self.ids) == 0:
            return

        for cid, label, pos_words, neg_words in _COMPASS_SPECS:
            pos_vecs = [
                self.gloss_vecs[self.id_to_idx[wid]]
                for w in pos_words
                if (wid := self.word_to_id.get(w)) is not None
            ]
            neg_vecs = [
                self.gloss_vecs[self.id_to_idx[wid]]
                for w in neg_words
                if (wid := self.word_to_id.get(w)) is not None
            ]
            if not pos_vecs and not neg_vecs:
                continue

            if pos_vecs and neg_vecs:
                pos_mean = np.vstack(pos_vecs).mean(axis=0)
                neg_mean = np.vstack(neg_vecs).mean(axis=0)
                raw = pos_mean - neg_mean
            elif pos_vecs:
                raw = np.vstack(pos_vecs).mean(axis=0)
            else:
                raw = -np.vstack(neg_vecs).mean(axis=0)

            norm = float(np.linalg.norm(raw))
            if norm > 1e-12:
                self.compass_vecs[cid] = (raw / norm).astype(np.float32, copy=False)
                self.compass_axes.append({"id": cid, "label": label})

    def _build_domain_centroids(self) -> None:
        """Build L2-normalized centroid vectors for clean Wiktionary domain categories."""
        n = len(self.ids)
        buckets: dict[str, list[int]] = {}
        display_names: dict[str, str] = {}

        for idx in range(n):
            seen_for_entry: set[str] = set()
            tags: list[str] = list(self.categories[idx])
            if self.domain[idx]:
                tags.append(self.domain[idx])
            for raw_tag in tags:
                dk = _norm_domain_key(raw_tag)
                if not dk or dk in seen_for_entry:
                    continue
                seen_for_entry.add(dk)
                buckets.setdefault(dk, []).append(idx)
                if dk not in display_names:
                    display_names[dk] = _display_domain_name(raw_tag)

        self._domain_to_indices: dict[str, np.ndarray] = {
            dk: np.asarray(idxs, dtype=np.int32) for dk, idxs in buckets.items()
        }

        min_count = 2 if n < 500 else 15
        max_count = 1500

        dom_keys: list[str] = []
        dom_names: list[str] = []
        dom_counts: list[int] = []
        dom_vecs: list[np.ndarray] = []

        if self.dim > 0:
            for dk, arr in self._domain_to_indices.items():
                cnt = int(len(arr))
                if cnt < min_count or cnt > max_count:
                    continue
                if dk in _DOMAIN_EXCLUDED or len(dk) < 2:
                    continue
                centroid = _l2_normalize_vec(self.gloss_vecs[arr].mean(axis=0))
                if float(np.linalg.norm(centroid)) <= 1e-12:
                    continue
                dom_keys.append(dk)
                dom_names.append(display_names.get(dk, dk))
                dom_counts.append(cnt)
                dom_vecs.append(centroid)

        self._domain_keys: list[str] = dom_keys
        self._domain_names: list[str] = dom_names
        self._domain_counts: np.ndarray = np.asarray(dom_counts, dtype=np.int32)
        self._domain_key_to_idx: dict[str, int] = {k: i for i, k in enumerate(dom_keys)}
        if dom_vecs:
            self.domain_centroids: np.ndarray = np.ascontiguousarray(
                np.vstack(dom_vecs), dtype=np.float32
            )
        else:
            self.domain_centroids = np.zeros((0, self.dim), dtype=np.float32)

    def _build_sym_graph(self) -> None:
        """Build symmetrized CSR adjacency with smoothed (deg + 15)^(-0.5) edge weights."""
        n = len(self.ids)
        if n == 0:
            self._graph_indptr = np.zeros(1, dtype=np.int32)
            self._graph_indices = np.zeros(0, dtype=np.int32)
            self._graph_weights = np.zeros(0, dtype=np.float32)
            return

        counts = np.fromiter((len(nb) for nb in self.neighbors), dtype=np.int32, count=n)
        total_dir = int(counts.sum())
        if total_dir == 0:
            self._graph_indptr = np.zeros(n + 1, dtype=np.int32)
            self._graph_indices = np.zeros(0, dtype=np.int32)
            self._graph_weights = np.zeros(0, dtype=np.float32)
            return

        src = np.repeat(np.arange(n, dtype=np.int32), counts)
        dst = np.fromiter(
            (v for nb in self.neighbors for v in nb),
            dtype=np.int32,
            count=total_dir,
        )

        all_u = np.concatenate((src, dst))
        all_v = np.concatenate((dst, src))
        n64 = np.int64(n)
        unique_keys = np.unique(all_u.astype(np.int64) * n64 + all_v.astype(np.int64))
        u = (unique_keys // n64).astype(np.int32)
        v = (unique_keys % n64).astype(np.int32)

        deg = np.bincount(u, minlength=n).astype(np.int32)
        indptr = np.empty(n + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(deg, out=indptr[1:])

        inv_sqrt_deg = (deg.astype(np.float32) + 15.0) ** -0.5
        weights = (inv_sqrt_deg[u] * inv_sqrt_deg[v]).astype(np.float32, copy=False)

        self._graph_indptr = indptr
        self._graph_indices = v
        self._graph_weights = weights

    def _run_ppr(
        self,
        seed_indices: Sequence[int],
        seed_weights: Sequence[float],
        top_k: int = 600,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run a fast 2-step smoothed bidirectional PPR walk with top_k frontier."""
        n = len(self.ids)
        is_sym_neighbor = np.zeros(n, dtype=bool)
        if not seed_indices or len(self._graph_indices) == 0:
            return np.zeros(n, dtype=np.float32), is_sym_neighbor

        indptr = self._graph_indptr
        indices = self._graph_indices
        weights = self._graph_weights

        w_arr = np.asarray(seed_weights, dtype=np.float32)
        w_sum = float(w_arr.sum())
        if w_sum > 1e-12:
            w_arr = w_arr / w_sum
        else:
            w_arr = np.full(len(seed_indices), 1.0 / len(seed_indices), dtype=np.float32)

        step1 = np.zeros(n, dtype=np.float32)
        for s_idx, sw in zip(seed_indices, w_arr):
            start = int(indptr[s_idx])
            end = int(indptr[s_idx + 1])
            if start < end:
                nbrs = indices[start:end]
                is_sym_neighbor[nbrs] = True
                step1[nbrs] += float(sw) * weights[start:end]

        nz = np.flatnonzero(step1)
        if len(nz) == 0:
            return np.zeros(n, dtype=np.float32), is_sym_neighbor

        if len(nz) > top_k:
            top_pos = np.argpartition(-step1[nz], top_k - 1)[:top_k]
            frontier_nodes = nz[top_pos]
        else:
            frontier_nodes = nz
        frontier_scores = step1[frontier_nodes]

        starts = indptr[frontier_nodes]
        ends = indptr[frontier_nodes + 1]
        lens = ends - starts
        total_edges = int(lens.sum())

        if total_edges > 0:
            cum_lens = np.cumsum(lens)
            seg_starts = cum_lens - lens
            edge_pos = (
                np.arange(total_edges, dtype=np.int32)
                - np.repeat(seg_starts, lens)
                + np.repeat(starts, lens)
            )
            dst_nodes = indices[edge_pos]
            edge_vals = weights[edge_pos] * np.repeat(frontier_scores, lens)
            step2 = np.bincount(dst_nodes, weights=edge_vals, minlength=n).astype(
                np.float32, copy=False
            )
            raw_ppr = step1 + 0.65 * step2
        else:
            raw_ppr = step1

        for s_idx in seed_indices:
            raw_ppr[s_idx] = 0.0

        max_val = float(raw_ppr.max())
        if max_val <= 1e-12:
            return np.zeros(n, dtype=np.float32), is_sym_neighbor

        ppr_scores = (
            np.log1p(20.0 * (raw_ppr / max_val)) / np.float32(np.log1p(20.0))
        ).astype(np.float32, copy=False)
        return ppr_scores, is_sym_neighbor

    def _load_sqlite(self, db_path: Path) -> None:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            tables = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            if "meta" in tables:
                try:
                    for k, v in conn.execute("SELECT key, value FROM meta").fetchall():
                        self.meta[str(k)] = str(v)
                except sqlite3.OperationalError:
                    pass

            main_table = None
            for candidate in ("entries", "words", "lexicon"):
                if candidate in tables:
                    main_table = candidate
                    break
            if main_table is None:
                non_meta = [t for t in tables if t not in ("meta", "edges", "neighbors")]
                if not non_meta:
                    raise ValueError(f"No entries table found in {db_path}")
                main_table = non_meta[0]

            cols = {
                row[1] for row in conn.execute(f"PRAGMA table_info({main_table})").fetchall()
            }
            order_clause = "ORDER BY id ASC" if "id" in cols else "ORDER BY rowid ASC"
            select_id = "id" if "id" in cols else "rowid AS id"
            select_cols = [select_id]
            for col in (
                "word",
                "word_lower",
                "pos",
                "ngrams",
                "zipf",
                "syllables",
                "length",
                "gloss",
                "glosses",
                "glosses_json",
                "domain",
                "categories",
                "categories_json",
                "neighbors",
                "neighbors_json",
            ):
                if col in cols:
                    select_cols.append(col)

            glosses_col = (
                "glosses_json"
                if "glosses_json" in cols
                else ("glosses" if "glosses" in cols else None)
            )
            categories_col = (
                "categories_json"
                if "categories_json" in cols
                else ("categories" if "categories" in cols else None)
            )
            neighbors_col = (
                "neighbors_json"
                if "neighbors_json" in cols
                else ("neighbors" if "neighbors" in cols else None)
            )

            rows = conn.execute(
                f"SELECT {', '.join(select_cols)} FROM {main_table} {order_clause}"
            ).fetchall()

            n = len(rows)
            ids_list: list[int] = []
            words: list[str] = []
            words_lower: list[str] = []
            pos_list: list[str] = []
            ngrams_list: list[int] = []
            zipf_list: list[float] = []
            syllables_list: list[int] = []
            length_list: list[int] = []
            gloss_list: list[str] = []
            glosses_list: list[list[str]] = []
            domain_list: list[str] = []
            categories_list: list[list[str]] = []
            raw_neighbors: list[list[Any]] = []

            word_to_id: dict[str, int] = {}
            id_to_idx: dict[int, int] = {}
            word_lower_to_indices: dict[str, list[int]] = {}
            prefix5_to_indices: dict[str, list[int]] = {}
            prefix4_to_indices: dict[str, list[int]] = {}
            cat_buckets: dict[str, list[int]] = {}

            for idx, row in enumerate(rows):
                entry_id = int(row["id"])
                word = str(row["word"]).strip()
                word_l = (
                    str(row["word_lower"]).strip().lower()
                    if "word_lower" in cols and row["word_lower"] is not None
                    else word.lower()
                )
                pos_val = (
                    str(row["pos"]).strip().lower()
                    if "pos" in cols and row["pos"] is not None
                    else "noun"
                )
                ngrams_val = (
                    int(row["ngrams"])
                    if "ngrams" in cols and row["ngrams"] is not None
                    else max(1, len(word.split()))
                )
                zipf_val = (
                    float(row["zipf"])
                    if "zipf" in cols and row["zipf"] is not None
                    else 2.0
                )
                syll_val = (
                    int(row["syllables"])
                    if "syllables" in cols and row["syllables"] is not None
                    else _estimate_syllables(word)
                )
                len_val = (
                    int(row["length"])
                    if "length" in cols and row["length"] is not None
                    else len(word)
                )
                gloss_val = (
                    str(row["gloss"]).strip()
                    if "gloss" in cols and row["gloss"] is not None
                    else ""
                )
                glosses_val = (
                    _parse_str_list(row[glosses_col])
                    if glosses_col is not None and row[glosses_col] is not None
                    else ([gloss_val] if gloss_val else [])
                )
                if not gloss_val and glosses_val:
                    gloss_val = glosses_val[0]
                elif gloss_val and not glosses_val:
                    glosses_val = [gloss_val]

                cats_val = (
                    [_clean_category_label(c) for c in _parse_str_list(row[categories_col])]
                    if categories_col is not None
                    else []
                )
                cats_val = [c for c in cats_val if c]

                domain_val = (
                    str(row["domain"]).strip()
                    if "domain" in cols and row["domain"] is not None
                    else ""
                )
                if not domain_val and cats_val:
                    domain_val = cats_val[0]

                nb_raw = _parse_raw_list(row[neighbors_col]) if neighbors_col is not None else []

                ids_list.append(entry_id)
                words.append(word)
                words_lower.append(word_l)
                pos_list.append(pos_val)
                ngrams_list.append(ngrams_val)
                zipf_list.append(zipf_val)
                syllables_list.append(syll_val)
                length_list.append(len_val)
                gloss_list.append(gloss_val)
                glosses_list.append(glosses_val)
                domain_list.append(domain_val)
                categories_list.append(cats_val)
                raw_neighbors.append(nb_raw)

                id_to_idx[entry_id] = idx
                word_to_id.setdefault(word_l, entry_id)
                word_lower_to_indices.setdefault(word_l, []).append(idx)

                if len(word_l) >= 5:
                    prefix5_to_indices.setdefault(word_l[:5], []).append(idx)
                if len(word_l) >= 4:
                    prefix4_to_indices.setdefault(word_l[:4], []).append(idx)

                for cat in cats_val:
                    cat_key = cat.lower()
                    cat_buckets.setdefault(cat_key, []).append(idx)

            # Resolve neighbors to internal row indices (supports int IDs or word strings).
            neighbors_idx: list[list[int]] = [[] for _ in range(n)]
            for idx, nb_raw in enumerate(raw_neighbors):
                seen: set[int] = set()
                resolved: list[int] = []
                for item in nb_raw:
                    target_idx: int | None = None
                    if isinstance(item, (int, np.integer)):
                        target_idx = id_to_idx.get(int(item))
                    elif isinstance(item, str):
                        s = item.strip()
                        if s.isdigit():
                            target_idx = id_to_idx.get(int(s))
                        if target_idx is None:
                            wid = word_to_id.get(s.lower())
                            if wid is not None:
                                target_idx = id_to_idx.get(wid)
                    if target_idx is not None and target_idx != idx and target_idx not in seen:
                        seen.add(target_idx)
                        resolved.append(target_idx)
                neighbors_idx[idx] = resolved

            # Optional edges table fallback if neighbors column was absent.
            if neighbors_col is None and "edges" in tables:
                try:
                    edge_rows = conn.execute("SELECT src_id, dst_id FROM edges").fetchall()
                    for src_id, dst_id in edge_rows:
                        s_idx = id_to_idx.get(int(src_id))
                        d_idx = id_to_idx.get(int(dst_id))
                        if s_idx is not None and d_idx is not None and s_idx != d_idx:
                            if d_idx not in neighbors_idx[s_idx]:
                                neighbors_idx[s_idx].append(d_idx)
                except sqlite3.OperationalError:
                    pass

            self.ids = np.asarray(ids_list, dtype=np.int64)
            self.words = words
            self.words_lower = words_lower
            self.pos = pos_list
            self.ngrams = np.asarray(ngrams_list, dtype=np.int32)
            self.zipf = np.asarray(zipf_list, dtype=np.float32)
            self.syllables = np.asarray(syllables_list, dtype=np.int32)
            self.length = np.asarray(length_list, dtype=np.int32)
            self.gloss = gloss_list
            self.glosses = glosses_list
            self.domain = domain_list
            self.categories = categories_list
            self.neighbors = neighbors_idx

            self.word_to_id = word_to_id
            self.id_to_idx = id_to_idx
            self._word_lower_to_indices = word_lower_to_indices
            self._prefix5_to_indices = prefix5_to_indices
            self._prefix4_to_indices = prefix4_to_indices

            self.cat_to_indices: dict[str, np.ndarray] = {
                k: np.asarray(v, dtype=np.int32) for k, v in cat_buckets.items()
            }
            self._generic_cats: set[str] = set(_GENERIC_CATEGORIES)
            for cat_key, arr in self.cat_to_indices.items():
                if len(arr) > 2000:
                    self._generic_cats.add(cat_key)

            self._pos_counts = dict(Counter(self.pos))
            self._ngram_counts = {
                int(k): int(v) for k, v in Counter(self.ngrams.tolist()).items()
            }
            self._domains_count = len({d.lower() for d in self.domain if d})
        finally:
            conn.close()

    def stats(self) -> dict[str, Any]:
        return {
            "count": len(self.ids),
            "total_entries": len(self.ids),
            "domains_count": self._domains_count,
            "domain_centroids_count": len(self._domain_keys),
            "dim": self.dim,
            "has_word_vecs": self.has_word_vecs,
            "embedder_ready": self.embedder is not None,
            "compass_axes": [dict(a) for a in self.compass_axes],
            "pos_counts": dict(self._pos_counts),
            "ngram_counts": dict(self._ngram_counts),
            "category_count": len(self.cat_to_indices),
            "meta": dict(self.meta),
        }

    def _resolve_seed_vector(
        self,
        text: str,
        sense_idx: int | None = None,
        *,
        use_clean_sense: bool = False,
    ) -> tuple[np.ndarray | None, np.ndarray | None, int | None]:
        """Return (gloss_vec, word_vec, lexicon_idx_or_None) for a seed string."""
        norm = text.strip().lower()
        wid = self.word_to_id.get(norm)
        if wid is not None:
            idx = self.id_to_idx[wid]
            if (use_clean_sense or sense_idx is not None) and self.embedder is not None and self.glosses[idx]:
                senses = self.glosses[idx]
                s_idx = 0 if sense_idx is None else max(0, min(len(senses) - 1, sense_idx))
                gloss_text = senses[s_idx]
                g_vec = _l2_normalize_vec(self.embedder.embed([gloss_text], max_length=64)[0])
                return g_vec, self.word_vecs[idx], idx
            return self.gloss_vecs[idx], self.word_vecs[idx], idx

        if self.embedder is None:
            return None, None, None
        vec = _l2_normalize_vec(self.embedder.embed([text], max_length=64)[0])
        return vec, vec, None

    def _build_angle_representations(
        self,
        angles: Sequence[str | Mapping[str, Any]],
        pos_seed_ids: set[int],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Build per-angle centroid vectors and unique in-vocab anchor vectors."""
        parsed: list[tuple[str, str, str]] = []
        for item in angles:
            if isinstance(item, Mapping):
                label = str(item.get("label", "") or "").strip()
                query = str(item.get("query", "") or "").strip()
                if not label and not query:
                    continue
                if label and query and label.lower() != query.lower():
                    embed_text = f"{label}: {query}"
                else:
                    embed_text = label or query
                parsed.append((label or query, query or label, embed_text))
            elif isinstance(item, str):
                s = item.strip()
                if s:
                    parsed.append((s, s, s))

        if not parsed:
            return None, None

        embed_texts = [p[2] for p in parsed]
        phrase_vecs: np.ndarray | None = None
        if self.embedder is not None:
            phrase_vecs = _l2_normalize_matrix(self.embedder.embed(embed_texts))

        angle_centroids: list[np.ndarray] = []
        global_anchor_indices: set[int] = set()
        global_anchors: list[np.ndarray] = []

        for i, (label, query, _embed_text) in enumerate(parsed):
            per_angle_seen: set[int] = set()
            per_angle_anchors: list[np.ndarray] = []

            for raw_term in re.split(r"[,;]+", query):
                term = raw_term.strip().strip("\"'().").lower()
                if not term:
                    continue
                wid = self.word_to_id.get(term)
                if wid is None and term.endswith("s"):
                    wid = self.word_to_id.get(term.rstrip("s"))
                if wid is None or wid in pos_seed_ids:
                    continue
                row_idx = self.id_to_idx.get(wid)
                if row_idx is None:
                    continue
                if row_idx not in per_angle_seen:
                    per_angle_seen.add(row_idx)
                    per_angle_anchors.append(self.gloss_vecs[row_idx])
                if row_idx not in global_anchor_indices:
                    global_anchor_indices.add(row_idx)
                    global_anchors.append(self.gloss_vecs[row_idx])

            p_vec: np.ndarray | None = None
            if phrase_vecs is not None:
                p_vec = phrase_vecs[i]
            else:
                wid = self.word_to_id.get(label.lower())
                if wid is not None and wid not in pos_seed_ids:
                    r_idx = self.id_to_idx.get(wid)
                    if r_idx is not None:
                        p_vec = self.gloss_vecs[r_idx]

            if p_vec is not None and per_angle_anchors:
                anc_mean = np.vstack(per_angle_anchors).mean(axis=0)
                centroid = _l2_normalize_vec(0.5 * p_vec + 0.5 * anc_mean)
                angle_centroids.append(centroid)
            elif p_vec is not None:
                angle_centroids.append(p_vec)
            elif per_angle_anchors:
                angle_centroids.append(_l2_normalize_vec(np.vstack(per_angle_anchors).mean(axis=0)))

        angle_mat = (
            np.vstack(angle_centroids).astype(np.float32, copy=False) if angle_centroids else None
        )
        anchor_mat = (
            np.vstack(global_anchors).astype(np.float32, copy=False) if global_anchors else None
        )
        return angle_mat, anchor_mat

    def _build_pos_mask(self, pos_filters: Sequence[str]) -> np.ndarray:
        n = len(self.ids)
        allowed_pos: set[str] = set()
        include_phrases = False
        for tag in pos_filters:
            t = str(tag).strip().lower()
            if not t:
                continue
            if t in ("phrase", "phrases"):
                include_phrases = True
            else:
                allowed_pos.update(_POS_ALIASES.get(t, {t}))

        mask = np.zeros(n, dtype=bool)
        if allowed_pos:
            mask |= np.fromiter((p in allowed_pos for p in self.pos), dtype=bool, count=n)
        if include_phrases:
            mask |= (self.ngrams >= 2) | np.fromiter(
                (p == "phrase" for p in self.pos), dtype=bool, count=n
            )
        return mask

    def _diverse_window(
        self,
        scores: np.ndarray,
        cand_idx: np.ndarray,
        offset: int,
        limit: int,
        cooldown: int = 5,
    ) -> list[int]:
        """Deterministically rank candidates with lightweight stem-diversity deferral.

        Returns positions into `cand_idx` for slice `[offset : offset + limit]`.
        The emitted prefix is invariant to `offset` and `limit`, so pagination
        never duplicates or drops items across pages.
        """
        m = len(cand_idx)
        needed = offset + limit
        if m == 0 or needed <= 0:
            return []

        sort_keys = -scores.astype(np.float64) + cand_idx.astype(np.float64) * 1e-14

        def _order_top(k: int) -> np.ndarray:
            if k >= m:
                return np.argsort(sort_keys)
            part = np.argpartition(sort_keys, k - 1)[:k]
            return part[np.argsort(sort_keys[part])]

        k = min(m, max(needed + 192, needed * 2))
        order = _order_top(k)
        full_sorted = k >= m

        emitted: list[int] = []
        deferred: deque[tuple[int, str]] = deque()
        recent_stems: deque[str] = deque(maxlen=cooldown)
        cursor = 0

        while len(emitted) < needed:
            # First try to release the oldest deferred item whose stem has cooled down.
            if deferred:
                d_pos, d_stem = deferred[0]
                if d_stem not in recent_stems:
                    deferred.popleft()
                    emitted.append(d_pos)
                    recent_stems.append(d_stem)
                    continue

            if cursor >= len(order):
                if not full_sorted:
                    order = _order_top(m)
                    full_sorted = True
                    continue
                # Full ranking exhausted: drain deferred items in score order.
                if deferred:
                    d_pos, d_stem = deferred.popleft()
                    emitted.append(d_pos)
                    recent_stems.append(d_stem)
                    continue
                break

            pos_i = int(order[cursor])
            cursor += 1
            stem = _stem_key(self.words_lower[int(cand_idx[pos_i])])
            if stem in recent_stems:
                deferred.append((pos_i, stem))
            else:
                emitted.append(pos_i)
                recent_stems.append(stem)

        return emitted[offset : offset + limit]

    def search(
        self,
        seeds: Sequence[Mapping[str, Any] | str] | None = None,
        angles: Sequence[str | Mapping[str, Any]] | None = None,
        domains: Sequence[str] | None = None,
        steer_toward: str = "",
        steer_away: str = "",
        compass: str | None = None,
        compass_strength: float = 0.55,
        regex: str = "",
        obscurity: float = 0.5,
        lateral: float = 0.5,
        pos: Sequence[str] | None = None,
        ngrams: Sequence[int] | None = None,
        blend: str = "centroid",
        exclude_ids: Sequence[int] | None = None,
        offset: int = 0,
        limit: int = 60,
    ) -> dict[str, Any]:
        """Execute exact regex/metadata pre-filtered semantic search."""
        t0 = time.perf_counter()

        offset = max(0, int(offset))
        limit = max(1, min(500, int(limit)))
        obscurity_f = float(np.clip(obscurity, 0.0, 1.0))
        lateral_f = float(np.clip(lateral, 0.0, 1.0))
        compass_alpha = float(np.clip(compass_strength, 0.0, 0.70))
        blend_mode = "any" if str(blend).strip().lower() == "any" else "centroid"

        steer_toward_clean = (steer_toward or "").strip()[:200]
        steer_away_clean = (steer_away or "").strip()[:200]
        compass_key = (compass or "").strip().lower()
        compass_vec = self.compass_vecs.get(compass_key) if compass_key else None
        compass_active = compass_vec is not None and compass_alpha > 0.0

        norm_seeds = _normalize_seeds(seeds)
        pos_seeds = [s for s in norm_seeds if s["mode"] != "repel"]
        repel_seeds = [s for s in norm_seeds if s["mode"] == "repel"]

        # Build focus_senses payload for the focused seed (or first positive seed)
        focus_senses: dict[str, Any] | None = None
        if pos_seeds:
            focus_target = next((s for s in pos_seeds if s["mode"] == "focus"), pos_seeds[0])
            f_wid = self.word_to_id.get(focus_target["text"].lower())
            if f_wid is not None:
                f_idx = self.id_to_idx[f_wid]
                senses_list = list(self.glosses[f_idx])
                raw_sel = focus_target.get("sense_idx")
                if raw_sel is None or not senses_list:
                    sel = 0
                else:
                    sel = max(0, min(len(senses_list) - 1, int(raw_sel)))
                focus_senses = {
                    "word": self.words[f_idx],
                    "selected": sel,
                    "senses": senses_list,
                }

        n = len(self.ids)
        mask = np.ones(n, dtype=bool)

        # 1. POS filter (and allow generic pos=="phrase" entries when multi-word ngrams are requested)
        valid_ngrams = [int(x) for x in ngrams] if ngrams else []
        if pos:
            clean_pos = [str(p).strip() for p in pos if str(p).strip()]
            if clean_pos:
                pos_mask = self._build_pos_mask(clean_pos)
                if any(g >= 2 for g in valid_ngrams):
                    pos_mask |= np.fromiter((p == "phrase" for p in self.pos), dtype=bool, count=n)
                mask &= pos_mask

        # 2. N-grams filter
        if valid_ngrams:
            mask &= np.isin(self.ngrams, valid_ngrams)

        # 3. Exclude explicit IDs
        if exclude_ids:
            for eid in exclude_ids:
                e_idx = self.id_to_idx.get(int(eid))
                if e_idx is not None:
                    mask[e_idx] = False

        # 4. Exclude exact positive/negative seed words so neighbors are surfaced
        for s in norm_seeds:
            for s_idx in self._word_lower_to_indices.get(s["text"].lower(), ()):
                mask[s_idx] = False

        # 5. Exact regex pre-filter with ReDoS timeout and scan budget
        regex_text = _strip_js_regex(regex)
        if regex_text:
            try:
                pattern = rx.compile(regex_text, rx.IGNORECASE)
            except (rx.error, re.error) as exc:
                return {
                    "total_matching": 0,
                    "offset": offset,
                    "limit": limit,
                    "has_more": False,
                    "regex_error": str(exc),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "focus_senses": focus_senses,
                    "suggested_domains": [],
                    "items": [],
                }
            active_indices = np.flatnonzero(mask)
            words_ref = self.words
            matched_indices: list[int] = []
            deadline = time.perf_counter() + _REGEX_SCAN_BUDGET_S
            try:
                for step, idx_val in enumerate(active_indices):
                    if (step & 255) == 0 and time.perf_counter() > deadline:
                        raise TimeoutError("regex scan budget exceeded")
                    i = int(idx_val)
                    if pattern.search(words_ref[i], timeout=_REGEX_MATCH_TIMEOUT_S):
                        matched_indices.append(i)
            except TimeoutError:
                return {
                    "total_matching": 0,
                    "offset": offset,
                    "limit": limit,
                    "has_more": False,
                    "regex_error": "Regex timed out (try a simpler pattern)",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "focus_senses": focus_senses,
                    "suggested_domains": [],
                    "items": [],
                }
            cand_idx = np.asarray(matched_indices, dtype=np.int32)
        else:
            cand_idx = np.flatnonzero(mask).astype(np.int32, copy=False)

        total_matching = int(len(cand_idx))
        if total_matching == 0:
            return {
                "total_matching": 0,
                "offset": offset,
                "limit": limit,
                "has_more": False,
                "regex_error": None,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "focus_senses": focus_senses,
                "suggested_domains": [],
                "items": [],
            }

        m = total_matching
        use_full_mat = n > 500 and m > (n // 2)
        cand_gloss: np.ndarray | None = None if use_full_mat else self.gloss_vecs[cand_idx]

        def _dot_gloss(rhs: np.ndarray) -> np.ndarray:
            if cand_gloss is not None:
                return cand_gloss @ rhs
            return (self.gloss_vecs @ rhs)[cand_idx]

        # Resolve positive seed vectors (using clean sense gloss embedding when embedder is present)
        pos_gloss_list: list[np.ndarray] = []
        pos_word_list: list[np.ndarray] = []
        pos_weights_list: list[float] = []
        pos_lex_indices: list[int] = []
        pos_lex_weights: list[float] = []
        pos_seed_lowers: list[str] = []

        for s in pos_seeds:
            g_vec, w_vec, lex_idx = self._resolve_seed_vector(
                s["text"],
                sense_idx=s.get("sense_idx"),
                use_clean_sense=True,
            )
            if g_vec is not None and w_vec is not None:
                w_val = 1.35 if s["mode"] == "focus" else 1.0
                pos_gloss_list.append(g_vec)
                pos_word_list.append(w_vec)
                pos_weights_list.append(w_val)
                pos_seed_lowers.append(s["text"].lower())
                if lex_idx is not None:
                    pos_lex_indices.append(lex_idx)
                    pos_lex_weights.append(w_val)

        # Typed "This Way, Not That Way" direction vector
        dir_vec: np.ndarray | None = None
        if (steer_toward_clean or steer_away_clean) and self.embedder is not None:
            if steer_toward_clean and steer_away_clean:
                vecs = self.embedder.embed([steer_toward_clean, steer_away_clean], max_length=64)
                raw_dir = _l2_normalize_vec(vecs[0]) - _l2_normalize_vec(vecs[1])
            elif steer_toward_clean:
                raw_dir = self.embedder.embed([steer_toward_clean], max_length=64)[0]
            else:
                raw_dir = -self.embedder.embed([steer_away_clean], max_length=64)[0]
            if float(np.linalg.norm(raw_dir)) > 1e-12:
                dir_vec = _l2_normalize_vec(raw_dir)

        # Positive gloss_sim (steered by direction + compass) & synonym-centroid deflation (c_syn)
        pos_seed_ids = {int(self.ids[idx]) for idx in pos_lex_indices}
        syn_axis = np.zeros(m, dtype=np.float32)
        q_for_domains: np.ndarray | None = None

        if pos_gloss_list:
            pos_gloss_mat = np.vstack(pos_gloss_list).astype(np.float32, copy=False)
            pos_weights = np.asarray(pos_weights_list, dtype=np.float32)
            base_centroid = _l2_normalize_vec((pos_weights[:, None] * pos_gloss_mat).sum(axis=0))

            if blend_mode == "any":
                steered_mat = pos_gloss_mat
                if dir_vec is not None:
                    steered_mat = _l2_normalize_matrix(steered_mat + 0.75 * dir_vec[None, :])
                if compass_active and compass_vec is not None:
                    steered_mat = _l2_normalize_matrix(
                        steered_mat + compass_alpha * compass_vec[None, :]
                    )
                sims_mat = _dot_gloss(steered_mat.T)
                gloss_sim = np.max(sims_mat * pos_weights[None, :], axis=1).astype(
                    np.float32, copy=False
                )
                q_for_domains = _l2_normalize_vec(
                    (pos_weights[:, None] * steered_mat).sum(axis=0)
                )
            else:
                q_steered = base_centroid
                if dir_vec is not None:
                    q_steered = _l2_normalize_vec(q_steered + 0.75 * dir_vec)
                if compass_active and compass_vec is not None:
                    q_steered = _l2_normalize_vec(q_steered + compass_alpha * compass_vec)
                gloss_sim = _dot_gloss(q_steered).astype(np.float32, copy=False)
                q_for_domains = q_steered

            # Compute synonym-centroid deflation around the unsteered seed query
            if lateral_f > 0.0:
                if n > 40:
                    if blend_mode == "any":
                        full_sim = np.max(
                            (self.gloss_vecs @ pos_gloss_mat.T) * pos_weights[None, :], axis=1
                        )
                    else:
                        full_sim = self.gloss_vecs @ base_centroid
                    if pos_lex_indices:
                        full_sim = full_sim.copy()
                        full_sim[pos_lex_indices] = -np.inf
                    k_syn = min(40, n - len(pos_lex_indices))
                    if k_syn > 0:
                        top_syn_idx = np.argpartition(-full_sim, k_syn - 1)[:k_syn]
                        c_syn = _l2_normalize_vec(self.gloss_vecs[top_syn_idx].mean(axis=0))
                        syn_axis = _dot_gloss(c_syn).astype(np.float32, copy=False)
                else:
                    assert cand_gloss is not None
                    if blend_mode == "any":
                        base_sim = np.max(
                            (cand_gloss @ pos_gloss_mat.T) * pos_weights[None, :], axis=1
                        )
                    else:
                        base_sim = cand_gloss @ base_centroid
                    k_syn = min(40, max(1, min(m, max(3, m // 4))))
                    if k_syn < m:
                        top_syn_pos = np.argpartition(-base_sim, k_syn - 1)[:k_syn]
                        c_syn = _l2_normalize_vec(cand_gloss[top_syn_pos].mean(axis=0))
                    else:
                        c_syn = _l2_normalize_vec(cand_gloss.mean(axis=0))
                    syn_axis = (cand_gloss @ c_syn).astype(np.float32, copy=False)
        else:
            gloss_sim = np.zeros(m, dtype=np.float32)

        # Own-domain subtraction (drop_own_domain): gentle subtraction of positive seeds' primary domain centroid
        own_dom_sim = np.zeros(m, dtype=np.float32)
        has_own_dom = False
        if pos_lex_indices and lateral_f > 0.0 and len(self.domain_centroids) > 0:
            own_dom_vecs: list[np.ndarray] = []
            seen_dom_idx: set[int] = set()
            for s_idx in pos_lex_indices:
                dom_raw = self.domain[s_idx]
                if not dom_raw:
                    continue
                d_idx = self._domain_key_to_idx.get(_norm_domain_key(dom_raw))
                if d_idx is not None and d_idx not in seen_dom_idx:
                    seen_dom_idx.add(d_idx)
                    own_dom_vecs.append(self.domain_centroids[d_idx])
            if own_dom_vecs:
                seed_dom_centroid = _l2_normalize_vec(np.vstack(own_dom_vecs).mean(axis=0))
                own_dom_sim = _dot_gloss(seed_dom_centroid).astype(np.float32, copy=False)
                has_own_dom = True

        # Zero-LLM Wiktionary Domain-Centroid Navigator: rank suggested_domains & apply explicit/soft boost
        suggested_domains: list[dict[str, Any]] = []
        suggested_domain_keys: list[str] = []
        if q_for_domains is not None and len(self.domain_centroids) > 0:
            dom_scores = (self.domain_centroids @ q_for_domains).astype(np.float32, copy=False)
            excluded_dom_keys: set[str] = set()
            for s_idx in pos_lex_indices:
                if self.domain[s_idx]:
                    excluded_dom_keys.add(_norm_domain_key(self.domain[s_idx]))
                for cat in self.categories[s_idx]:
                    dk = _norm_domain_key(cat)
                    if dk in self._domain_key_to_idx:
                        excluded_dom_keys.add(dk)
            if excluded_dom_keys:
                dom_scores = dom_scores.copy()
                for dk in excluded_dom_keys:
                    d_idx = self._domain_key_to_idx.get(dk)
                    if d_idx is not None:
                        dom_scores[d_idx] = -np.inf

            top_d = min(10, len(dom_scores))
            if top_d > 0:
                if top_d < len(dom_scores):
                    top_d_idx = np.argpartition(-dom_scores, top_d - 1)[:top_d]
                else:
                    top_d_idx = np.arange(len(dom_scores))
                top_d_idx = top_d_idx[np.argsort(-dom_scores[top_d_idx])]
                for di in top_d_idx:
                    di_int = int(di)
                    sc = float(dom_scores[di_int])
                    if not np.isfinite(sc):
                        continue
                    suggested_domain_keys.append(self._domain_keys[di_int])
                    suggested_domains.append(
                        {
                            "name": self._domain_names[di_int],
                            "count": int(self._domain_counts[di_int]),
                            "score": round(sc, 4),
                        }
                    )

        selected_domain_keys: list[str] = []
        if domains:
            for d_raw in domains:
                dk = _norm_domain_key(str(d_raw))
                if dk:
                    selected_domain_keys.append(dk)

        cand_in_selected_domain = np.zeros(m, dtype=bool)
        if selected_domain_keys:
            in_sel_full = np.zeros(n, dtype=bool)
            for dk in selected_domain_keys:
                arr = self._domain_to_indices.get(dk)
                if arr is not None and len(arr) > 0:
                    in_sel_full[arr] = True
            cand_in_selected_domain = in_sel_full[cand_idx]
            domain_boost = np.where(cand_in_selected_domain, 0.16, 0.0).astype(
                np.float32, copy=False
            )
        elif suggested_domain_keys and (
            compass_active or bool(steer_toward_clean) or lateral_f >= 0.35
        ):
            in_soft_full = np.zeros(n, dtype=bool)
            for dk in suggested_domain_keys[:8]:
                arr = self._domain_to_indices.get(dk)
                if arr is not None and len(arr) > 0:
                    in_soft_full[arr] = True
            cand_in_soft = in_soft_full[cand_idx]
            domain_boost = np.where(cand_in_soft, 0.045 * lateral_f, 0.0).astype(
                np.float32, copy=False
            )
        else:
            domain_boost = np.zeros(m, dtype=np.float32)

        # Averaged gentle Rocchio repel geometry (never sums dislikes)
        repel_gloss_list: list[np.ndarray] = []
        for s in repel_seeds:
            g_vec, _, _ = self._resolve_seed_vector(
                s["text"],
                sense_idx=s.get("sense_idx"),
                use_clean_sense=(s.get("sense_idx") is not None),
            )
            if g_vec is not None:
                repel_gloss_list.append(g_vec)

        if repel_gloss_list:
            repel_centroid = _l2_normalize_vec(
                np.vstack(repel_gloss_list).astype(np.float32, copy=False).mean(axis=0)
            )
            repel_pen = (0.28 * np.maximum(0.0, _dot_gloss(repel_centroid))).astype(
                np.float32, copy=False
            )
        else:
            repel_pen = np.zeros(m, dtype=np.float32)

        # Lateral angle chips: angle centroids + 2nd-highest anchor similarity
        angle_mat, anchor_mat = self._build_angle_representations(angles or [], pos_seed_ids)
        has_angles = angle_mat is not None and len(angle_mat) > 0
        if has_angles and angle_mat is not None:
            angle_sim = np.max(_dot_gloss(angle_mat.T), axis=1).astype(np.float32, copy=False)
            if anchor_mat is not None and len(anchor_mat) >= 2:
                anc_sims = _dot_gloss(anchor_mat.T)
                top2_anc = np.partition(anc_sims, -2, axis=1)[:, -2].astype(
                    np.float32, copy=False
                )
                lat_sim = (0.55 * angle_sim + 0.45 * top2_anc).astype(np.float32, copy=False)
            else:
                lat_sim = angle_sim
        else:
            lat_sim = np.zeros(m, dtype=np.float32)

        # Bidirectional Wiktionary Graph PPR (2-step smoothed walk, top_k=600 frontier)
        if pos_lex_indices and lateral_f > 0.0:
            ppr_full, is_sym_neighbor_full = self._run_ppr(
                pos_lex_indices, pos_lex_weights, top_k=600
            )
            cand_ppr = ppr_full[cand_idx]
            cand_is_neighbor = is_sym_neighbor_full[cand_idx]
            relevance = np.clip((gloss_sim - 0.30) / 0.25, 0.20, 1.0)
            link_boost = (0.08 * lateral_f * cand_ppr * relevance).astype(np.float32, copy=False)
        else:
            cand_ppr = np.zeros(m, dtype=np.float32)
            cand_is_neighbor = np.zeros(m, dtype=bool)
            link_boost = np.zeros(m, dtype=np.float32)

        # Lateral / synonym suppression (bare-word similarity + shared-prefix clone penalty)
        if self.has_word_vecs and pos_word_list:
            pos_word_mat = np.vstack(pos_word_list).astype(np.float32, copy=False)
            if use_full_mat:
                bare_sim = np.max(self.word_vecs @ pos_word_mat.T, axis=1)[cand_idx].astype(
                    np.float32, copy=False
                )
            else:
                cand_word = self.word_vecs[cand_idx]
                bare_sim = np.max(cand_word @ pos_word_mat.T, axis=1).astype(
                    np.float32, copy=False
                )
            syn_pen = (0.25 * lateral_f * np.maximum(0.0, bare_sim - 0.58)).astype(
                np.float32, copy=False
            )
        else:
            bare_sim = np.zeros(m, dtype=np.float32)
            syn_pen = np.zeros(m, dtype=np.float32)

        # Crude shared-prefix morphological clone penalty (O(1) inverted prefix lookup)
        if pos_seed_lowers:
            prefix_clone_full = np.zeros(n, dtype=bool)
            for s_low in pos_seed_lowers:
                if len(s_low) >= 5:
                    hits5 = self._prefix5_to_indices.get(s_low[:5])
                    if hits5:
                        prefix_clone_full[hits5] = True
                    hits_exact4 = self._word_lower_to_indices.get(s_low[:4])
                    if hits_exact4:
                        prefix_clone_full[hits_exact4] = True
                elif len(s_low) == 4:
                    hits4 = self._prefix4_to_indices.get(s_low)
                    if hits4:
                        prefix_clone_full[hits4] = True
            cand_prefix_clone = prefix_clone_full[cand_idx]
            prefix_pen = np.where(
                cand_prefix_clone, 0.22 * (0.5 + lateral_f), 0.0
            ).astype(np.float32, copy=False)
        else:
            prefix_pen = np.zeros(m, dtype=np.float32)

        # Obscurity preference (smooth Zipf target)
        target_zipf = 4.8 - 3.6 * obscurity_f
        cand_zipf = self.zipf[cand_idx]
        obscurity_pen = (0.055 * np.abs(cand_zipf - target_zipf)).astype(np.float32, copy=False)

        if has_angles:
            angle_w = max(0.35, 0.85 * lateral_f)
            if has_own_dom:
                deflation = (0.20 * lateral_f) * syn_axis + (0.30 * lateral_f) * own_dom_sim
            else:
                deflation = (0.35 * lateral_f) * syn_axis
            base = (1.0 - 0.65 * lateral_f) * gloss_sim + angle_w * lat_sim - deflation
        else:
            if has_own_dom:
                deflation = (0.20 * lateral_f) * syn_axis + (0.30 * lateral_f) * own_dom_sim
            else:
                deflation = (0.30 * lateral_f) * syn_axis
            base = gloss_sim - deflation

        scores = (
            base
            - repel_pen
            + link_boost
            + domain_boost
            - syn_pen
            - prefix_pen
            - obscurity_pen
        )

        # Sort + lightweight stem-diversity dedup + pagination slice
        page_positions = self._diverse_window(scores, cand_idx, offset=offset, limit=limit)

        items: list[dict[str, Any]] = []
        for pos_i in page_positions:
            row_idx = int(cand_idx[pos_i])
            z = float(self.zipf[row_idx])
            rarity, rarity_label = _rarity_from_zipf(z)

            g_s = float(gloss_sim[pos_i])
            l_s = float(lat_sim[pos_i])
            b_s = float(bare_sim[pos_i])
            ppr_s = float(cand_ppr[pos_i])
            is_nb = bool(cand_is_neighbor[pos_i])
            is_sel_dom = bool(cand_in_selected_domain[pos_i])

            if has_angles and l_s > g_s - 0.05:
                origin = "angle"
            elif is_sel_dom:
                origin = "domain"
            elif lateral_f > 0.0 and (is_nb or ppr_s >= 0.35):
                origin = "link"
            elif lateral_f >= 0.4 or (self.has_word_vecs and g_s >= b_s) or not self.has_word_vecs:
                origin = "gloss"
            else:
                origin = "direct"

            items.append(
                {
                    "id": int(self.ids[row_idx]),
                    "word": self.words[row_idx],
                    "pos": self.pos[row_idx],
                    "ngrams": int(self.ngrams[row_idx]),
                    "zipf": round(z, 2),
                    "rarity": rarity,
                    "rarity_label": rarity_label,
                    "syllables": int(self.syllables[row_idx]),
                    "length": int(self.length[row_idx]),
                    "gloss": self.gloss[row_idx],
                    "domain": self.domain[row_idx],
                    "origin": origin,
                    "score": round(float(scores[pos_i]), 4),
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "total_matching": total_matching,
            "offset": offset,
            "limit": limit,
            "has_more": (offset + len(items)) < total_matching,
            "regex_error": None,
            "elapsed_ms": elapsed_ms,
            "focus_senses": focus_senses,
            "suggested_domains": suggested_domains,
            "items": items,
        }

    def get_word(self, id_or_word: str | int) -> dict[str, Any] | None:
        """Return full inspector payload for an entry by numeric ID or word string."""
        idx: int | None = None
        if isinstance(id_or_word, int):
            idx = self.id_to_idx.get(id_or_word)
        else:
            raw = str(id_or_word).strip()
            if not raw:
                return None
            if raw.isdigit():
                idx = self.id_to_idx.get(int(raw))
            if idx is None:
                wid = self.word_to_id.get(raw.lower())
                if wid is not None:
                    idx = self.id_to_idx.get(wid)

        if idx is None:
            return None

        z = float(self.zipf[idx])
        rarity, rarity_label = _rarity_from_zipf(z)
        return {
            "id": int(self.ids[idx]),
            "word": self.words[idx],
            "pos": self.pos[idx],
            "ngrams": int(self.ngrams[idx]),
            "zipf": round(z, 2),
            "rarity": rarity,
            "rarity_label": rarity_label,
            "syllables": int(self.syllables[idx]),
            "length": int(self.length[idx]),
            "gloss": self.gloss[idx],
            "glosses": list(self.glosses[idx]),
            "domain": self.domain[idx],
            "categories": list(self.categories[idx]),
            "neighbors": [
                {"id": int(self.ids[n_idx]), "word": self.words[n_idx]}
                for n_idx in self.neighbors[idx]
            ],
        }

    def local_angles(
        self,
        seeds: Sequence[Mapping[str, Any] | str] | None,
        count: int = 8,
    ) -> list[dict[str, str]]:
        """Offline fallback returning distinct top Wiktionary domain/category {label, query} items."""
        limit = max(1, min(20, int(count)))
        norm_seeds = _normalize_seeds(seeds)
        pos_seeds = [s for s in norm_seeds if s["mode"] != "repel"]
        seed_lowers = {s["text"].lower() for s in norm_seeds}

        scores: Counter[str] = Counter()
        display_name: dict[str, str] = {}

        def _add_label(label: str, weight: float) -> None:
            cleaned = _clean_category_label(label)
            if not cleaned:
                return
            key = cleaned.lower()
            if key in self._generic_cats or key in seed_lowers:
                return
            if len(cleaned) < 3 or len(cleaned) > 48:
                return
            display_name.setdefault(key, cleaned)
            scores[key] += weight

        pos_vecs: list[np.ndarray] = []
        for s in pos_seeds:
            g_vec, _, lex_idx = self._resolve_seed_vector(s["text"])
            if g_vec is not None:
                pos_vecs.append(g_vec)
            if lex_idx is not None:
                if self.domain[lex_idx]:
                    _add_label(self.domain[lex_idx], 3.0)
                for cat in self.categories[lex_idx]:
                    _add_label(cat, 2.5)
                for nb_idx in self.neighbors[lex_idx]:
                    if self.domain[nb_idx]:
                        _add_label(self.domain[nb_idx], 1.5)
                    for cat in self.categories[nb_idx]:
                        _add_label(cat, 1.2)

        # Pull categories/domains from top semantic neighbors in gloss space.
        if pos_vecs and len(self.ids) > 0:
            centroid = _l2_normalize_vec(np.vstack(pos_vecs).mean(axis=0))
            sims = self.gloss_vecs @ centroid
            top_k = min(len(sims), 40)
            if top_k < len(sims):
                top_idx = np.argpartition(-sims, top_k - 1)[:top_k]
            else:
                top_idx = np.arange(len(sims))
            top_idx = top_idx[np.argsort(-sims[top_idx])]
            for rank, row_idx in enumerate(top_idx):
                r_idx = int(row_idx)
                w = max(0.25, 1.0 - rank / max(1, top_k))
                if self.domain[r_idx]:
                    _add_label(self.domain[r_idx], w)
                for cat in self.categories[r_idx]:
                    _add_label(cat, 0.8 * w)

        # If still short (e.g., empty seeds), fill with most common non-generic categories.
        if len(scores) < limit:
            for cat_key, arr in sorted(
                self.cat_to_indices.items(), key=lambda kv: len(kv[1]), reverse=True
            ):
                if cat_key in self._generic_cats or cat_key in scores:
                    continue
                sample_idx = int(arr[0])
                pretty = next(
                    (c for c in self.categories[sample_idx] if c.lower() == cat_key),
                    cat_key,
                )
                _add_label(pretty, 0.1)
                if len(scores) >= limit * 2:
                    break

        ranked = [display_name[k] for k, _ in scores.most_common(limit)]
        return [{"label": cat, "query": cat} for cat in ranked]
