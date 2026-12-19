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


def _normalize_seeds(seeds: Sequence[Mapping[str, Any] | str] | None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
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
                out.append({"text": text, "mode": mode})
        elif isinstance(item, Mapping):
            text = str(item.get("text", "")).strip()
            mode = str(item.get("mode", "pin")).strip().lower()
            if mode not in ("pin", "focus", "repel"):
                mode = "pin"
            if text:
                out.append({"text": text, "mode": mode})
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
            "dim": self.dim,
            "has_word_vecs": self.has_word_vecs,
            "embedder_ready": self.embedder is not None,
            "pos_counts": dict(self._pos_counts),
            "ngram_counts": dict(self._ngram_counts),
            "category_count": len(self.cat_to_indices),
            "meta": dict(self.meta),
        }

    def _resolve_seed_vector(
        self, text: str
    ) -> tuple[np.ndarray | None, np.ndarray | None, int | None]:
        """Return (gloss_vec, word_vec, lexicon_idx_or_None) for a seed string."""
        norm = text.strip().lower()
        wid = self.word_to_id.get(norm)
        if wid is not None:
            idx = self.id_to_idx[wid]
            return self.gloss_vecs[idx], self.word_vecs[idx], idx

        if self.embedder is None:
            return None, None, None
        vec = _l2_normalize_vec(self.embedder.embed([text])[0])
        return vec, vec, None

    def _embed_angles(self, angles: Sequence[str]) -> np.ndarray | None:
        cleaned = [a.strip() for a in angles if a and a.strip()]
        if not cleaned:
            return None

        if self.embedder is not None:
            vecs = self.embedder.embed(cleaned)
            return _l2_normalize_matrix(vecs)

        # Offline fallback if no embedder is configured: look up exact lexicon entries.
        resolved: list[np.ndarray] = []
        for phrase in cleaned:
            wid = self.word_to_id.get(phrase.lower())
            if wid is not None:
                resolved.append(self.gloss_vecs[self.id_to_idx[wid]])
        if not resolved:
            return None
        return np.vstack(resolved).astype(np.float32, copy=False)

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
        angles: Sequence[str] | None = None,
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
        blend_mode = "any" if str(blend).strip().lower() == "any" else "centroid"

        norm_seeds = _normalize_seeds(seeds)
        pos_seeds = [s for s in norm_seeds if s["mode"] != "repel"]
        repel_seeds = [s for s in norm_seeds if s["mode"] == "repel"]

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
                "items": [],
            }

        m = total_matching
        cand_gloss = self.gloss_vecs[cand_idx]

        # Resolve positive seed vectors
        pos_gloss_list: list[np.ndarray] = []
        pos_word_list: list[np.ndarray] = []
        pos_weights_list: list[float] = []
        pos_lex_indices: list[int] = []
        pos_seed_lowers: list[str] = []

        for s in pos_seeds:
            g_vec, w_vec, lex_idx = self._resolve_seed_vector(s["text"])
            if g_vec is not None and w_vec is not None:
                pos_gloss_list.append(g_vec)
                pos_word_list.append(w_vec)
                pos_weights_list.append(1.35 if s["mode"] == "focus" else 1.0)
                pos_seed_lowers.append(s["text"].lower())
                if lex_idx is not None:
                    pos_lex_indices.append(lex_idx)

        # Positive gloss_sim
        if pos_gloss_list:
            pos_gloss_mat = np.vstack(pos_gloss_list).astype(np.float32, copy=False)
            pos_weights = np.asarray(pos_weights_list, dtype=np.float32)
            if blend_mode == "any":
                sims_mat = cand_gloss @ pos_gloss_mat.T
                gloss_sim = np.max(sims_mat * pos_weights[None, :], axis=1).astype(
                    np.float32, copy=False
                )
            else:
                centroid = (pos_weights[:, None] * pos_gloss_mat).sum(axis=0)
                centroid = _l2_normalize_vec(centroid)
                gloss_sim = (cand_gloss @ centroid).astype(np.float32, copy=False)
        else:
            gloss_sim = np.zeros(m, dtype=np.float32)

        # Negative repel penalty
        repel_gloss_list: list[np.ndarray] = []
        for s in repel_seeds:
            g_vec, _, _ = self._resolve_seed_vector(s["text"])
            if g_vec is not None:
                repel_gloss_list.append(g_vec)

        if repel_gloss_list:
            repel_mat = np.vstack(repel_gloss_list).astype(np.float32, copy=False)
            max_repel_sim = np.max(cand_gloss @ repel_mat.T, axis=1)
            repel_pen = (0.55 * np.maximum(0.0, max_repel_sim)).astype(np.float32, copy=False)
        else:
            repel_pen = np.zeros(m, dtype=np.float32)

        # Lateral angle chips
        angle_vecs = self._embed_angles(angles or [])
        has_angles = angle_vecs is not None and len(angle_vecs) > 0
        if has_angles and angle_vecs is not None:
            angle_sim = np.max(cand_gloss @ angle_vecs.T, axis=1).astype(np.float32, copy=False)
            angle_weight = float(0.28 + 0.22 * lateral_f)
            angle_contrib = (angle_weight * angle_sim).astype(np.float32, copy=False)
        else:
            angle_sim = np.zeros(m, dtype=np.float32)
            angle_contrib = np.zeros(m, dtype=np.float32)

        # Wiktionary graph boost (1-hop neighbors + shared non-generic categories)
        if pos_lex_indices:
            is_neighbor_full = np.zeros(n, dtype=bool)
            shares_cat_full = np.zeros(n, dtype=bool)
            for s_idx in pos_lex_indices:
                nb_list = self.neighbors[s_idx]
                if nb_list:
                    is_neighbor_full[nb_list] = True
                for cat in self.categories[s_idx]:
                    cat_key = cat.lower()
                    if cat_key in self._generic_cats:
                        continue
                    cat_arr = self.cat_to_indices.get(cat_key)
                    if cat_arr is not None and len(cat_arr) > 0:
                        shares_cat_full[cat_arr] = True
            cand_is_neighbor = is_neighbor_full[cand_idx]
            cand_shares_cat = shares_cat_full[cand_idx]
            # Gate graph boost by combined-vibe gloss resonance so off-sense
            # homonym links (e.g. fishing/blockchain ledger) do not hijack results.
            relevance = np.clip((gloss_sim - 0.35) / 0.30, 0.0, 1.0)
            link_boost = (
                (
                    np.where(cand_is_neighbor, 0.065 * (0.4 + lateral_f), 0.0)
                    + np.where(cand_shares_cat, 0.035 * lateral_f, 0.0)
                )
                * relevance
            ).astype(np.float32, copy=False)
        else:
            cand_is_neighbor = np.zeros(m, dtype=bool)
            link_boost = np.zeros(m, dtype=np.float32)

        # Lateral / synonym suppression (bare-word similarity + shared-prefix clone penalty)
        if self.has_word_vecs and pos_word_list:
            pos_word_mat = np.vstack(pos_word_list).astype(np.float32, copy=False)
            cand_word = self.word_vecs[cand_idx]
            bare_sim = np.max(cand_word @ pos_word_mat.T, axis=1).astype(np.float32, copy=False)
            syn_pen = (0.35 * lateral_f * np.maximum(0.0, bare_sim - 0.58)).astype(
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

        scores = (
            gloss_sim
            - repel_pen
            + angle_contrib
            + link_boost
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
            a_s = float(angle_sim[pos_i])
            a_c = float(angle_contrib[pos_i])
            l_b = float(link_boost[pos_i])
            b_s = float(bare_sim[pos_i])
            is_nb = bool(cand_is_neighbor[pos_i])

            if has_angles and a_c > 0.0 and (
                a_s > g_s or (a_c >= l_b and a_s >= max(0.35, g_s - 0.05))
            ):
                origin = "angle"
            elif is_nb:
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
    ) -> list[str]:
        """Offline fallback returning distinct top Wiktionary domain/category phrases around seeds."""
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
        return ranked
